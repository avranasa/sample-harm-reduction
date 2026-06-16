import time, os, zipfile, tarfile, requests, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from helpers_distributed import get_distributed_info
from timm.data import create_transform
from timm.data.mixup import Mixup
import torch.distributed as dist

def get_transforms(model_name, dataset_name, data_aug, smoothing):      
    # In case of mixup, smoothing is handled inside the mixup function and not in the loss
      
    if dataset_name == "cifar10":
        num_classes = 10
        dim_WH = 32
        mean_data = (0.4914, 0.4822, 0.4465)
        std_data = (0.2023, 0.1994, 0.2010)
    elif dataset_name == "cifar100":
        num_classes = 100
        dim_WH = 32
        mean_data = (0.5071, 0.4867, 0.4408)
        std_data = (0.2675, 0.2565, 0.2761)
    elif dataset_name == "tiny-imagenet":
        num_classes = 200
        dim_WH = 64
        mean_data = (0.485, 0.456, 0.406) # like imagenet
        std_data = (0.229, 0.224, 0.225)
    elif dataset_name == "imagenet-100":
        num_classes = 100
        dim_WH = 224
        mean_data = (0.485, 0.456, 0.406)
        std_data = (0.229, 0.224, 0.225)
    else:
        raise NotImplementedError
            
    Base_transform = [
        transforms.ToTensor(),
        transforms.Normalize(mean_data, std_data),
    ]
    # creating augmentation pipeline
    # example "crop4-flip-randAugN3M5-tensor-cutout16"
    mixup_fn = None
    Transforms_train = []
    for op in data_aug.split("-"):
        if "crop" in op:
            padding = int(op.replace("crop", ""))
            Transforms_train.append(transforms.RandomCrop(dim_WH, padding=padding))
        elif "flip" in op:
            Transforms_train.append(transforms.RandomHorizontalFlip())
        elif "randAug" in op:
            # rand-m9-mstd0.5-inc1
            N, M = op.replace("randAugN", "").split("M")
            Transforms_train.append(
                transforms.RandAugment(num_ops=int(N), magnitude=int(M))
            )
        elif op == "tensor":
            Transforms_train += Base_transform
        elif op == "aa":
            assert dataset_name in ["cifar10", "cifar100"]
            policy = transforms.AutoAugmentPolicy.CIFAR10
            Transforms_train.append(transforms.AutoAugment(policy=policy))
        elif "mixup" in op:
            # example mixup(0.8,1.0) means mixup_alpha=0.8, cutmix_alpha=1.0
            mix_params = [float(x) for x in op.replace("mixup(", "").replace(")", "").split(",")]
            switch_prob = 0.5 if mix_params[0] > 0 and mix_params[1] > 0 else 0.0
            mixup_fn = Mixup(
                mixup_alpha=mix_params[0], cutmix_alpha=mix_params[1],
                prob=1.0, switch_prob=switch_prob, mode='batch',
                label_smoothing=smoothing, # smoothing is handled here with label transform
                num_classes=num_classes)
        elif "timm" in op:
            auto_augment, re_prob, interpolation = None, 0.0, "bilinear" # default values (ResNet-like)
            if op != "timm":
                # Explicitly specifing auto-augment policy (AA), interpolation (IN) and reprob (RE):
                # example: timm*AArand_m9_n3_mstd0.5_inc1*INbicubic*RE0.25
                for timm_arg in op.split("*")[1:]:
                    if timm_arg.startswith("AA"):
                        auto_augment = timm_arg[2:].replace("_", "-")
                    elif timm_arg.startswith("IN"):
                        interpolation = timm_arg[2:]
                    elif timm_arg.startswith("RE"):
                        re_prob = float(timm_arg[2:])
                    else:
                        raise ValueError(f"Unknown timm augmentation override: {timm_arg}")
            else:
                # Taking the default values for the model family as recommended by timm
                if "convnext" in model_name.lower() :
                    # Modern ConvNeXt / DeiT heavy augmentation
                    auto_augment = 'rand-m9-mstd0.5-inc1'
                    re_prob = 0.25
                    interpolation = 'bicubic'
                elif "resnet" in model_name.lower():
                    pass # keep the default values defined above (ResNet-like)
                else:
                    raise NotImplementedError(f"timm augmentations not defined for {model_name}")

            timm_transforms = create_transform(
                input_size=dim_WH,
                is_training=True,
                color_jitter=0.4,       
                auto_augment=auto_augment,
                re_prob=re_prob,
                re_mode='pixel',        # Ignored if re_prob=0.0
                re_count=1,             # Ignored if re_prob=0.0
                interpolation=interpolation,
                mean=mean_data,
                std=std_data,
            )
            Transforms_train.extend(timm_transforms.transforms)   

            Base_transform = create_transform(
                input_size=dim_WH,
                is_training=False,
                interpolation=interpolation,
                mean=mean_data,
                std=std_data,
            ) 
            Base_transform = Base_transform.transforms         
            
    transform_train = transforms.Compose(Transforms_train)
    transform_test = transforms.Compose(Base_transform)
    return transform_train, transform_test, mixup_fn

def _has_dataset(list_paths):
    for path in list_paths:
        if os.path.isdir(os.path.join(path, "train")) and os.path.isdir(os.path.join(path, "val")):
            return path
    return None

def is_valid_img_file(path):
    # Ignore Azure download temporary files
    if ".azDownload" in os.path.basename(path):
        return False
    # Standard check for valid extensions
    return path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'))

def download_and_extract_tiny_imagenet(root_dir="./data"):
    url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
    filename = "tiny-imagenet-200.zip"
    save_path = os.path.join(root_dir, filename)
    dataset_dir = os.path.join(root_dir, "tiny-imagenet-200")

    expected_train = os.path.join(dataset_dir, "train")
    expected_val = os.path.join(dataset_dir, "val")

    if os.path.exists(dataset_dir) and os.path.isdir(expected_train) and os.path.isdir(expected_val):
        print(f"Dataset already exists at {dataset_dir}")
        return

    os.makedirs(root_dir, exist_ok=True)

    print(f"Downloading {url}...")
    response = requests.get(url, stream=True)
    
    if response.status_code == 200:
        total = int(response.headers.get("content-length", 0))
        chunk_size = 1024 * 1024  # 1MB
        with open(save_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="Downloading") as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        print("Download complete.")

        print("Extracting...")
        unzip_bin = shutil.which("unzip")
        if unzip_bin is not None:
            subprocess.run([unzip_bin, "-q", save_path, "-d", root_dir], check=True)
        else:
            print("Warning: 'unzip' utility not found. Falling back to Python's zipfile module (may be slower).")
            with zipfile.ZipFile(save_path, "r") as zip_ref:
                zip_ref.extractall(root_dir)
        print("Extraction complete.")
        
        # Cleanup zip file
        os.remove(save_path)
            
        # Reformat validation set for ImageFolder (ImageFolder requires class subdirectories)
        val_dir = os.path.join(dataset_dir, "val")
        val_annotations_path = os.path.join(val_dir, "val_annotations.txt")

        expected_train = os.path.join(dataset_dir, "train")
        expected_val = os.path.join(dataset_dir, "val")
        if not (os.path.isdir(expected_train) and os.path.isdir(expected_val)):
            raise RuntimeError(
                f"Tiny-ImageNet extraction incomplete. Missing {expected_train} or {expected_val}."
            )
        
        if os.path.exists(val_annotations_path):
            print("Reformatting validation set for ImageFolder compatibility...")
            val_img_dir = os.path.join(val_dir, "images")
            
            with open(val_annotations_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    img_name = parts[0]
                    class_label = parts[1]
                    
                    class_dir = os.path.join(val_dir, class_label)
                    os.makedirs(class_dir, exist_ok=True)
                    
                    src_path = os.path.join(val_img_dir, img_name)
                    dst_path = os.path.join(class_dir, img_name)
                    
                    if os.path.exists(src_path):
                        os.rename(src_path, dst_path)
            
            # Remove the now empty 'images' folder and annotation file
            if os.path.exists(val_img_dir):
                os.rmdir(val_img_dir)
            # os.remove(val_annotations_path) # Optional: keep or remove annotation file
            print("Validation set reformatted.")

    else:
        print(f"Failed to download. Status code: {response.status_code}")

def _has_class_subdirs(path):
    if not os.path.isdir(path):
        return False
    return any(os.path.isdir(os.path.join(path, n)) for n in os.listdir(path))

def _is_imagenet100_folder_layout(path):
    train_dir = os.path.join(path, "train")
    val_dir = os.path.join(path, "val")
    return _has_class_subdirs(train_dir) and _has_class_subdirs(val_dir)

def _find_imagenet100_source(datastore_root):
    candidates = [
        datastore_root,
        os.path.join(datastore_root, "imagenet100"),
        os.path.join(datastore_root, "imagenet-100"),
        os.path.join(datastore_root, "imagenet100_untar"),
    ]
    seen = set()
    for candidate in candidates:
        candidate = os.path.abspath(os.path.expanduser(candidate))
        if candidate in seen:
            continue
        seen.add(candidate)
        if not os.path.isdir(candidate):
            continue
        if _is_imagenet100_folder_layout(candidate):
            return "folder", candidate
        train_tar_dir = os.path.join(candidate, "train")
        val_tar_path = os.path.join(candidate, "val.tar")
        if os.path.isdir(train_tar_dir) and os.path.isfile(val_tar_path):
            tar_files = [f for f in os.listdir(train_tar_dir) if f.endswith(".tar")]
            if len(tar_files) > 0:
                return "tar", candidate
    return None, None

def _extract_tar_to_dir(tar_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path, "r") as tar_ref:
        tar_ref.extractall(out_dir)

def _prepare_imagenet100_local(datastore_root, local_root, rank=0):
    local_root = os.path.abspath(os.path.expanduser(local_root))
    if _is_imagenet100_folder_layout(local_root):
        return local_root

    assert datastore_root is not None, "imagenet-100 not found locally and datastore_dir is missing"

    mode, source_root = _find_imagenet100_source(datastore_root)
    if mode is None:
        raise RuntimeError(
            f"imagenet-100 not found under datastore_dir={datastore_root}. "
            "Expected either train/val class folders or train/*.tar + val.tar."
        )

    if rank == 0:
        os.makedirs(local_root, exist_ok=True)
        if mode == "folder":
            for split in ["train", "val"]:
                src_split = os.path.join(source_root, split)
                dst_split = os.path.join(local_root, split)
                if os.path.exists(dst_split):
                    shutil.rmtree(dst_split)
                shutil.copytree(src_split, dst_split)
        else:
            src_train_tar_dir = os.path.join(source_root, "train")
            src_val_tar = os.path.join(source_root, "val.tar")
            staging_tars = os.path.join(local_root, "_tars")
            os.makedirs(staging_tars, exist_ok=True)

            train_tar_files = [
                os.path.join(src_train_tar_dir, f)
                for f in os.listdir(src_train_tar_dir)
                if f.endswith(".tar")
            ]
            train_tar_files.sort()

            local_train_tars = []
            for src_tar in train_tar_files:
                dst_tar = os.path.join(staging_tars, os.path.basename(src_tar))
                shutil.copy2(src_tar, dst_tar)
                local_train_tars.append(dst_tar)

            local_val_tar = os.path.join(staging_tars, "val.tar")
            shutil.copy2(src_val_tar, local_val_tar)

            train_out = os.path.join(local_root, "train")
            val_out = os.path.join(local_root, "val")
            if os.path.exists(train_out):
                shutil.rmtree(train_out)
            if os.path.exists(val_out):
                shutil.rmtree(val_out)
            os.makedirs(train_out, exist_ok=True)
            os.makedirs(val_out, exist_ok=True)

            num_workers = max(1, os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=num_workers) as ex:
                futures = []
                for tar_path in local_train_tars:
                    class_name = os.path.splitext(os.path.basename(tar_path))[0]
                    class_out = os.path.join(train_out, class_name)
                    futures.append(ex.submit(_extract_tar_to_dir, tar_path, class_out))
                for fut in as_completed(futures):
                    fut.result()

            _extract_tar_to_dir(local_val_tar, val_out)
            nested_val = os.path.join(val_out, "val")
            if _has_class_subdirs(nested_val):
                for name in os.listdir(nested_val):
                    shutil.move(os.path.join(nested_val, name), os.path.join(val_out, name))
                os.rmdir(nested_val)
    return local_root

def get_dataset(dataset_name, dataset_dir, transform_train, transform_test):
    #DDP: every rank needs its own copy of the dataset object and create its own dataLoader
    distributed, rank, _, _ = get_distributed_info()
    start_time = time.time()
    if dataset_name == "cifar10":
        # Fast to download Cifar10/100
        trainset = CIFAR10(root="./data", train=True, download=True, transform=transform_train)
        testset = CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    elif dataset_name == "cifar100":
        trainset = CIFAR100(root="./data", train=True, download=True, transform=transform_train)
        testset = CIFAR100(root="./data", train=False, download=True, transform=transform_test)
    elif dataset_name == "tiny-imagenet":
        datastore_dir = "./data" if dataset_dir is None else dataset_dir
        data_root = os.path.abspath(os.path.expanduser(datastore_dir))
        tiny_root = os.path.join(data_root, "tiny-imagenet-200")
        root_dir = _has_dataset([data_root, tiny_root])
        has_tiny = root_dir is not None
        if not has_tiny:            
            root_dir = data_root if os.path.basename(os.path.normpath(data_root)) == "tiny-imagenet-200" else tiny_root
        train_dir = os.path.join(root_dir, "train")
        val_dir = os.path.join(root_dir, "val")

        if rank==0:
            print(f"root used: {root_dir}")
            print(f"train_dir exists: {os.path.isdir(train_dir)}")
            print(f"val_dir exists: {os.path.isdir(val_dir)}")

        if not has_tiny:
            # Downloading and extracting
            if rank == 0:
                download_root = data_root
                if os.path.basename(os.path.normpath(data_root)) == "tiny-imagenet-200":
                    # avoiding ".../tiny-imagenet-200/tiny-imagenet-200/..." paths
                    download_root = os.path.dirname(data_root)                
                download_and_extract_tiny_imagenet(download_root)
            elif distributed:
                # only other distributed ranks should wait
                while not (os.path.isdir(train_dir) and os.path.isdir(val_dir)):
                    time.sleep(5)
            if distributed:
                dist.barrier()
        
        val_images_dir = os.path.join(val_dir, "images")
        val_annotations_file = os.path.join(val_dir, "val_annotations.txt")                
        if os.path.isdir(val_images_dir) and os.path.isfile(val_annotations_file):
            if rank == 0:
                #"Reorganizing Tiny ImageNet validation set" (only for rank 0 to avoid conflicts)
                with open(val_annotations_file, 'r') as f:
                    for line in f:
                        parts = line.split('\t')
                        img_name = parts[0]
                        class_id = parts[1]
                        
                        source = os.path.join(val_images_dir, img_name)
                        target_folder = os.path.join(val_dir, class_id)
                        target = os.path.join(target_folder, img_name)
                        
                        if os.path.isfile(source):
                            os.makedirs(target_folder, exist_ok=True)
                            os.rename(source, target)
                try:
                    os.rmdir(val_images_dir) # remove if empty
                except OSError:
                    pass # avoiding directory not empty
        if distributed:
            dist.barrier() # Wait for rank 0 to finish reorganization

        trainset = ImageFolder(root=train_dir, transform=transform_train, is_valid_file=is_valid_img_file)
        testset = ImageFolder(root=val_dir, transform=transform_test, is_valid_file=is_valid_img_file)  
    elif dataset_name == "imagenet-100":
        assert dataset_dir is not None 
        local_imagenet_root = os.path.join("./data", "imagenet100")
        root_dir = _prepare_imagenet100_local(
            datastore_root=dataset_dir,
            local_root=local_imagenet_root,
            distributed=distributed,
            rank=rank,
        )
        train_dir = os.path.join(root_dir, "train")
        val_dir = os.path.join(root_dir, "val")
        if rank==0:
            print(f"imagenet-100 root used: {root_dir}")
            print(f"train_dir exists: {os.path.isdir(train_dir)}")
            print(f"val_dir exists: {os.path.isdir(val_dir)}")
            
        if distributed:
            dist.barrier()
        trainset = ImageFolder(root=train_dir, transform=transform_train, is_valid_file=is_valid_img_file)
        testset = ImageFolder(root=val_dir, transform=transform_test, is_valid_file=is_valid_img_file)
    else:
        raise NotImplementedError(f"Dataset {dataset_name} not implemented")
        
    if rank == 0:
        print(f"Time taken to prepare datasets: {time.time() - start_time:.2f} seconds")
    return trainset, testset

def get_samplers_dataloaders(trainset, testset, batch_size, seed, global_generator, using_mixup):
    # for DDP the trainsampler is needed to set epoch every epoch
    distributed, rank, world_size, _ = get_distributed_info()
    if distributed:
        train_sampler = DistributedSampler(
            trainset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
        )
        test_sampler = DistributedSampler(
            testset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )
        trainloader = DataLoader(
            trainset, 
            batch_size=batch_size, 
            shuffle=False, 
            pin_memory=True, 
            sampler=train_sampler, 
            generator=global_generator, 
            drop_last=True)
        testloader = DataLoader(
            testset, 
            batch_size=2*batch_size, 
            shuffle=False, 
            pin_memory=True, 
            sampler=test_sampler)
    else:
        train_sampler = None
        test_sampler = None
        trainloader = DataLoader(
            trainset, 
            batch_size=batch_size, 
            shuffle=True, 
            pin_memory=True, 
            generator=global_generator, 
            drop_last = using_mixup) 
        testloader = DataLoader(
            testset, 
            batch_size=2*batch_size, 
            shuffle=False, 
            pin_memory=True) # suffle False ignores generator
    return train_sampler, test_sampler, trainloader, testloader