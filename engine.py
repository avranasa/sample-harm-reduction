import hashlib, os, random, time, json
from pathlib import Path
from collections import OrderedDict
import numpy  as np
from helpers_distributed import get_distributed_info
from helpers_auxiliary import _resolve_amp_dtype, create_run_cpkt_name, norm_rng_state, norm_cuda_rng_state_all, get_layer_execution_order
from helpers_collect_stats import init_epoch_stats, collect_batch_Q1_Q2_Gdg_dg, snapshot_params, objective_improvement_and_magnitude_dg
from helpers_collect_stats import plot_mean_std_dashed, plot_pdf_differences
import wandb
import torch
import torch.optim as optim
import torch.nn as nn
from torch.amp import GradScaler, autocast
import torch.distributed as dist
from transformers import get_scheduler
from timm.utils import ModelEma
from timm.loss import  SoftTargetCrossEntropy

def run_experiment(optim_params, model, device, train_sampler, trainloader, testloader, mixup_fn):
    distributed, rank, world_size, _ = get_distributed_info()    
    is_main_process = rank==0
    dataset_name = optim_params["dataset"]
    baseline = optim_params["baseline"]
    use_mixup = mixup_fn is not None    
    mixed_precision = optim_params["mixed_precision"]
    use_amp = mixed_precision and device.type == "cuda"
    amp_dtype, amp_dtype_name = _resolve_amp_dtype(optim_params, device)
    use_loss_scaler = use_amp and amp_dtype == torch.float16 and baseline
    grad_scaler = GradScaler(enabled=use_loss_scaler)
            
    # =========
    # Optimizer 
    # =========
    optimizer_type = optim_params["optimizer"]  
    lr = optim_params["lr"]
    wd = optim_params["wd"] 

    if optimizer_type.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    elif optimizer_type.lower() == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        raise NotImplementedError
    if distributed:
        model.module.register_optimizer_state(optimizer, optimizer_type)
    else:
        model.register_optimizer_state(optimizer, optimizer_type)


    # =========
    # Scheduler
    # =========
    Epochs = optim_params["Epochs"]
    scheduler_type = optim_params["scheduler"] 
    warmup_epochs = optim_params["warmup_epochs"] 
    warmup_ratio = optim_params["warmup_ratio"]
    assert not(warmup_epochs is not None and warmup_ratio is not None), \
        "warmup should be give either by epochs or ratio"
    warmup_iters = 0
    if warmup_epochs is not None:
        warmup_iters = warmup_epochs * len(trainloader)
    elif warmup_ratio is not None:
        warmup_iters = int(warmup_ratio * Epochs * len(trainloader))    
    if scheduler_type == "cosine":
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=warmup_iters,
            num_training_steps=Epochs * len(trainloader),
        )
    elif "multistep" in scheduler_type:
        # example "multistep_80_120-0.1"=>reduce by 10 the lr at epochs 80 and 120
        scheduler_type, gamma = scheduler_type.split("-") # (multistep_80_120 , 0.1)
        gamma = float(gamma)
        milestones = scheduler_type.replace("multistep_", "") # 80_120
        milestones = [int(ep) for ep in milestones.split("_")]
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones, gamma=gamma
        )
        scheduler_type = "multistep"
        assert warmup_iters ==0, "warmup not implemented for multistep"
    elif scheduler_type == "linear":
        scheduler = get_scheduler(
            name="linear",
            optimizer=optimizer,
            num_warmup_steps=warmup_iters,
            num_training_steps=Epochs * len(trainloader),
        )


    # ===
    # EMA
    # ===
    model_ema_decay = optim_params["model_ema"]
    use_model_ema = model_ema_decay is not None and model_ema_decay < 1.0
    model_ema = None
    if use_model_ema:
        model_ema = ModelEma(model, decay=model_ema_decay, device="")
        if is_main_process:
            print(f"Using EMA with decay = {model_ema_decay:.8f}")


    # =============
    # loss function 
    # =============
    smoothing = optim_params["smoothing"]
    if smoothing is None:
        smoothing = 0.0
    if dataset_name in ["cifar10", "cifar100", "tiny-imagenet", "imagenet-100"]:
        if "mixup" in optim_params["data_aug"]:
            # use timm's LabelSmoothingCrossEntropy which works with mixup labels
            loss_fun = SoftTargetCrossEntropy()
        else:
            loss_fun = nn.CrossEntropyLoss(label_smoothing=smoothing)
        if distributed:
            model.module.set_loss_fn(loss_fun)
        else:
            model.set_loss_fn(loss_fun)
        val_loss_fun = nn.CrossEntropyLoss()


    # ============================
    # Experiment Name & Init wandb
    # ============================
    run_name, ckpt_run_name = create_run_cpkt_name(optim_params, world_size)
    if is_main_process:
        print(f"RUNNING: \n{run_name}")
        print(f"Checkpoint RUNNING: \n{ckpt_run_name}")
    use_wandb = optim_params["use_wandb"] 
    if use_wandb: 
        assert is_main_process, "Only main process logs to wandb."
        wandb_run_id = hashlib.md5(ckpt_run_name.encode("utf-8")).hexdigest()
        if wandb.run is not None:
            wandb.finish()
        print(f"WandB run ID: {wandb_run_id}")
        wandb.init(
            project="Dw_Optimization_Project",
            group=optim_params["group_wandb"],
            config=optim_params,
            name=run_name,
            id=wandb_run_id,
            resume="allow",
        )


    # ========================
    # Resuming from checkpoint
    # ========================
    ckpt_dir = Path(os.environ.get("AZUREML_OUTPUT_DIR", "./outputs")).resolve()
    if is_main_process:
        print("Checkpoint directory: ", ckpt_dir)
    ckpt_every = optim_params["ckpt_every"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{ckpt_run_name}.pt"
    start_epoch = 0

    if use_wandb:
        # If wandb is used, we prioritize restoring checkpoints from wandb and put it to *local) cktp_path
        try:
            run_path = f"{wandb.run.entity}/{wandb.run.project}/{wandb_run_id}"
            api = wandb.Api()
            run_api = api.run(run_path)
            if bool(run_api.summary.get("completed_successfully", False)):
                final_test_metric = run_api.summary.get("final_test_metric", None)
                print(f"Run already completed in WandB. Skipping training: {run_name}")
                wandb.finish()
                return run_name, final_test_metric
                        
            # not completed -> try to restore the checkpoint from WandB
            res = wandb.restore(f"{ckpt_run_name}.pt", root=str(ckpt_dir), replace=True, run_path=run_path)
            if res:
                print("Restored checkpoint from WandB.")
        except Exception as e:
            print(f"WandB completion/restore skipped: {e}")
    if distributed:
        dist.barrier()

    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])        
        if distributed:
            model.module.register_optimizer_state(optimizer, optimizer_type)
        else:
            model.register_optimizer_state(optimizer, optimizer_type)        
        if use_model_ema:
            model_ema.ema.load_state_dict(ckpt["model_ema_state"])
        if ckpt.get("sched_state") is not None:
            scheduler.load_state_dict(ckpt["sched_state"])
        if use_loss_scaler and ckpt.get("scaler_state") is not None:
            grad_scaler.load_state_dict(ckpt["scaler_state"])
        rng_state = norm_rng_state(ckpt.get("rng_state"))
        if rng_state is not None:
            torch.random.set_rng_state(rng_state)
        global_generator_state = norm_rng_state(ckpt.get("global_generator_state"))
        if global_generator_state is not None and hasattr(trainloader, "generator") and trainloader.generator is not None:
            trainloader.generator.set_state(global_generator_state)
        if ckpt.get("py_rng_state") is not None:
            random.setstate(ckpt["py_rng_state"])
        if ckpt.get("np_rng_state") is not None:
            np.random.set_state(ckpt["np_rng_state"])
        cuda_rng = norm_cuda_rng_state_all(ckpt.get("cuda_rng_state_all"))
        if torch.cuda.is_available() and cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        start_epoch = ckpt.get("epoch", 0)
        if is_main_process:
            print(f"Resumed from {ckpt_path} at epoch {start_epoch}")


    # =============================================
    # Layer grouping info for statistics collection
    # =============================================
    epochs_check_GG = optim_params["epochs_check_GG"]
    assert isinstance(epochs_check_GG, list)
    if len(epochs_check_GG) > 0:
        # Gathering the statistics for the required for the optimization problem
        # quantities is only for non-distributed runs with wandb on. CIFAR 10/100 is small 
        # and so are the models trained on that, which allow for vmap without memory issues
        assert use_wandb and dataset_name in ["cifar10", "cifar100"]

    # example the last layer will be stored in last_layers_grouped as "fc": ["fc.weight", "fc.bias"]
    # with DDP, model is a wrapped module and model_for_stats always points to the underlying model
    model_for_stats = model.module if distributed else model
    layer_grouped_names = get_layer_execution_order(model_for_stats, trainloader, device)
    name_to_param = {n: p for n, p in model_for_stats.named_parameters()}    
    
    tot_v_map_params = OrderedDict((k, v) for k, v in model_for_stats.named_parameters() if v.requires_grad)
    tot_v_map_buffers = dict(model.named_buffers())
     
    if use_wandb and start_epoch == 0: 
        tbl = wandb.Table(columns=["execution_order", "module_name", "param_name"])
        for i, (mk, names) in enumerate(layer_grouped_names.items()):
            for name in names:
                tbl.add_data(i, mk, name)
        wandb.log({"layer_grouped_names": tbl}, commit=False)

    
    # ========
    # Training 
    # ========
    for epoch in range(start_epoch, Epochs):
        if is_main_process:
            print(f"epoch: {epoch + 1}\ntraining")  
        model.train()
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        all_train_pred = []
        all_train_labels = []
        # Per-iteration timing and GPU memory stats for this epoch
        epoch_iter_times = []
        epoch_iter_max_gpu = []

        epoch_stats_acc = None
        collecting_epoch = epochs_check_GG is not None and epoch in epochs_check_GG
        if collecting_epoch:
            num_points = 0
            max_num_points = 300
            epoch_stats_acc = init_epoch_stats(layer_grouped_names)

        for batch in trainloader:
            # ==============
            # prepare input
            # ==============
            x, targets = batch
            x = x.to(device)
            targets = targets.to(device)
            BS = targets.size(0)
            if use_mixup:
                x, targets = mixup_fn(x, targets)

            optimizer.zero_grad(set_to_none=True)
            # start iteration timer and reset CUDA peak memory stats
            iter_start_time = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)

            # ==================
            # Collect statistics
            # ==================
            collecting_stats = collecting_epoch and num_points < max_num_points
            per_sample_grads = {}
            obj_non_opt_strict, obj_non_opt_relax = None, None
            if collecting_stats :                
                num_points += 1         
                per_sample_grads, obj_non_opt_strict, obj_non_opt_relax = collect_batch_Q1_Q2_Gdg_dg(
                    epoch_stats_acc, model_for_stats, x, targets, loss_fun, optimizer, layer_grouped_names, 
                    name_to_param, use_amp, amp_dtype, tot_v_map_params, tot_v_map_buffers)
            

            # =========================
            # Forward and Backward pass
            # =========================
            with autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                # mixed_precision: matmul/conv in fp16, softmax/layernorm kept in fp32
                # Under PyTorch AMP, autocast only affects the forward and the backward runs with the dtypes
                # of the saved forward intermediates, but gradients (& optimizer state) are stored in fp32
                train_logits = model(x, targets)
            if baseline and use_loss_scaler:
                loss_for_backward = loss_fun(train_logits, targets)
                grad_scaler.scale(loss_for_backward).backward()
            elif distributed:
                model.module.backward(train_logits, targets)     
            else:
                model.backward(train_logits, targets)    


            # ==================================================================
            # Optimizer step and log avg |grad|, avg |dg|, objective improvement
            # ==================================================================
            log_gg_dg = ((torch.rand(()) < 0.01) or collecting_stats) and not distributed
            if log_gg_dg:
                # ** To log the objective "Sum max(G @ dg, 0)" we need to find the update changes dg. The 
                # optimizer.step() immediately passes from gradients to updated parameters. So to log the
                # changes we snapshot the parameters before the step and then calculate the changes as
                # "dg = params_after - params_before".
                # ** We log the dg also when not collecting stats. This allows to check if the changes 
                # of our method are bigger than the ones of the baseline. As we constrain the per-sample 
                # weights to be positive, it is reasonable to expect our method to give bigger updates 
                # than the baseline and this may be a reason of the performance improvements (and not 
                # only the reduction of per-sample "harm"). However, the average magnitude of changes is
                # similar to the baseline is bigger for only the case of SGD and for AdamW it is similar.
                params_before, avg_abs_g = snapshot_params(model)

            if baseline and use_loss_scaler:
                grad_scaler.unscale_(optimizer)
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()
            if use_model_ema:
                model_ema.update(model)

            if  log_gg_dg and avg_abs_g is not None: 
                avg_abs_dg = objective_improvement_and_magnitude_dg(model, params_before, 
                                    per_sample_grads, epoch_stats_acc, collecting_stats, 
                                    obj_non_opt_strict, obj_non_opt_relax)                
                if len(params_before) > 0 and use_wandb:
                    wandb.log({"avg magnitude of batch-mean-grad": avg_abs_g}, commit=False)
                    wandb.log({"avg magnitude of param-update": avg_abs_dg}, commit=False)              

                        
            # ========================================
            # Logging predictions, LR, memory and time
            # ========================================
            all_train_pred.append(torch.argmax(train_logits.detach().float(), dim=1).cpu())
            all_train_labels.append(targets.cpu())

            # finalize iteration timing and peak GPU memory
            iter_time = time.perf_counter() - iter_start_time
            iter_max_mem = 0
            if torch.cuda.is_available():
                iter_max_mem = torch.cuda.max_memory_allocated(device)
            epoch_iter_times.append(iter_time)
            epoch_iter_max_gpu.append(int(iter_max_mem))

            if use_wandb:
                lr = optimizer.param_groups[0]["lr"]
                # We commit all the logs of the iteration
                wandb.log({"lr": lr}, commit=True)

            # ==============
            # Scheduler step
            # ==============
            if scheduler_type != "multistep":
                # defined per-iteration (Hugging Face's library: transformers)
                scheduler.step()
        if scheduler_type == "multistep":
            # per-epoch for multistep
            scheduler.step()


        
        # =============================================================
        # Adding plots and tables to WandB for the collected statistics
        # =============================================================
        if collecting_epoch and use_wandb:
            layer_names = list(layer_grouped_names.keys())# first layer -> last layer
            ep_tag = f"epoch_{epoch+1}"

            # Save the epoch_stats in a WandB table, for creating the plots of the paper
            stats_table = wandb.Table(columns=["epoch", "metric", "layer", "values_json"])
            for metric, values in epoch_stats_acc.items():
                if isinstance(values, dict):  # per-layer lists
                    # {k: [] for k in layer_grouped_names}
                    for layer, layer_values in values.items():
                        stats_table.add_data(epoch + 1, metric, layer, json.dumps(layer_values))
                else:  # global list
                    stats_table.add_data(epoch + 1, metric, "__all__", json.dumps(values))
            wandb.log({f"{ep_tag}_collected_stats": stats_table}, commit=False)

            # Add them also as plots in WandB
            log_dict = {}
            data, title, y_label = epoch_stats_acc["rel_L2_Q1all_c*partialQ"], f"{ep_tag} Rel_L2(Q1all,c*partialQ) (mean±std)", "Rel_L2(Q1all,c*partialQ)"
            log_dict[f"{ep_tag}/Rel_L2_Q1all_c*partialQ_mean_std"] = plot_mean_std_dashed(data,  layer_names, title, y_label)
            data = epoch_stats_acc["rel_L2_Q2all_c*partialQ"]
            if len(data[layer_names[0]])> 0:
                title, y_label = f"{ep_tag} Rel_L2(Q2all,c*partialQ) (mean±std)", "Rel_L2(Q2all,c*partialQ)"
                log_dict[f"{ep_tag}/Rel_L2_Q2all_c*partialQ_mean_std"] = plot_mean_std_dashed(data, layer_names, title, y_label) 

            data, title, y_label = epoch_stats_acc["fro_Q1_layer"], f"{ep_tag} Fro_Q1_layer (mean±std)", "Fro_Q1_layer"
            log_dict[f"{ep_tag}/Fro_Q1_layer_mean_std"] = plot_mean_std_dashed(data, layer_names, title, y_label)
            data, title, y_label = epoch_stats_acc["diag_ratio_Q1_layer"], f"{ep_tag} Diag_ratio_Q1_layer (mean±std)", "Diag_ratio_Q1_layer"
            log_dict[f"{ep_tag}/Diag_ratio_Q1_layer_mean_std"] = plot_mean_std_dashed(data, layer_names, title, y_label)    
            data, title, y_label = epoch_stats_acc["diag_ratio_partialQ1"], f"{ep_tag} Diag_ratio_partialQ1 (mean±std)", "Diag_ratio_partialQ1"
            log_dict[f"{ep_tag}/Diag_ratio_partialQ1_mean_std"] = plot_mean_std_dashed(data, layer_names, title, y_label)

            data, title, y_label = epoch_stats_acc["rel_L2_Q1all_c*Q1layer"], f"{ep_tag} Rel_L2(Q1all,c*Q1layer) (mean±std)", "Rel_L2(Q1all,c*Q1layer)"
            log_dict[f"{ep_tag}/Rel_L2_Q1all_c*Q1layer_mean_std"] = plot_mean_std_dashed(data, layer_names, title, y_label)

            data, title, y_label = epoch_stats_acc["rel_L2_Q1all_c*diagQ1layer"], f"{ep_tag} Rel_L2(Q1all,c*diagQ1layer) (mean±std)", "Rel_L2(Q1all,c*diagQ1layer)"
            log_dict[f"{ep_tag}/Rel_L2_Q1all_c*diagQ1layer_mean_std"] = plot_mean_std_dashed(data, layer_names, title, y_label)

            data, tag = epoch_stats_acc["improvement_relaxed"],f"{ep_tag} Improvement Relaxed PDF"
            log_dict[f"{ep_tag}/Improvement_Relaxed_PDF"] = plot_pdf_differences(data, [], [], tag)
            data, tag = epoch_stats_acc["improvement_strict"],f"{ep_tag} Improvement Strict PDF"
            log_dict[f"{ep_tag}/Improvement_Strict_PDF"] = plot_pdf_differences(data, [], [], tag)
            data, tag = epoch_stats_acc["relaxed_objective"],f"{ep_tag} Relaxed Objective PDF"
            log_dict[f"{ep_tag}/Relaxed_Objective_PDF"] = plot_pdf_differences(data, [], [], tag)

            wandb.log(log_dict, commit=True)

        # ===========================================
        # Printing training accuracy, time and memory
        # ===========================================
        if mixup_fn is None:
            all_train_pred = torch.cat(all_train_pred, dim=0)
            all_train_labels = torch.cat(all_train_labels, dim=0)
            local_correct = (all_train_pred == all_train_labels).sum().item()
            local_total = all_train_labels.numel()
            
            if distributed:
                all_correct= torch.tensor(local_correct, device=device, dtype=torch.float)
                all_num_samples = torch.tensor(local_total, device=device, dtype=torch.float)
                dist.all_reduce(all_correct, op=dist.ReduceOp.SUM)
                dist.all_reduce(all_num_samples, op=dist.ReduceOp.SUM)
                train_accuracy = 100.0 * all_correct.item() / all_num_samples.item()
            else:
                train_accuracy = 100.0 * local_correct / local_total       

        if is_main_process:    
            avg_iter_time = np.mean(epoch_iter_times)
            avg_iter_max_gpu = np.mean(epoch_iter_max_gpu) / (1024 **2)
            if mixup_fn is None:
                print(f"Training accuracy = {train_accuracy:.3f} ( % )")
            print(f"Avg iter time (s): {avg_iter_time} \nAvg iter max GPU mem (MB): {avg_iter_max_gpu}")
            if use_wandb:
                log_dict = {"epoch": epoch,
                            "train/avg iter time (s)": avg_iter_time,
                            "train/avg iter max GPU mem (MB)": avg_iter_max_gpu}
                if mixup_fn is None:
                    log_dict["train/accuracy"] = train_accuracy
                wandb.log(log_dict, commit=True)
    

        # ==========
        # Validation
        # ==========
        if is_main_process:
            print("validating")
        model.eval()
        test_loss = torch.tensor(0.0, device=device)
        all_test_pred = []
        all_test_labels = []
        
        # Every 5 epoch we check also the ema model (if enabled)
        chek_model_ema = use_model_ema and ((epoch % 5 == 0) or (epoch + 1) == Epochs)
        if chek_model_ema:
            test_loss_ema = torch.tensor(0.0, device=device)
            model_ema.ema.eval()
            all_test_ema_pred = []
            all_test_ema_labels = []
        with torch.no_grad():
            for batch in testloader:
                # get the inputs and targets
                x, targets = batch
                x = x.to(device)
                targets = targets.to(device)
                BS = targets.size(0)
                logits = model(x)      
                test_loss += val_loss_fun(logits, targets) * BS
                all_test_pred.append(torch.argmax(logits.detach().float(), dim=1).cpu())
                all_test_labels.append(targets.cpu())
                if chek_model_ema:
                    ema_logits = model_ema.ema(x)
                    all_test_ema_pred.append(torch.argmax(ema_logits.detach().float(), dim=1).cpu())
                    all_test_ema_labels.append(targets.cpu())
                    test_loss_ema += val_loss_fun(ema_logits, targets) * BS
        
            
        all_test_pred = torch.cat(all_test_pred, dim=0)
        all_test_labels = torch.cat(all_test_labels, dim=0)
        local_correct = (all_test_pred == all_test_labels).sum()
        local_num_samples = all_test_labels.numel()
        if chek_model_ema:
            all_test_ema_pred = torch.cat(all_test_ema_pred, dim=0)
            all_test_ema_labels = torch.cat(all_test_ema_labels, dim=0)
            local_ema_correct = (all_test_ema_pred == all_test_ema_labels).sum()

        if distributed:
            dist.all_reduce(test_loss, op=dist.ReduceOp.SUM)
            all_num_samples = torch.tensor(local_num_samples, device=device)
            dist.all_reduce(all_num_samples, op=dist.ReduceOp.SUM)
            test_num_samples = int(all_num_samples.item())
            
            all_correct = torch.tensor(local_correct, device=device, dtype=torch.float)
            dist.all_reduce(all_correct, op=dist.ReduceOp.SUM)
            test_accuracy = 100.0 * all_correct.item() / test_num_samples

            if chek_model_ema:
                dist.all_reduce(test_loss_ema, op=dist.ReduceOp.SUM)
                ema_all_correct = torch.tensor(local_ema_correct, device=device, dtype=torch.float)
                dist.all_reduce(ema_all_correct, op=dist.ReduceOp.SUM)
                test_accuracy_ema = 100.0 * ema_all_correct.item() / test_num_samples
        else:
            test_accuracy = 100.0 * local_correct / local_num_samples
            test_num_samples = local_num_samples
            if chek_model_ema:
                test_accuracy_ema = 100.0 * local_ema_correct / local_num_samples
        
        if is_main_process:
            print(f"Testing accuracy = {test_accuracy:.2f} ( % )")
            if chek_model_ema:
                print(f"Testing EMA accuracy = {test_accuracy_ema:.2f} ( % )")
        if use_wandb and is_main_process:
            to_log = {
                "epoch": epoch,
                "test/loss": test_loss.item() / test_num_samples,
                "test/accuracy": test_accuracy
            }
            if chek_model_ema:
                to_log["test/loss_ema"] = test_loss_ema.item() / test_num_samples
                to_log["test/accuracy_ema"] = test_accuracy_ema
            wandb.log(to_log)
        if is_main_process:
            print("\n=======================\n")
    



        # =============
        # Checkpointing
        # =============
        last_epoch = (epoch + 1) == Epochs
        ckpt_epoch = ckpt_every > 0 and ((epoch + 1) % ckpt_every) == 0
        should_save = is_main_process and (ckpt_epoch or last_epoch or collecting_epoch)
        if should_save:
            ckpt_state = {
                "run_name": run_name,
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "sched_state": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state": grad_scaler.state_dict() if use_loss_scaler else None,
                "rng_state": torch.random.get_rng_state(),
                "global_generator_state": trainloader.generator.get_state() if hasattr(trainloader, "generator") and trainloader.generator is not None else None,
                "py_rng_state": random.getstate(),
                "np_rng_state": np.random.get_state(),
                "cuda_rng_state_all": [s.cpu() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None, 
                "model_ema_state": model_ema.ema.state_dict() if use_model_ema else None,
                "optim_params": optim_params,
                "wandb_id": wandb.run.id if use_wandb and wandb.run else None,
            }
            torch.save(ckpt_state, ckpt_path)
            if use_wandb:
                wandb.save(str(ckpt_path), base_path=str(ckpt_dir), policy="now")

    if use_wandb:
        try:
            wandb_run_path = wandb.run.path
        except Exception:
            wandb_run_path = None

        wandb.summary["completed_successfully"] = True
        if test_accuracy is not None:
            wandb.summary["final_test_metric"] = test_accuracy
        
        wandb.finish()

        # 1. Clean up local checkpoint
        if ckpt_path.is_file():
            try:
                ckpt_path.unlink() # Delete the file
                print(f"Deleted local checkpoint: {ckpt_path}")
            except Exception as e:
                print(f"Failed to delete local checkpoint: {e}")

        # 2. Clean up remote checkpoint (WandB)
        if wandb_run_path:
            try:
                print(f"Deleting remote checkpoint {ckpt_path.name} from WandB run {wandb_run_path}...")
                api = wandb.Api()
                run_api = api.run(wandb_run_path)
                # Find and delete the specific checkpoint file
                for file in run_api.files():
                    if file.name == ckpt_path.name:
                        file.delete()
                        print(f"Deleted remote checkpoint from WandB.")
                        break
            except Exception as e:
                print(f"Failed to delete remote checkpoint: {e}")

    model = None #:-)
    if not is_main_process:
        return None, None   
    
    return run_name, test_accuracy