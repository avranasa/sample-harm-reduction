import argparse, json, torch, wandb
from helpers_distributed import init_distributed_mode, get_distributed_info
from helpers_auxiliary import set_global_seed
from helpers_dataset import get_samplers_dataloaders, get_transforms, get_dataset
from models.models import create_model
from torch.nn.parallel import DistributedDataParallel as DDP
from engine import run_experiment
torch.set_printoptions(precision=3, threshold=1000, edgeitems=50, linewidth=1000, sci_mode=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datastore_dir", default=None)
    args, _ = parser.parse_known_args()

    distributed, rank, world_size, local_rank = get_distributed_info()
    if distributed: 
        init_distributed_mode()    
    
    with open("multiple_runs_config.json", "r") as file:
        config = json.load(file)
    fixed_params = config["fixed_params"]

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    wandb_key = fixed_params["wandb_key"] 
    use_wandb = wandb_key is not None and len(wandb_key) > 10
    fixed_params["use_wandb"] = False
    if use_wandb and rank == 0:
        fixed_params["use_wandb"] = True
        wandb.login(key=wandb_key)

    # ==============
    # Starting runs
    # ==============
    All_scores = []
    for optim_params in config["runs"]:
        optim_params.update(fixed_params)

        model_name = optim_params["model_name"]
        batch_size = optim_params["batch_size"]
        dataset_name = optim_params["dataset"]
        data_aug = optim_params["data_aug"]
        baseline = optim_params["baseline"]
        smoothing = optim_params["smoothing"]
        seed = optim_params["seed"]

        global_generator = set_global_seed(seed + rank)

        transform_train, transform_test, mixup_fn = get_transforms(model_name, dataset_name, data_aug, smoothing)    
        trainset, testset = get_dataset(dataset_name, args.datastore_dir, transform_train, transform_test)

        use_mixup = mixup_fn is not None
        train_sampler, _, trainloader, testloader = get_samplers_dataloaders(trainset, testset, batch_size, 
                                                                             seed, global_generator, use_mixup)


        # =================
        grad_scale_params = None
        if not baseline:
             # minimum allowed increase of current dgdg vs smoothed dgdg
            grad_scale_params = dict(      
                mom_stats_Q = 0.98,
                max_raise_condition_Q = 1.25, 
                max_raise_dgdg = 1.25,
                num_blocks_approx=optim_params["num_blocks_approx"],
                rank_approx_Q_adamw=optim_params["rank_approx_Q_adamw"],
                p_check_aprox_Q_adamw=optim_params["p_check_aprox_Q_adamw"],      
                reg=optim_params["l2_reg"], # coefficient for adding L2 regularization
                warm_start_iter=optim_params["warm_start_iter"],
                constraint=optim_params["constraint"], # 'box' or 'ellipsoid' or 'both'
                box_bound=optim_params["box_bound"],
                radius_bound=optim_params["radius_bound"],
                allow_neg_weights=optim_params.get("allow_neg_weights", False),
                max_iter=50, # maximum solvers' iterations
                tol=1e-3, # for solver's stopping criterion (on primal variables change)
                sum_grads=optim_params["sum_grads"], # if true then per-sample gradients are computed w.r.t. sum of losses
                use_wandb=optim_params["use_wandb"])
        model = create_model(optim_params, grad_scale_params)
        model.to(device)
        
        if rank == 0:            
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Model {model_name} has {num_params} trainable parameters")

        if distributed:
            assert torch.cuda.is_available(), "We require distributed training uses GPU"
            if not baseline:
                if hasattr(model, "vmap_part") and hasattr(model.vmap_part, "head"):
                    head_module = model.vmap_part.head
                else:
                    raise RuntimeError("baseline=False requires a custom head at model.vmap_part.head.")
                for p in head_module.parameters():
                    p.requires_grad = False
            # head gradients are manually assigned, so autograd tracking for head 
            # is unnecessary and can interfere with reduction (i.e. taking mean) operations.
            # Also: static_graph=True is fragile with this nonstandard backward flow 
            model = DDP(model, device_ids=[local_rank], find_unused_parameters=False, static_graph=False)            
            
        run_name, test_score = run_experiment(
            optim_params,
            model,
            device,
            train_sampler,
            trainloader,
            testloader,
            mixup_fn
        )
        All_scores.append((run_name, test_score))
    
    # ===============
    # Final printing
    # ===============
    if rank == 0:
        print("RESULTS of ALL experiments:")
        for run_name, test_score in All_scores:
            print(f"{run_name} => {test_score:.2f} ( % )")
    
