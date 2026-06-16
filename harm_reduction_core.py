import torch
from torch import Tensor
import torch.nn.functional as F
import wandb
import random, pdb
from collections import deque
import torch.distributed as dist
import time, random


@torch.no_grad()
def lanczos_extremal(q, use_wandb=False) -> tuple[torch.Tensor, torch.Tensor]:
    n = q.shape[0]
    if n <= 256:
        # on a T4 gpu on BS >= 512 we saw Lanczos to be considerably faster
        eigs = torch.linalg.eigvalsh(q)
        if use_wandb: 
            wandb.log({ "eig_min before clamp": eigs[0] }, commit=False)
        eig_min = torch.clamp(eigs[0], min=1e-12)
        eig_max = torch.clamp(eigs[-1], min=1e-12)
        return eig_min, eig_max 
    iters=max(20, n//32)
    iters = min(iters, 128) # Good results even smaller cap (e.g. 64)
    if iters < 1:
        iters = 1
    v = torch.randn(n, device=q.device, dtype=q.dtype)
    v = v / v.norm()
    v_prev = torch.zeros_like(v)
    beta = torch.tensor(0.0, device=q.device, dtype=q.dtype)
    alphas, betas = [], []
    for _ in range(iters):
        w = q @ v
        alpha = v @ w
        w = w - alpha * v - beta * v_prev
        beta = w.norm()
        alphas.append(alpha)
        if beta.item() < 1e-12: break
        betas.append(beta)
        v_prev, v = v, w / beta
    
    alpha_diag = torch.stack(alphas)
    if len(alphas) <= 1:
        return alpha_diag[0], alpha_diag[0]
    
    
    k = len(alphas)
    t = torch.zeros((k, k), device=q.device, dtype=q.dtype)
    t.diagonal().copy_(alpha_diag)
    beta_stack = torch.stack(betas)[:k - 1]
    t.diagonal(1).copy_(beta_stack)
    t.diagonal(-1).copy_(beta_stack)
    
    eigs = torch.linalg.eigvalsh(t)
    
    # Ensure eigenvalues are positive to avoid negative condition numbers    
    if use_wandb: 
        wandb.log({ "eig_min before clamp": eigs[0] }, commit=False)
    return eigs[0], eigs[-1]

@torch.no_grad()
def get_sample_scales(Q1, Q2, Gdg, dgdg, 
                      smooth_condition_Q1,
                      smooth_dgdg,
                      LR, grad_scale_params):
    vmap_sum_grads = grad_scale_params["sum_grads"]
    warm_start_iter= grad_scale_params["warm_start_iter"]
    reg = grad_scale_params.get("reg", 1e-2)
    max_iter=grad_scale_params.get("max_iter", 20)
    tol= grad_scale_params.get("tol", 1e-5)
    use_wandb=grad_scale_params.get("use_wandb", False)
    constr = grad_scale_params.get("constraint", "both").lower()
    assert constr in ['box', 'ellipsoid', 'both'], f"Constraint {constr} not recognized"
    box_bound= grad_scale_params["box_bound"]
    radius_bound= grad_scale_params["radius_bound"]
    allow_neg_weights= grad_scale_params.get("allow_neg_weights", False)
    if LR < 1e-8: LR = 1e-8  # avoid division by zero 
    BS = Q1.shape[0]       
    
    # ==============================================
    # STABILITY CHECKS AND ADAPTIVE PRECONDITIONING
    # Safeguaard 1:
    # We check the condition number of Q1 using Lanczos iteration. If it drops too much
    # we increase the diagonal of Q1 (and Q2 if AdamW) to keep the problems equally
    # well-conditioned accross iterations. We track the condition number via an exponential 
    # moving average. If it goes above "max_raise_condition_Q * smoothed_condition", we add 
    # a scaled identity matrix.
    # Since Q is positive semi-definite and symmetric, all eigenvalues are non-negative,
    # and the singular values are equal to the eigenvalues (max eigenvalue is spectral norm).
    #
    # If max_cond = max_raise_condition_Q * smooth_condition_Q1, then the added identity 
    # matrix is multiplied by (eig_max - max_cond * eig_min) / (max_cond - 1) so as the 
    # new condition number (eig_max + alpha) / (eig_min + alpha) = max_cond.
    # 
    # Safeguard 2:
    # Also if current_dgdg > max_raise_dgdg * smoothed_dgdg we don't trust the current dgdg
    # and we scale it down to max_raise_dgdg * smoothed_dgdg       
    mom_stats_Q = grad_scale_params["mom_stats_Q"] 
    max_raise_condition_Q = grad_scale_params["max_raise_condition_Q"]
    max_raise_dgdg = grad_scale_params["max_raise_dgdg"]

    eig_min, eig_max = lanczos_extremal(Q1, use_wandb)
    # Ensure eigenvalues are positive to avoid negative condition numbers
    eig_min = torch.clamp(eig_min, min=1e-12)
    eig_max = torch.clamp(eig_max, min=1e-12)
    cond_Q1 = eig_max / eig_min
    if use_wandb: 
        wandb.log({ "cond_Q1_before": cond_Q1}, commit=False)
    changed_Q_or_dgdg = 0 # 0: no change, 1: changed Q, 2: changed dgdg, 3: changed both
    alpha = 0.0
    if smooth_condition_Q1.item() < 0:
        smooth_condition_Q1.copy_(cond_Q1)
    else:
        max_cond = max_raise_condition_Q * smooth_condition_Q1
        if cond_Q1 > max_cond:
            alpha = (eig_max - max_cond * eig_min) / (max_cond - 1.0 + 1e-10)
            assert alpha >= 0
            changed_Q_or_dgdg = 1
            Q1 += alpha * torch.eye(BS, device=Q1.device, dtype=Q1.dtype)
            if Q2 is not None:
                Q2 += alpha * torch.eye(BS, device=Q2.device, dtype=Q2.dtype)
            cond_Q1 = max_cond # After adjustment, cap it for EMA
            eig_max += alpha
            eig_min += alpha

        # exp moving average update
        smooth_condition_Q1.mul_(mom_stats_Q)
        smooth_condition_Q1.add_((1 - mom_stats_Q) * cond_Q1)
        
    # similarly for dgdg
    if smooth_dgdg.item() < 0:
        # Initialize smooth_dgdg
        # The +1 to compensate for the training routines using a warm start in their scheduler        
        smooth_dgdg.copy_(dgdg + 1) 
    max_dgdg = max_raise_dgdg * smooth_dgdg
    if dgdg > max_dgdg:
        changed_Q_or_dgdg = 2 if changed_Q_or_dgdg == 0 else 3
        # scale down dgdg to max_dgdg
        Gdg = Gdg * (max_dgdg / dgdg)
        dgdg = max_dgdg
    smooth_dgdg.mul_(mom_stats_Q)
    smooth_dgdg.add_((1 - mom_stats_Q) * dgdg)

    if vmap_sum_grads:
        q = (BS / LR) * Gdg 
    else:
        q = Gdg / LR             
    max_energy = max_w = None
    if constr in ['ellipsoid', 'both']:
        if vmap_sum_grads:
            max_energy = (BS * radius_bound / LR)**2 * dgdg   
        else:
            max_energy = (radius_bound / LR)**2 * dgdg  
    if constr in ['box', 'both'] :
        max_w = box_bound
    w_opt, to_log = ChambollePock_hinge(Q1, Q2, q, 
                        constraint=constr,
                        max_energy = max_energy,
                        max_w = max_w, 
                        allow_neg_weights=allow_neg_weights,
                        warm_start_iter=warm_start_iter,
                        reg=reg, max_iter=max_iter, tol=tol,
                        norm_Q1=eig_max) 
    grads_scales = 1 + w_opt 

    if use_wandb:   
        if Q2 is not None:
            Q2_diag = Q2.detach().diag()
            diag_Q2_avg_abs = Q2_diag.mean() # Q diagonal are all non-negative
            off_diag_Q2_avg_abs = (Q2.detach().abs().sum() - BS * diag_Q2_avg_abs) / (BS - 1)
            ratio_diag_vs_off_diag_Q2 = diag_Q2_avg_abs / (off_diag_Q2_avg_abs + 1e-10)     
        negative_corr = Q1.clamp(max=0.0).sum(dim=1)
        Q1_diag = Q1.detach().diag()
        portion_bad_corr = -negative_corr / Q1_diag.clamp(min=1e-10)            
        scales_std, scales_mean = torch.std_mean(grads_scales)
        to_log.update({
            "max_energy": max_energy,
            "avg_abs_diag_Q": Q1_diag.mean(),
            "avg_abs_diag_Q2": diag_Q2_avg_abs if Q2 is not None else None,
            "avg_row_sum_abs_off_diag_Q": (Q1.detach().abs().sum() - BS * Q1_diag.mean()) / (BS - 1), # per row average.
            "cond_Q1": cond_Q1.item(),
            "alpha in: Q+alpha*I": alpha.item() if isinstance(alpha, torch.Tensor) else alpha,
            "ratio diag vs off_diag Q2": ratio_diag_vs_off_diag_Q2.item() if Q2 is not None else None,
            "avg_abs_q": q.abs().mean(),
            "mean(portion_bad_corr)": portion_bad_corr.mean().item(),
            "mean(scale_opt)": scales_mean.item(),
            "std(scale_opt)": scales_std.item(),
            "changed_Q_or_dgdg": changed_Q_or_dgdg # 0: no change, 1: changed Q, 2: changed dgdg, 3: changed both
        })
        wandb.log(to_log, commit=False)
    return grads_scales


@torch.no_grad()
def projection_ellipsoid_box(x0, Q, max_r, a, b):
    # Approximates projection of x0 onto the intersection of the ellipsoid defined by x^T Q x <= max_r
    # and the box defined by a <= x <= b. First projects onto the box and then moves towards the projected
    # direction of steepest energy descend (i.e. negative gradient of x^T Q x) on the ellipsoid surface.
    # 1. Box Projection
    if (a is not None) or (b is not None):
        x = torch.clamp(x0, min=a, max=b)
    else:
        x = x0
    
    # 2. Check Ellipsoid Constraint
    current_r = torch.dot(x, Q @ x)
    if current_r > max_r:
        x = (max_r / current_r)**0.5 * x  # box constraint first guarantees this radial projection is inside box
    
    return x

@torch.no_grad()
def ChambollePock_hinge(Q1, Q2, q,
                    constraint = 'both',
                    max_energy=None, max_w=None, allow_neg_weights=False,
                    warm_start_iter=0,
                    reg=0.0, max_iter=50, tol=1e-3, norm_Q1=None):
    """
    Solves the problem:
    min_w  sum(max(0, -Q1 @ w + q)) + epsilon * ||w||^2
    s.t.   w^T @ Q2 @ w <= max_energy (if constraint='ellipsoid' or 'both')
           -max_w <= w <= max_w (if constraint='box' or 'both')
           w >= 0 (if allow_neg_weights=False)

    Using the Chambolle-Pock algorithm.
    
    Args:
        Q1 (torch.Tensor): The operator matrix (B, B). Assumed symmetric semi-positive definite.
        Q2 (torch.Tensor): The constraint matrix (B, B).
        q (torch.Tensor): The linear term (B,).
        max_energy (float): The ellipsoid constraint bound.
        max_w (float): The box constraint bound.
        constraint (str): The type of constraint ('box' or 'ellipsoid' or 'both').
        reg (float): The regularization coefficient factor (default 0.01).
        allow_neg_weights (bool): If True, removes the w >= 0 constraint.
        max_iter (int): Maximum number of iterations.
        warm_start_iter (int): Number iteration of Projected GD for warm start
        tol (float): Tolerance for stopping.
    """
    assert warm_start_iter < max_iter // 2, "Warm start iterations should be less than half of max_iter."
    if constraint == 'ellipsoid': 
        assert max_energy is not None and max_w is None
        if max_energy <= 1e-10:
            # trivial case
            return torch.zeros_like(q), {"iterations": 0}
    elif constraint in ('box', 'both'):
        assert max_w is not None 
        if max_w <= 1e-10:
            # trivial case
            return torch.zeros_like(q), {"iterations": 0}
    else:   
        raise NotImplementedError
        
    orig_dtype = Q1.dtype
    if Q1.dtype in (torch.float16, torch.bfloat16):
        Q1 = Q1.to(torch.float32)
        Q2 = Q2.to(torch.float32)
        q = q.to(torch.float32) 
    
    device = Q1.device  
    B = Q1.shape[0]
    relu_q_sum = q.clamp(min=0.0).sum()
    obj_init = relu_q_sum.item()
    
    # --- 1. Initialization ---
    if q.isnan().any():
        print("Warning: NaNs detected in q. Returning zero weights.")
        return torch.zeros_like(q), {"iterations": -1}
    if torch.isnan(Q1).any() or torch.isnan(Q2).any():
        print("Warning: NaNs detected in Q1 or Q2. Returning zero weights.")
        return torch.zeros_like(q), {"iterations": -1}
        

    # --- 2. Step Sizes & Constants ---    
    if norm_Q1 is not None:
        norm_Q1 = norm_Q1
    else:
        try:
            #norm_Q1 = torch.linalg.matrix_norm(Q1, ord=2) # as dimmensions grow this can become the bottleneck!
            _, norm_Q1 = lanczos_extremal(Q1)
        except RuntimeError:
            norm_Q1 = torch.linalg.matrix_norm(Q1, ord='fro')
    tau = 0.5 / (norm_Q1 + 1e-8)
    sigma = 0.5 / (norm_Q1 + 1e-8)
    
    epsilon = 0.0
    if reg > 0.0:
        epsilon = reg * Q2.diag().sum() * relu_q_sum / (max_energy * B)     
    
    min_w = None
    if not allow_neg_weights:
        min_w = 0.0
    if constraint in ('box', 'both') and max_w is not None:
        if allow_neg_weights:
            min_w = -max_w

    # --- 3. Initialize Variables ---  
    z = torch.zeros(B, device=device, dtype=q.dtype)
    y = torch.zeros(B, device=device, dtype=q.dtype)
    num_iter_ws = 0
    if warm_start_iter > 0:
        # projected gradient descend (PGD) for a few steps
        # objective: min_w  sum(max(0, -Q1 @ w + q)) 
        lr = 0.9 / (norm_Q1 + 1e-8)
        obj = obj_init
        y = (q>0).to(q.dtype)
        reduction_iter = 0
        for _ in range(warm_start_iter):
            num_iter_ws += 1
            g = - Q1.T @ y
            z = z - lr * g
            if constraint == 'box':
                z = z.clamp_(min=min_w, max=max_w)
            elif constraint in ('both', 'ellipsoid'):
                z = projection_ellipsoid_box(z, Q2, max_energy, min_w, max_w)
            else:
                raise NotImplementedError
            
            linear_obj = -Q1 @ z + q
            new_obj = linear_obj.clamp(min=0.0).sum()
            if new_obj >= obj:
                lr *= 0.5
                reduction_iter += 1
                if reduction_iter >= 4:
                    break
            else:
                obj = new_obj
            y = (linear_obj > 0).to(q.dtype)
        if obj >= obj_init:
            z.zero_()
            y.zero_()
    z_bar = z.clone()                

    avg_change = 0.0
    dual_res = 0.0
    reduced_factor = 1.0

    # --- 4. Optimization Loop ---
    for k in range(num_iter_ws, max_iter):
        z_old_iter = z.clone() # Snapshot at start of iteration k
        y_old_iter = y.clone()
        
        # Recompute regularization factor for current tau
        d_reg = None
        if reg > 0.0:
            d_reg = 1.0 / (1.0 + 2 * tau * epsilon)

        # 1. Dual Update (uses z_bar from previous iteration)
        y_next = (y_old_iter + sigma * (-Q1 @ z_bar + q)).clamp_(min=0.0, max=1.0)

        # 2. Primal Update
        z_next = z_old_iter + tau * (Q1.T @ y_next)

        # 3. Regularization (Scale)
        if d_reg is not None:
            z_next *= d_reg

        # 4. Projections
        if constraint =='box':
            z_next_proj = z_next.clamp_(min=min_w, max=max_w)
        elif constraint in ('both', 'ellipsoid'):
            z_next_proj = projection_ellipsoid_box(z_next, Q2, max_energy, min_w, max_w)
        else:
            raise NotImplementedError
        if (z_next_proj - z_next).norm() > 2 * (z_next.norm() + 1e-8):
            # too far from unprojected point -> unstable 
            # (almost never needed)
            reduced_factor *= 0.5
            tau *= 0.5
            sigma *= 0.5
            continue 
        
        
        if torch.isnan(z_next_proj).any() or torch.isnan(y_next).any():
            print(f"CP failed to find stable step at iter {k}. Stopping.")
            break
        else:
            z = z_next_proj
            y = y_next

        # 5. Extrapolation (Standard CP)
        z_bar = z + 0.9 * (z - z_old_iter)

        # --- Convergence Check ---
        diff = (z - z_old_iter).abs()
        avg_change = diff.mean()
        dual_res = (y - y_old_iter).norm() / (y.norm() + 1e-10)

        if avg_change <= tol and k > 5:
            break
        
    # --- 3. Output ---
    w = z
    obj_final = (-Q1 @ w + q).clamp(min=0.0).sum().item()    
    Logs = {
        "iterations": k+1,
        "absolute_primal_residual": avg_change,
        "relative_dual_residual": dual_res,
        "epsilon": epsilon.item() if torch.is_tensor(epsilon) else epsilon,
        "CP objective rel. improvement": (obj_init - obj_final) / (obj_init + 1e-12),
        "CP tau": tau,
        "CP reduced_factor": reduced_factor
    }
    if constraint in ('ellipsoid','both'):
        R_final = torch.dot(w, Q2 @ w).item()
        Logs["ratio solution over max_energy"] = R_final / max_energy
    if torch.isnan(w).any():
        print("Warning: NaNs detected in w. Fallback to identity scales.")
        w = torch.zeros_like(w)

    if obj_final >= obj_init:
        w.zero_()
    return w.to(orig_dtype), Logs


def get_parameter_updates(param, grad, optimizer_name, optimizer_hyperparams, optimizer_state):
    hyperparams = optimizer_hyperparams[param]
    state = optimizer_state[param]

    if optimizer_name == 'adamw':
        update, param_lr_factor = _tensor_adamw(param, grad, state, hyperparams)
        param_lr_factor = param_lr_factor.detach()
    elif optimizer_name == 'sgd':
        param_lr_factor = None
        update = _tensor_sgd(param, grad, state, hyperparams)
    else:
        raise NotImplementedError(f"Optimizer {optimizer_name} not implemented in get_parameter_updates")
    return update.detach(), param_lr_factor


def custom_fwd_bwd_per_sample(feat, targets, linear_head, loss_fn, 
                              optimizer_name, optimizer_hyperparams, optimizer_state,
                              smooth_condition_Q1, smooth_dgdg, LR, grad_scale_params):

    # returns: 
    # 1) logits,  
    # 2) per sample gradients w.r.t. the input features (tensor [BatchSize, input_feat_dim])
    # 3) the weights with which each sample gradient will be scaled
    # loss_fn is assumed with reduction= 'mean' !        
    BS_rank, Fin = feat.shape
    feat = feat.to(torch.float32)
    device, device_type = feat.device, feat.device.type
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    vmap_sum_grads = grad_scale_params["sum_grads"]
    use_wandb = grad_scale_params["use_wandb"]

    # if rank_approx_Q_adamw is set to a negative number or bigger 
    # than min(linear_head.weight.shape), then the approximation is avoided         
    rank_approx_Q_adamw = grad_scale_params["rank_approx_Q_adamw"] 
    p_check_aprox_Q_adamw = grad_scale_params["p_check_aprox_Q_adamw"] 
    if p_check_aprox_Q_adamw is None or p_check_aprox_Q_adamw > 1:
        p_check_aprox_Q_adamw = 0.0 

    with torch.autocast(device_type=device_type, enabled=False): # in FP32
        with torch.no_grad():
            logits = linear_head(feat)
        logits.requires_grad_(True) # just for computing the logits grads with autograd
        loss = loss_fn(logits, targets) # averaged over batch rank (not total batch if distributed)
        assert loss.dim() == 0, "Loss should be a scalar"
        if vmap_sum_grads:
            loss = loss * BS_rank  # scale so as Q1, Q2, Gdg, dgdg to assume grads of sum of loss of samples

        grad_logits, = torch.autograd.grad(loss, logits, retain_graph=False, create_graph=False)  # (B, Fout)
        with torch.no_grad():
            # note that  DDP averages grads across ranks during backward (sum then divide by world_size)
            # so grad_input should reflect the local mean.
            grad_input = torch.einsum("bo,oi->bi", grad_logits, linear_head.weight.detach())

    Fout = grad_logits.size(1)

    if distributed:       
        BS_total = BS_rank * world_size        
        packed = torch.cat([feat, grad_logits], dim=1)  # shape: (B, Fin+Fout) so as to use single all_gather
        gather_list = [torch.zeros_like(packed) for _ in range(world_size)]
        dist.all_gather(gather_list, packed)
        if rank == 0:
            packed_all = torch.cat(gather_list, dim=0)
            feat_all, grad_logits_all = packed_all.split([Fin, Fout], dim=1)
            if not vmap_sum_grads:
                # assuming that (almost) always all nodes have the same batch size
                grad_logits_all /= world_size # now it reflects the mean over the total batch size         
    else:
        BS_total = BS_rank
        feat_all = feat
        grad_logits_all = grad_logits

    weights = None
    if rank == 0:
        with torch.autocast(device_type=device_type, enabled=False):
            feat_all = feat_all.to(torch.float32)
            grad_logits_all = grad_logits_all.to(torch.float32)
            feat_all = torch.nan_to_num(feat_all, nan=0.0, posinf=1e4, neginf=-1e4)
            grad_logits_all = torch.nan_to_num(grad_logits_all, nan=0.0, posinf=1e4, neginf=-1e4)

            # Finding Gdg, dgdg
            #grad_weight_per_sample = grad_logits_all.unsqueeze(2) * feat_all.unsqueeze(1) #  (B, Fout, Fin)
            #grad_weight_avg = grad_weight_per_sample.sum(dim=0)
            grad_weight_avg = grad_logits_all.t() @ feat_all 
            grad_bias_avg = grad_logits_all.sum(dim=0)
            if vmap_sum_grads:
                grad_weight_avg /= BS_total
                grad_bias_avg /= BS_total
            dg_w, tau_w = get_parameter_updates(linear_head.weight, grad_weight_avg, 
                                                optimizer_name, optimizer_hyperparams, optimizer_state) 
            dg_b, tau_b = get_parameter_updates(linear_head.bias, grad_bias_avg, 
                                                optimizer_name, optimizer_hyperparams, optimizer_state)
            
            # NOTE: The results of paper were with done using einsum. Nonetheless, the
            # uncommented lines give identical output but faster than commented one          
            #Gdg = torch.einsum("bp,bq,qp->b", feat_all, grad_logits_all, dg_w)
            #Gdg += torch.einsum("bq,q->b", grad_logits_all, dg_b)
            Gdg = (feat_all @ dg_w.t() * grad_logits_all).sum(dim=1) + (grad_logits_all @ dg_b)
            Gdg = Gdg.to(torch.float32)
            dgdg = dg_w.pow(2).sum() + dg_b.pow(2).sum()

        # Finding Q1, Q2
        if optimizer_name == 'sgd':       
            # Khatri-Rao trick for Q1 = sum_p,q X_bp Y_bq X_cp Y_cq = (X X^T) * (Y Y^T)
            Q1_bias = torch.einsum("bq,cq->bc", grad_logits_all, grad_logits_all)
            Q1 = (feat_all @ feat_all.t()) * Q1_bias                
            Q1 += Q1_bias #bias term
            Q1 = 0.5 * (Q1 + Q1.t())
            Q2 = Q1
        elif optimizer_name == 'adamw':
            compute_full_rank = False
            p_check_approx = device_type == "cuda" and (torch.rand(1).item() < p_check_aprox_Q_adamw)
            Tau_w_all = torch.stack([tau_w, tau_w.pow(2)], dim=0)
            Tau_b_all = torch.stack([tau_b, tau_b.pow(2)], dim=0)
            
            # Khatri-Rao approximation for AdamW Q1/Q2
            if p_check_approx:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                approx_mem0 = torch.cuda.memory_allocated(device)
                approx_t0 = time.perf_counter()
            if rank_approx_Q_adamw == 0:
                Q_base = grad_logits_all @ grad_logits_all.t()
                Q1Q2_w = (feat_all @ feat_all.t()) * Q_base
                with torch.no_grad():
                    Y_sq = grad_logits_all.pow(2).sum(dim=0) # (Fout,)
                    X_sq = feat_all.pow(2).sum(dim=0)        # (Fin,)
                    
                    # For W: weight[q,p] approx Y_sq[q] * X_sq[p]
                    Y_sq_sum = Y_sq.sum()
                    X_sq_sum = X_sq.sum()
                    
                    # (2, Fout, Fin) * (Fout, 1) -> sum(1) -> (2, Fin)
                    num_w = (Tau_w_all * Y_sq.view(1, -1, 1)).sum(dim=1) 
                    # (2, Fin) * (Fin,) -> sum(1) -> (2,)
                    num_w = (num_w * X_sq.view(1, -1)).sum(dim=1)
                    denom_w = Y_sq_sum * X_sq_sum + 1e-10
                    tau_w_scalar = num_w / denom_w #better than Tau_w_all.mean(dim=[1,2])

                    # For Bias: weight[q] = Y_sq[q]
                    num_b = (Tau_b_all * Y_sq.view(1, -1)).sum(dim=1)
                    denom_b = Y_sq_sum + 1e-10
                    tau_b_scalar = num_b / denom_b # better than Tau_b_all.mean(dim=1)

                Q1Q2 = tau_w_scalar.view(-1,1,1) * Q1Q2_w.unsqueeze(0).expand(2, -1, -1)
                Q1Q2 += tau_b_scalar.view(-1,1,1) * Q_base.unsqueeze(0).expand(2, -1, -1) # bias term
            elif rank_approx_Q_adamw < min(Fin, Fout):
                # Profiling the linalg.svd below we didn't see in our experiments 
                # significant overhead. If overhead increase too much, switch to "torch.pca_lowrank"
                U, S, Vh = torch.linalg.svd(Tau_w_all, full_matrices=False) 
                u = U[:, :, None, :rank_approx_Q_adamw].transpose(1,3)  # (2, r, 1, Fout)
                s = S[:, :rank_approx_Q_adamw, None, None] # (2, r, 1, 1)
                v = Vh[:, :rank_approx_Q_adamw, None, :] # (2, r, 1, Fin)
                
                Gx = (feat_all[None, None, :, :] * v) @ feat_all.t() # (2, r, BS, BS)  
                Gy = (grad_logits_all[None, None, :, :] * u) @ grad_logits_all.t() # (2, r, BS, BS)
                Q1Q2 = (s * Gx * Gy).sum(dim=1) # Sum over rank -> (2, BS, BS)

                # it is ok idea to: Tau_all = [Tau_w_all, Tau_b_all], do svg on that and find Q1Q2 without below line
                # Also with similar speed was to do: (grad_logits_all*Tau_b_all.view(2,1,-1)) @ grad_logits_all.t()
                Q1Q2 += torch.einsum("bq,mq,cq->mbc", grad_logits_all, Tau_b_all, grad_logits_all)  # bias term
            else:
                compute_full_rank = True
                p_check_approx = False

            if p_check_approx:
                torch.cuda.synchronize(device)
                approx_peak_mem_mb = (torch.cuda.max_memory_allocated(device) - approx_mem0) / (1024 ** 2)
                approx_time_ms = (time.perf_counter() - approx_t0) * 1e3

            if compute_full_rank or p_check_approx:  
                if p_check_approx:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    ref_mem0 = torch.cuda.memory_allocated(device)
                    ref_t0 = time.perf_counter()
                # einsum of actually more memory (and time) demanding than explicitly computing per-sample-grads !
                #Q1Q2_ref = torch.einsum("bp,bq,mqp,cp,cq->mbc", feat_all, grad_logits_all, Tau_w_all, feat_all, grad_logits_all)     
                #Q1Q2_ref += torch.einsum("bq,mq,cq->mbc", grad_logits_all, Tau_b_all, grad_logits_all) 
                G_w_flat = (grad_logits_all.unsqueeze(2) * feat_all.unsqueeze(1)).flatten(start_dim=1) # grad_w_flat: [B, Fout * Fin]
                tau_w_flat = Tau_w_all.flatten(start_dim=1).unsqueeze(1)  # [2, 1, Fout * Fin]

                # Using below torch.stack is actually faster and more memory efficient than 
                # -einsum("bp,bq,mqp,cp,cq->mbc", grad_w_flat, tau_w_flat, grad_w_flat) or
                # -(grad_w_flat * tau_w_flat.view(2, -1)) @ grad_w_flat.t() !!!
                Q1Q2_w_ref = torch.stack(
                    [(G_w_flat * tau_w_flat[m]) @ G_w_flat.t() for m in range(2) ], dim=0) 
                Q1Q2_b_ref = torch.stack(
                    [(grad_logits_all * Tau_b_all[m]) @ grad_logits_all.t() for m in range(2) ], dim=0) 
                Q1Q2_ref = Q1Q2_w_ref + Q1Q2_b_ref  # [2, B, B]
                del G_w_flat, tau_w_flat, Q1Q2_w_ref, Q1Q2_b_ref

                if compute_full_rank:
                    Q1Q2 = Q1Q2_ref                     
                if p_check_approx:
                    torch.cuda.synchronize(device)
                    ref_peak_mem_mb = (torch.cuda.max_memory_allocated(device) - ref_mem0) / (1024 ** 2)
                    ref_time_ms = (time.perf_counter() - ref_t0) * 1e3
                    err = (Q1Q2_ref - Q1Q2).norm(dim=(1,2)) / Q1Q2_ref.norm(dim=(1,2))
                    err_q1, err_q2 = err[0].item(), err[1].item()
                    err_mean = err.mean().item()
                    to_log = {
                        "Q1Q2 relative error q1": err_q1,
                        "Q1Q2 relative error q2": err_q2,
                        "Q1Q2 approx time (ms)": approx_time_ms,
                        "Q1Q2 approx peak CUDA mem (MB)": approx_peak_mem_mb,
                        "Q1Q2 ref/approx time ratio": ref_time_ms / max(approx_time_ms, 1e-12),
                        "Q1Q2 ref/approx peak CUDA mem ratio": ref_peak_mem_mb / max(approx_peak_mem_mb, 1e-12),
                    }
                    if use_wandb:
                        wandb.log(to_log, commit=False)
                    else:
                        print( to_log )
                    if use_wandb:
                        wandb.log({f"Q1Q2 relative error, rank {rank_approx_Q_adamw}": err_mean}, commit=False)
                    else:
                        print(f"Q1Q2 relative error with rank {rank_approx_Q_adamw}: {err_mean}")

                # Deleting Q1Q2_ref and clearing cache to save memory
                del Q1Q2_ref
                if device_type == "cuda":
                    torch.cuda.empty_cache()
            
            Q1Q2 = 0.5 * (Q1Q2 + Q1Q2.transpose(1, 2)) # assure symmetry of the gram matrix
            Q1 = Q1Q2[0].to(torch.float32)
            Q2 = Q1Q2[1].to(torch.float32)                
        else:
            raise NotImplementedError(f"Optimizer {optimizer_name} not implemented in custom fwd_bwd_per_sample")
            
        # ============================
        # Find the per-sample weights 
        # ============================         
        # dg -> evaluated using average grads (avg using BS_total)
        # Q1, Q2 -> evaluated using sum grad if vmap_sum_grads else using avg grad 
        # Gdg -> G  evaluated using sum grad if vmap_sum_grads else using avg grad and dg is average
        weights_full = get_sample_scales(Q1, Q2, Gdg, dgdg, smooth_condition_Q1, 
                                         smooth_dgdg, LR, grad_scale_params)
        weights_head = weights_full
        if vmap_sum_grads:
            weights_head = weights_full / BS_total # we need to manually do the averaging
            weights_full = weights_full / BS_rank # we let DDP do the world_size averaging

        weighted_grad_logits = grad_logits_all * weights_head.unsqueeze(1)

        linear_head.weight.grad = (weighted_grad_logits.t() @ feat_all).to(linear_head.weight.dtype)
        linear_head.bias.grad = weighted_grad_logits.sum(dim=0).to(linear_head.bias.dtype)
    elif distributed:
        weights_full = torch.empty((BS_total,), device=feat.device, dtype=feat.dtype)
    
    if distributed:                
        dist.broadcast(weights_full, src=0)
        start = rank * BS_rank
        weights = weights_full[start:(start + BS_rank)]
        if rank != 0:
            linear_head.weight.grad = torch.empty_like(linear_head.weight)
            linear_head.bias.grad = torch.empty_like(linear_head.bias)
        dist.broadcast(linear_head.weight.grad, src=0)
        dist.broadcast(linear_head.bias.grad, src=0)
    else:
        weights = weights_full
    return logits, grad_input, weights


def compute_layer_Q1_Q2_Gdg_dgdg(param, grad_per_sample, vmap_sum_grads,
                                 optimizer_name, optimizer_hyperparams, optimizer_state):    
    # note that dg are considering the average gradients over the batch as the 
    # optimizer's buffers are based on the average gradients.      
    grad_per_sample = grad_per_sample.to(torch.float32)
    if vmap_sum_grads:
        avg_grad = grad_per_sample.mean(dim=0)
    else:
        avg_grad = grad_per_sample.sum(dim=0)        
    dg, param_lr_factor = get_parameter_updates(param, avg_grad, optimizer_name, optimizer_hyperparams, optimizer_state)
    if not torch.isfinite(dg).all():
        print("Non-finite dg detected")

    if param_lr_factor is not None:
        param_lr_factor = param_lr_factor.to(torch.float32)

    if optimizer_name == 'sgd':
        Q1 = torch.einsum('b...,c...->bc', grad_per_sample, grad_per_sample)
        Q2 = None
    elif optimizer_name == 'adamw':
        Q1 = torch.einsum('b...,...,c...->bc', grad_per_sample, param_lr_factor, grad_per_sample)
        Q2 = torch.einsum('b...,...,c...->bc', grad_per_sample, param_lr_factor.pow(2), grad_per_sample)
    Gdg = torch.einsum('b...,...->b', grad_per_sample, dg)
    dgdg = dg.pow(2).sum()
    return Q1, Q2, Gdg, dgdg


@torch.no_grad()
def _tensor_adamw(
    param: Tensor,
    grad: Tensor,
    state: dict,
    hyperparams: dict
) -> Tensor:
    """
    Computes the update step for AdamW. No local changes on the buffers or params
    Returns:
        update: Tensor with the update step to be applied on param
        tau: the effective step size per parameter
    """
    param = param.to(dtype=torch.float32)
    grad = grad.to(dtype=torch.float32)
    if len(state) == 0:
        exp_avg = torch.zeros_like(param)
        exp_avg_sq = torch.zeros_like(param)
        step = 0
    else:
        exp_avg = state['exp_avg'].clone().to(device=param.device, dtype=torch.float32)
        exp_avg_sq = state['exp_avg_sq'].clone().to(device=param.device, dtype=torch.float32)
        step = state['step']
    
    lr = max(hyperparams['lr'], 1e-8)
    weight_decay = hyperparams['weight_decay']
    beta1, beta2 = hyperparams['betas']
    eps = hyperparams['eps']
    
    if torch.is_tensor(step):
        step = step.item()
    step += 1

    # In place changes to the state buffers (cloned or new zeros)
    exp_avg.lerp_(grad, 1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    
    bias_correction2 = 1 - beta2 ** step
    denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
    
    bias_correction1 = 1 - beta1 ** step
    per_param_lr_factor = 1 /(bias_correction1*denom)
    update = -lr * per_param_lr_factor * exp_avg 
    tau = (1 - beta1) * per_param_lr_factor

    if weight_decay != 0:
        update.add_(param, alpha=-lr * weight_decay)
    return update, tau

@torch.no_grad()
def _tensor_sgd(
    param: Tensor,
    grad: Tensor,
    state: dict,
    hyperparams: dict
) -> Tensor:
    """
    Computes the update step for SGD. No local changes on the buffers or params
    """
    lr = max(hyperparams['lr'], 1e-8)
    weight_decay = hyperparams['weight_decay']
    momentum = hyperparams['momentum']

    if weight_decay != 0:
        grad = grad.add(param, alpha=weight_decay)
        
    if momentum != 0:
        # Handle uninitialized state (for the first iteration of the first epoch)
        if 'momentum_buffer' not in state:
            mom_buffer = torch.zeros_like(param)
        else:
            mom_buffer = state['momentum_buffer'].clone()
            
        mom_buffer.mul_(momentum).add_(grad)
        return -lr * mom_buffer
    else:
        return -lr * grad