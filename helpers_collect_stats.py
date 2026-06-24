import numpy  as np
import plotly.graph_objects as go
import torch
from torch.amp import autocast
from torch.func import functional_call, vmap, grad

def init_epoch_stats(layer_grouped_names):
    epoch_stats_acc = {
        "fro_Q1_layer": {k: [] for k in layer_grouped_names},
        "diag_ratio_Q1_layer": {k: [] for k in layer_grouped_names},  
        "diag_ratio_partialQ1": {k: [] for k in layer_grouped_names},
        "rel_L2_Q1all_c*partialQ": {k: [] for k in layer_grouped_names},
        "rel_L2_Q2all_c*partialQ": {k: [] for k in layer_grouped_names},
        "rel_L2_Q1all_c*Q1layer": {k: [] for k in layer_grouped_names},
        "rel_L2_Q1all_c*diagQ1layer": {k: [] for k in layer_grouped_names},
        "relaxed_objective": [],
        "strict_objective": [],
        "improvement_relaxed": [],
        "improvement_strict": []
    }       
    return epoch_stats_acc     


def optimal_scale_p(A: torch.Tensor, B: torch.Tensor, p: int):
    """
    Faster solver for c* = argmin_{c>=0} ||A - c B||_p.
    p = 1 : weighted median of a_i / b_i (b_i!=0) with weights |b_i|.
    p = 2 : closed form.
    p >= 3 (e.g. 4): Using Newton method starting from L2 solution and bracketed to [0, 10*c2].
                     Falls back to binary search if Newton fails to reduce derivative magnitude.
    """
    # Flatten (keep device/dtype)
    a = A.reshape(-1)
    b = B.reshape(-1)
    if b.abs().sum() == 0:
        return torch.zeros((), device=A.device)

    if p == 2:
        denom = (b * b).sum()
        if denom <= 0:
            return torch.zeros((), device=A.device)
        num = (a * b).sum()
        return (num / denom).clamp(min=0.0)

    if p == 1:
        # Candidate points where subgradient can change: r_i = a_i / b_i (b_i != 0)
        mask = b != 0
        ratios = (a[mask] / b[mask])
        weights = b[mask].abs()
        if ratios.numel() == 0:
            return torch.zeros((), device=A.device)
        # Sort by ratio
        sorted_vals, idx = torch.sort(ratios)
        sorted_w = weights[idx]
        cum_w = torch.cumsum(sorted_w, 0)
        total_w = sorted_w.sum()
        # Weighted median: first index where cumulative weight >= 0.5 total
        mid_idx = torch.searchsorted(cum_w, 0.5 * total_w)
        c_star = sorted_vals[mid_idx].clamp(min=0.0)
        return c_star

    # Generic even p (e.g. 4). Use Newton with safe bracket.
    # Closed form L2 as heuristic start.
    denom2 = (b * b).sum()
    c2 = ((a * b).sum() / denom2).clamp(min=0.0) if denom2 > 0 else torch.zeros((), device=A.device)
    lo = torch.zeros((), device=A.device)
    hi = (c2 * 10.0).clamp(min=1.0)  # requested upper bound heuristic

    def fprime(c):
        diff = a - c * b
        # sign(diff) * |diff|^{p-1}
        return -p * (b * diff.sign() * diff.abs().pow(p - 1)).sum()

    def fsecond(c):
        diff = a - c * b
        # p(p-1) * Σ b_i^2 |diff|^{p-2}
        return p * (p - 1) * (b.pow(2) * diff.abs().pow(p - 2)).sum().clamp(min=1e-30)

    # Ensure bracket encloses a root (sign change). Expand hi if needed (limited loops).
    f_lo = fprime(lo)
    f_hi = fprime(hi)
    for _ in range(8):
        if f_lo * f_hi <= 0:
            break
        hi = hi * 2
        f_hi = fprime(hi)

    # Newton starting point (clamped into bracket).
    c = c2.clamp(min=lo.item(), max=hi.item())

    prev_fp = None
    for _ in range(12):
        fp = fprime(c)
        fs = fsecond(c)
        step = fp / fs
        c_new = (c - step).clamp(min=0.0)
        # Project back into [lo, hi]
        if c_new < lo:
            c_new = lo
        elif c_new > hi:
            c_new = hi
        # If derivative not improving, break to binary search
        if prev_fp is not None and abs(fp) > abs(prev_fp) * 0.9:
            break
        prev_fp = fp
        # Converged
        if abs(fp) < 1e-7:
            c = c_new
            return c
        c = c_new

    # Binary search fallback on derivative sign
    f_lo = fprime(lo)
    f_hi = fprime(hi)
    if f_lo * f_hi > 0:
        # No sign change; return current c
        return c.clamp(min=0.0)
    for _ in range(18):
        mid = (lo + hi) / 2
        f_mid = fprime(mid)
        if f_lo * f_mid <= 0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid
    return ((lo + hi) / 2).clamp(min=0.0)


def collect_batch_Q1_Q2_Gdg_dg(epoch_stats_acc, model_for_stats, x, targets, 
                               loss_fun, optimizer, layer_grouped_names, 
                               name_to_param, use_amp, amp_dtype,
                               tot_v_map_params, tot_v_map_buffers):
    # Fills epoch_stats_acc with Q1, Q2, Gdg, dgdg for the current batch and returns per-sample gradients.

    device = x.device
    per_sample_grads = {} # ensure free memory
    BS = targets.size(0)
    device = x.device
    # Compute margins and per-sample gradients 
    def single_loss(params, buffers, input_sample, target_sample):
        # Call model with targets=None to avoid its internal vmap/grad machinery
        with autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            logits = functional_call(model_for_stats, (params, buffers), (input_sample.unsqueeze(0),))
            loss = loss_fun(logits, target_sample.unsqueeze(0))
            loss = loss.squeeze() / BS # each sample is processed alone, 1/BS needed for averaging
        return loss

    per_sample_grads = vmap(
        grad(single_loss, argnums=0),  # grads w.r.t. params only
        in_dims=(None, None, 0, 0),
    )(tot_v_map_params, tot_v_map_buffers, x, targets)

    # ======================
    # Checking Q1, Q2, Gdg, |dg|, objectie_non_optimized     
    assert len(optimizer.param_groups) == 1, "Expected exactly one parameter group in optimizer"
    partial_Q1_dict = {}
    Q1_mod_dict = {}
    partial_Q1 = torch.zeros(BS, BS, device=device)                  
    partial_Q2_dict = {}
    partial_Q2 = torch.zeros(BS, BS, device=device)  
    Q2_used = False
    Gdg_all = torch.zeros(BS, device=device)
    dgdg_all = 0.0       

    # Iterate in reverse order of execution (Last Layer -> First Layer)
    for module_name, pnames in reversed(layer_grouped_names.items()):   
        Q1_mod = torch.zeros(BS, BS, device=device)      
        Q2_mod = torch.zeros(BS, BS, device=device)      
        # pnames can be: ['fc.Linear.weight', 'fc.Linear.bias']  
        for pname in pnames:                        
            # SOS: Q1, Q2 assume summing over sample gradients
            #      dg assumes averaging over sample gradients
            l_Q1, l_Q2, l_Gdg, l_dgdg = model_for_stats.compute_layer_Q1_Q2_Gdg_dgdg(name_to_param[pname], per_sample_grads[pname])
            Q1_mod += l_Q1
            if l_Q2 is not None:
                Q2_used = True
                Q2_mod += l_Q2
            Gdg_all += l_Gdg    
            dgdg_all = dgdg_all + l_dgdg        
        epoch_stats_acc["fro_Q1_layer"][module_name].append(Q1_mod.norm().item())
        diag_ratio = Q1_mod.diag().norm() / Q1_mod.norm().clamp(min=1e-12)
        epoch_stats_acc["diag_ratio_Q1_layer"][module_name].append(diag_ratio.item())                    
        Q1_mod_dict[module_name] = Q1_mod.clone()
        partial_Q1 += Q1_mod
        partial_Q1_dict[module_name] = partial_Q1.clone()
        diag_ratio = partial_Q1.diag().norm() / partial_Q1.norm().clamp(min=1e-12)
        epoch_stats_acc["diag_ratio_partialQ1"][module_name].append(diag_ratio.item())    
        if Q2_used:
            partial_Q2 += Q2_mod
            partial_Q2_dict[module_name] = partial_Q2.clone()

    obj_non_opt_strict = (Gdg_all >= -1e-8).sum() # strict -> indicator function
    obj_non_opt_relax = Gdg_all.clamp(min=0).sum() # relaxed -> hinge/relu function               
    Q1_all = partial_Q1    # The last computed sum in the reverse loop is the total sum
    Q1_all_norm = Q1_all.norm(p=2).clamp(min=1e-12)
    if Q2_used:
        Q2_all = partial_Q2
        Q2_all_norm = Q2_all.norm(p=2).clamp(min=1e-12)
    
    for module_name in layer_grouped_names.keys():                    
        partialQ = partial_Q1_dict[module_name] 
        c_star = optimal_scale_p(Q1_all, partialQ, 2)
        rel_c = (Q1_all - c_star * partialQ).norm(p=2) / Q1_all_norm
        epoch_stats_acc["rel_L2_Q1all_c*partialQ"][module_name].append(rel_c.item())   

        Q1_mod_saved = Q1_mod_dict[module_name]
        c_star_mod = optimal_scale_p(Q1_all, Q1_mod_saved, 2)
        rel_c_mod = (Q1_all - c_star_mod * Q1_mod_saved).norm(p=2) / Q1_all_norm
        epoch_stats_acc["rel_L2_Q1all_c*Q1layer"][module_name].append(rel_c_mod.item())

        Q1_mod_diag = torch.diag(Q1_mod_saved.diag())
        c_star_diag = optimal_scale_p(Q1_all, Q1_mod_diag, 2)
        rel_c_diag = (Q1_all - c_star_diag * Q1_mod_diag).norm(p=2) / Q1_all_norm
        epoch_stats_acc["rel_L2_Q1all_c*diagQ1layer"][module_name].append(rel_c_diag.item())

        if Q2_used:
            partialQ = partial_Q2_dict[module_name] 
            c_star = optimal_scale_p(Q2_all, partialQ, 2)
            rel_c = (Q2_all - c_star * partialQ).norm(p=2) / Q2_all_norm
            epoch_stats_acc["rel_L2_Q2all_c*partialQ"][module_name].append(rel_c.item())
    return per_sample_grads, obj_non_opt_strict, obj_non_opt_relax

def snapshot_params(model):
    sum_abs_g = 0.0
    num_params = 0
    params_before = {} # To store snapshot optimizer.step()

    for name, p in model.named_parameters():
        params_before[name] = p.detach().clone()   
        if p.requires_grad and p.grad is not None:   
            g_opt = p.grad.detach()       
            if not torch.isfinite(g_opt).all():
                # it happened with (scaler and mixed_precision) some inf to appear
                print(f"Non-finite grad in {name}: max={g_opt.abs().max().item()}")
                return {}, None      
            num_params += p.numel()
            sum_abs_g += g_opt.abs().sum().item()
    avg_abs_g = sum_abs_g / num_params
    return params_before, avg_abs_g

def objective_improvement_and_magnitude_dg(model, params_before, per_sample_grads, 
                                           epoch_stats_acc, collecting_stats, 
                                           obj_non_opt_strict, obj_non_opt_relax):
    sum_abs_dg = 0.0
    num_params = 0
    Gdg_opt_all = None    
    for name, p in model.named_parameters():
        if p.requires_grad:
            # Calculate squared L2 norm of the update
            dg_opt = (p.detach() - params_before[name])
            del params_before[name] # free memory
            num_params += p.numel()
            sum_abs_dg += dg_opt.abs().sum()
            if collecting_stats and name in per_sample_grads:
                Gdg = torch.einsum("b...,...->b", per_sample_grads[name], dg_opt)
                if Gdg_opt_all is None:
                    Gdg_opt_all = Gdg
                else:
                    Gdg_opt_all += Gdg
                del per_sample_grads[name] # free memory
    params_before = {} # free memory
    avg_abs_dg = sum_abs_dg / num_params
    if collecting_stats:
        obj_opt_strict = (Gdg_opt_all >= -1e-8).sum() # strict -> indicator function
        obj_opt_relax = Gdg_opt_all.clamp(min=0).sum() # relaxed -> hinge/relu function   
        impr_relaxed = 1.0 - obj_opt_relax / (obj_non_opt_relax+1e-12)
        impr_strict = 1.0 - obj_opt_strict / (obj_non_opt_strict+1e-12)
        epoch_stats_acc["relaxed_objective"].append(obj_opt_relax.item())
        epoch_stats_acc["strict_objective"].append(obj_opt_strict.item())
        epoch_stats_acc["improvement_relaxed"].append(impr_relaxed.item())
        epoch_stats_acc["improvement_strict"].append(impr_strict.item())        
    return avg_abs_dg



def plot_mean_std_dashed(data_dict: dict, layer_names: list, title: str, y_label: str, std_lines: bool = True):
    means = [float(np.mean(data_dict[l])) for l in layer_names]
    stds  = [float(np.std(data_dict[l])) for l in layer_names]
    x = list(range(len(layer_names)))
    upper = [m + s for m, s in zip(means, stds)]
    lower = [m - s for m, s in zip(means, stds)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=means, name="mean", mode="lines+markers",
                                line=dict(color="rgb(0,90,200)", width=2)))
    if std_lines:
        fig.add_trace(go.Scatter(x=x, y=upper, name="mean+std", mode="lines",
                                    line=dict(color="rgba(0,90,200,0.6)", dash="dot")))
        fig.add_trace(go.Scatter(x=x, y=lower, name="mean-std", mode="lines",
                                    line=dict(color="rgba(0,90,200,0.6)", dash="dot")))
    fig.update_layout(title=title, xaxis_title="Layer index", yaxis_title=y_label,
                        template="simple_white",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig  # return raw Plotly Figure


# Helper to compute density coordinates
def get_density_coords(data, bins=100):
    if len(data) == 0:
        return None, None
    
    # Handle case with zero variance (all values identical)
    if np.min(data) == np.max(data):
        # Create a spike
        val = data[0]
        return np.array([val-1e-6, val, val+1e-6]), np.array([0, 1.0, 0])

    # Compute histogram density
    # 'doane' is usually good for non-normal distributions, or use fixed integer
    counts, bin_edges = np.histogram(data, bins=bins, density=True)
    # Calculate bin centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, counts

def plot_pdf_differences(A, B_list, labels, title, xlabel="Value"):
    """
    Plots the PDF of A and the PDFs of shifted differences D_i using Plotly.
    
    D_i = [mean(A) + (b - a) for a, b in zip(A, B_i)]
    
    Args:
        A (list or np.array): The baseline distribution.
        B_list (list of lists/arrays): A list containing the comparison distributions B1, B2, ...
        labels (list of str): Labels for the legend corresponding to B_list.
        title (str): Plot title.
        xlabel (str): Label for the x-axis.
        
    Returns:
        fig (plotly.graph_objects.Figure): The generated Plotly figure.
    """
    A = np.array(A)
    mean_A = np.mean(A)    
    fig = go.Figure()
    if len(A) <= 1 or np.std(A) < 1e-8:
        return fig  # Cannot plot meaningful PDF
    
    # 1. Plot PDF of A
    xs_A, ys_A = get_density_coords(A)
    if xs_A is not None:
        max_density = np.max(ys_A)
        fig.add_trace(go.Scatter(
            x=xs_A, 
            y=ys_A, 
            mode='lines', 
            name='base',
            line=dict(color='black', width=2, dash='dash')
        ))
    
    # Add dashed vertical line for mean_A
    if xs_A is not None and max_density > 0:
        fig.add_trace(go.Scatter(
            x=[mean_A, mean_A],
            y=[0, max_density * 1.1],
            mode='lines',
            name=f"{mean_A:.4f}",
            line=dict(color='black', width=2, dash='dash')
        ))
    
    # 2. Plot PDFs of D_i
    # Use a color palette
    colors = [
        "#228bd6", '#ff7f0e', '#2ca02c', '#d62728', "#320c56", 
        '#8c564b', "#f16ac8", '#7f7f7f', '#bcbd22', '#17becf'
    ]
    
    for i, B in enumerate(B_list):
        B = np.array(B)            
        D_i = mean_A + (B - A)    
        # Filter NaNs in result
        D_i = D_i[np.isfinite(D_i)]
        
        xs_D, ys_D = get_density_coords(D_i)
        
        if xs_D is not None:
            color = colors[i % len(colors)]
            fig.add_trace(go.Scatter(
                x=xs_D, 
                y=ys_D, 
                mode='lines', 
                name=f"diff({labels[i]}, base)",
                line=dict(color=color, width=2),
                opacity=0.8
            )) 

    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title="Density",
        template="simple_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig