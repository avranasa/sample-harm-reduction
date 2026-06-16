"""
This script benchmarks the computation of the Q matrix under the AdamW optimization schema. 
Because AdamW's updates are more intricate, the Q_1 matrix requires incorporating non-negative
scaling vectors (tau_w, tau_b). This script compares a naive, memory-intensive construction 
against more memory-efficient factorizations, like the Khatri-Rao product properties and 
low-rank tracking, measuring speed and memory consumption.
"""

import torch
import torch.nn.functional as F
import time
import math

def benchmark_per_config(B, d_in, d_out, r, try_baseline=True, device="cuda", dtype=torch.float32, num_repeats=10):
    # Random tensors
    x = torch.randn(B, d_in, device=device, dtype=dtype)
    grad_y = torch.randn(B, d_out, device=device, dtype=dtype)    
    tau_w = torch.rand(d_out, d_in, device=device, dtype=dtype) # In practice are non-negative
    tau_b = torch.rand(d_out, device=device, dtype=dtype)
    
    # Clamp rank r to not exceed maximum possible dimensions
    r = min(r, d_in, d_out)
    
    # -----------------------
    # Baseline Benchmark
    # -----------------------
    baseline_times = []
    baseline_mems = []
    baseline_failed = False
    
    # Warmup
    if try_baseline:
        try:
            for _ in range(5):
                per_sample_grad_w = grad_y.unsqueeze(2) * x.unsqueeze(1) # [B, d_out, d_in]
                grad_w_flat = per_sample_grad_w.flatten(start_dim=1)     # [B, d_out * d_in]
                
                # Note: flattened tau_w to match flattened grad_w_flat
                Q_weight = (grad_w_flat * tau_w.view(1, -1)) @ grad_w_flat.t()   
                Q_bias = (grad_y * tau_b.unsqueeze(0)) @ grad_y.t()
                Q_baseline = Q_weight + Q_bias
        except RuntimeError:
            baseline_failed = True

    # ------------------
    # Measure baseline
    # ------------------
    if not baseline_failed and try_baseline:
        try:
            for _ in range(num_repeats):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
                
                t0 = time.perf_counter()
                
                per_sample_grad_w = grad_y.unsqueeze(2) * x.unsqueeze(1) 
                grad_w_flat = per_sample_grad_w.flatten(start_dim=1)                     
                Q_bias = (grad_y * tau_b.unsqueeze(0)) @ grad_y.t()
                Q_weight = (grad_w_flat * tau_w.view(1, -1)) @ grad_w_flat.t()   
                Q_baseline = Q_weight + Q_bias
                
                torch.cuda.synchronize()
                baseline_times.append((time.perf_counter() - t0) * 1000) # ms
                baseline_mems.append(torch.cuda.max_memory_allocated(device) / (1024**2)) # MB

                # Clear temporary tensors
                del per_sample_grad_w, grad_w_flat, Q_bias, Q_weight, Q_baseline
                
            avg_baseline_time = sum(baseline_times) / num_repeats
            avg_baseline_mem = sum(baseline_mems) / num_repeats
            std_baseline_time = math.sqrt(sum((t - avg_baseline_time)**2 for t in baseline_times) / num_repeats)
            std_baseline_mem = math.sqrt(sum((m - avg_baseline_mem)**2 for m in baseline_mems) / num_repeats)
        except RuntimeError:
            baseline_failed = True
            avg_baseline_time = float('inf')
            avg_baseline_mem = float('inf')
            std_baseline_time = 0.0
            std_baseline_mem = 0.0
    else:
        avg_baseline_time = float('inf')
        avg_baseline_mem = float('inf')
        std_baseline_time = 0.0
        std_baseline_mem = 0.0

    # Clean up baseline temporary buffers but keep inputs
    torch.cuda.empty_cache()

    # -----------------------
    # Khatri-Rao Benchmark (AdamW SVD Trick)
    # -----------------------
    kr_times = []
    kr_mems = []
    for _ in range(num_repeats):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        
        t0 = time.perf_counter()
        
        # --- Khatri-Rao Trick with SVD ---
        # SVD is part of the computation cost so we include it in the timing
        U, S, Vh = torch.linalg.svd(tau_w, full_matrices=False)
        u = U[:, :r].t().unsqueeze(1)       # [r, 1, d_out]
        s = S[:r].view(r, 1, 1)             # [r, 1, 1]
        v = Vh[:r, :].unsqueeze(1)          # [r, 1, d_in]

        Gx = (x * v) @ x.t()                # [r, B, B]
        Gy = (grad_y * u) @ grad_y.t()      # [r, B, B]

        Q_weight_kr = (s * Gx * Gy).sum(dim=0) # Sum over rank -> [B, B]
        Q_bias_kr = (grad_y * tau_b.unsqueeze(0)) @ grad_y.t()
        Q_optimized = Q_weight_kr + Q_bias_kr
        
        torch.cuda.synchronize()
        kr_times.append((time.perf_counter() - t0) * 1000) # ms
        kr_mems.append(torch.cuda.max_memory_allocated(device) / (1024**2)) # MB
        
        del U, S, Vh, u, s, v, Gx, Gy, Q_weight_kr, Q_bias_kr, Q_optimized
        
    avg_kr_time = sum(kr_times) / num_repeats
    avg_kr_mem = sum(kr_mems) / num_repeats
    std_kr_time = math.sqrt(sum((t - avg_kr_time)**2 for t in kr_times) / num_repeats)
    std_kr_mem = math.sqrt(sum((m - avg_kr_mem)**2 for m in kr_mems) / num_repeats)

    # -----------------------
    # Reporting
    # -----------------------
    time_imp = (avg_baseline_time - avg_kr_time) / avg_baseline_time * 100 
    mem_imp = (avg_baseline_mem - avg_kr_mem) / avg_baseline_mem * 100 
    
    print(f"Config (B={B}, d_in={d_in}, d_out={d_out}, rank={r}):")
    if baseline_failed:
        print(f"  Baseline: OOM")
    else:
        print(f"  Baseline: {avg_baseline_time:.4f} ({std_baseline_time:.4f}) ms, {avg_baseline_mem:.2f} ({std_baseline_mem:.2f}) MB")
    print(f"  Khatri-Rao SVD: {avg_kr_time:.4f} ({std_kr_time:.4f}) ms ({time_imp:.1f}% imp.), {avg_kr_mem:.2f} ({std_kr_mem:.2f}) MB ({mem_imp:.1f}% imp.)")
    print("-" * 30)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"    
    # ==========================================================
    # RUN THE script multiple times to warm up the GPU and get more stable measurements
    # ==========================================================
    
    # rank to use for approximation. 5 is common for heavily reduced representations 
    approx_rank = 5

    # Configuration (B, d_in, d_out, try_baseline)
    configs = [
        (128, 384, 10, True),
        (512, 384, 10, True),   
        (2048, 384, 10, True),
        (128, 384, 100, True), 
        (512, 384, 100, True),
        (2048, 384, 100, True),  
        (256, 768, 200, True),
        (1024, 768, 200, True), 
        (4096, 768, 200, True), 
        (256, 768, 1000, True),
        (1024, 768, 1000, True),
        (4096, 768, 1000, False),
        #(128, 4096, 32000, True)
    ]
    
    for B, d_in, d_out, try_baseline in configs:
        benchmark_per_config(B, d_in, d_out, approx_rank, try_baseline, device=device)
