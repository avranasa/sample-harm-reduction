"""
This script benchmarks the computation of the Q matrix under the SGD optimization. 
It compares the naive baseline approach (expanding per-sample gradients into full blocks 
before dot products) against efficient Khatri-Rao  product-based formulations that bypass 
the materialization of the full per gradient matrix providing signgificant processing speed 
and GPU memory savings.
"""

import torch
import torch.nn.functional as F
import time
import math

def benchmark_per_config(B, d_in, d_out, try_baseline=True, device="cuda", dtype=torch.float32, num_repeats=10):
    # Random tensors
    x = torch.randn(B, d_in, device=device, dtype=dtype)
    grad_y = torch.randn(B, d_out, device=device, dtype=dtype)
    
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
                per_sample_grad_w = grad_y.unsqueeze(2) * x.unsqueeze(1)
                grad_w_flat = per_sample_grad_w.flatten(start_dim=1)
                Q_bias = grad_y @ grad_y.t()
                Q_weight = grad_w_flat @ grad_w_flat.t()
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
                Q_bias = grad_y @ grad_y.t()
                Q_weight = grad_w_flat @ grad_w_flat.t()
                Q_baseline = Q_weight + Q_bias
                
                torch.cuda.synchronize()
                baseline_times.append((time.perf_counter() - t0) * 1000) # ms
                baseline_mems.append(torch.cuda.max_memory_allocated(device) / (1024**2)) # MB

                # Clear temporary tensors to avoid OOM in subsequent repeats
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

    # Clean up baseline inputs
    torch.cuda.empty_cache()

    # Re-setup for Khatri-Rao to ensure a clean slate
    x = torch.randn(B, d_in, device=device, dtype=dtype)
    grad_y = torch.randn(B, d_out, device=device, dtype=dtype)
    eye_B = torch.eye(B, device=device, dtype=dtype)

    # -----------------------
    # Khatri-Rao Benchmark
    # -----------------------
    kr_times = []
    kr_mems = []
    for _ in range(num_repeats):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        
        t0 = time.perf_counter()
        
        Q_bias = grad_y @ grad_y.t()
        Q_optimized = (x @ x.t() + eye_B) * Q_bias
        
        torch.cuda.synchronize()
        kr_times.append((time.perf_counter() - t0) * 1000) # ms
        kr_mems.append(torch.cuda.max_memory_allocated(device) / (1024**2)) # MB
        
        del Q_bias, Q_optimized
        
    avg_kr_time = sum(kr_times) / num_repeats
    avg_kr_mem = sum(kr_mems) / num_repeats
    std_kr_time = math.sqrt(sum((t - avg_kr_time)**2 for t in kr_times) / num_repeats)
    std_kr_mem = math.sqrt(sum((m - avg_kr_mem)**2 for m in kr_mems) / num_repeats)

    # -----------------------
    # Reporting
    # -----------------------
    time_imp = (avg_baseline_time - avg_kr_time) / avg_baseline_time * 100 
    mem_imp = (avg_baseline_mem - avg_kr_mem) / avg_baseline_mem * 100 
    
    print(f"Config (B={B}, d_in={d_in}, d_out={d_out}):")
    if baseline_failed:
        print(f"  Baseline: OOM")
    else:
        print(f"  Baseline: {avg_baseline_time:.4f} ({std_baseline_time:.4f}) ms, {avg_baseline_mem:.2f} ({std_baseline_mem:.2f}) MB")
    print(f"  Kharti-Rao: {avg_kr_time:.4f} ({std_kr_time:.4f}) ms ({time_imp:.1f}% imp.), {avg_kr_mem:.2f} ({std_kr_mem:.2f}) MB ({mem_imp:.1f}% imp.)")
    print("-" * 30)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # ==========================================================
    # RUN THE script multiple times to warm up the GPU and get more stable measurements
    # ==========================================================

    # Configurateion (B, d_in, d_out, try_baseline)
    # I have seen that if a configuration causes Out of Memory (OOM) for the baseline 
    # it might affect the Khatri-Rao benchmark as well. So better to avoid the OOM.
    configs = [
        (128, 64, 10, True),
        (512, 64, 10, True),   
        (2048, 64, 10, True),
        (128, 64, 100, True), 
        (512, 64, 100, True),
        (2048, 64, 100, True),  
        (256, 2048, 100, True), 
        (1024, 2048, 100, True),
        (4096, 2048, 100, True), 
        (256, 2048, 1000, True), 
        (1024, 2048, 1000, False),
        (4096, 2048, 1000, False), 
    ]
    
    for B, d_in, d_out, try_baseline in configs:
        benchmark_per_config(B, d_in, d_out, try_baseline, device=device)

