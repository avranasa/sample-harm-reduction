"""
This script benchmarks different computational strategies for evaluating the dot product 
between per-sample gradients (G) and parameter updates (dg) — i.e., computing G @ dg. 
It compares a memory-heavy baseline against highly optimized `torch.einsum` and 
flattened matrix multiplication techniques, measuring both execution time (ms) and 
peak VRAM utilization to find the best method for avoiding Out-Of-Memory (OOM) errors.
"""

import torch
import torch.nn.functional as F
import time
import math

def benchmark_per_config(B, d_in, d_out, try_baseline=True, device="cuda", dtype=torch.float32, num_repeats=10):
    # Random tensors
    x = torch.randn(B, d_in, device=device, dtype=dtype)
    grad_y = torch.randn(B, d_out, device=device, dtype=dtype)
    dg_w = torch.randn(d_out, d_in, device=device, dtype=dtype)

    # -----------------------
    # Correctness Check
    # -----------------------
    if try_baseline:
        try:
            # calculate baseline
            per_sample_grad_w_check = grad_y.unsqueeze(2) * x.unsqueeze(1)
            Gdg_baseline_check = per_sample_grad_w_check.flatten(start_dim=1) @ dg_w.flatten()
            
            # calculate einsum
            Gdg_einsum_check = torch.einsum("bp,bq,qp->b", x, grad_y, dg_w)
            
            # calculate matmul
            Gdg_matmul_check = (x @ dg_w.t() * grad_y).sum(dim=1)
            
            # evaluate
            max_diff_einsum = torch.abs(Gdg_baseline_check - Gdg_einsum_check).max().item()
            is_close_einsum = torch.allclose(Gdg_baseline_check, Gdg_einsum_check, atol=1e-4, rtol=1e-3)
            
            max_diff_matmul = torch.abs(Gdg_baseline_check - Gdg_matmul_check).max().item()
            is_close_matmul = torch.allclose(Gdg_baseline_check, Gdg_matmul_check, atol=1e-4, rtol=1e-3)
            
            print(f"Correctness Check Einsum (B={B}, d_in={d_in}, d_out={d_out}): {'PASS' if is_close_einsum else 'FAIL'} (Max diff: {max_diff_einsum:.2e})")
            print(f"Correctness Check Matmul (B={B}, d_in={d_in}, d_out={d_out}): {'PASS' if is_close_matmul else 'FAIL'} (Max diff: {max_diff_matmul:.2e})")
            
            del per_sample_grad_w_check, Gdg_baseline_check, Gdg_einsum_check, Gdg_matmul_check
            torch.cuda.empty_cache()
        except RuntimeError:
            print(f"Correctness Check (B={B}, d_in={d_in}, d_out={d_out}): SKIPPED (OOM)")

    # -----------------------
    # Baseline Benchmark
    # -----------------------
    baseline_times = []
    baseline_mems = []
    baseline_failed = False

    # Warmup
    if try_baseline:
        try:
            for _ in range(500):
                per_sample_grad_w = grad_y.unsqueeze(2) * x.unsqueeze(1)
                # dg_w is (d_out, d_in). To matmul with (B, d_out*d_in), it needs to be 1D
                Gdg_baseline = per_sample_grad_w.flatten(start_dim=1) @ dg_w.flatten()
        except RuntimeError:
            baseline_failed = True

    # ------------------
    # Measure baseline
    # ------------------
    if not baseline_failed and try_baseline:
        try:
            per_sample_grad_w = grad_y.unsqueeze(2) * x.unsqueeze(1)
            for _ in range(num_repeats):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()

                Gdg_baseline = per_sample_grad_w.flatten(start_dim=1) @ dg_w.flatten()

                torch.cuda.synchronize()
                baseline_times.append((time.perf_counter() - t0) * 1000) # ms
                baseline_mems.append(torch.cuda.max_memory_allocated(device) / (1024**2)) # MB
                del Gdg_baseline
            del per_sample_grad_w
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

    # Re-setup for Einsum to ensure a clean slate
    x = torch.randn(B, d_in, device=device, dtype=dtype)
    grad_y = torch.randn(B, d_out, device=device, dtype=dtype)
    dg_w = torch.randn(d_out, d_in, device=device, dtype=dtype)

    # -----------------------
    # Einsum Benchmark
    # -----------------------
    einsum_times = []
    einsum_mems = []
    for _ in range(num_repeats):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        Gdg_einsum = torch.einsum("bp,bq,qp->b", x, grad_y, dg_w)

        torch.cuda.synchronize()
        einsum_times.append((time.perf_counter() - t0) * 1000) # ms
        einsum_mems.append(torch.cuda.max_memory_allocated(device) / (1024**2)) # MB
        del Gdg_einsum

    avg_einsum_time = sum(einsum_times) / num_repeats
    avg_einsum_mem = sum(einsum_mems) / num_repeats
    std_einsum_time = math.sqrt(sum((t - avg_einsum_time)**2 for t in einsum_times) / num_repeats)
    std_einsum_mem = math.sqrt(sum((m - avg_einsum_mem)**2 for m in einsum_mems) / num_repeats)

    # -----------------------
    # Matmul Benchmark
    # -----------------------
    matmul_times = []
    matmul_mems = []
    for _ in range(num_repeats):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        Gdg_matmul = (x @ dg_w.t() * grad_y).sum(dim=1)

        torch.cuda.synchronize()
        matmul_times.append((time.perf_counter() - t0) * 1000) # ms
        matmul_mems.append(torch.cuda.max_memory_allocated(device) / (1024**2)) # MB
        del Gdg_matmul

    avg_matmul_time = sum(matmul_times) / num_repeats
    avg_matmul_mem = sum(matmul_mems) / num_repeats
    std_matmul_time = math.sqrt(sum((t - avg_matmul_time)**2 for t in matmul_times) / num_repeats)
    std_matmul_mem = math.sqrt(sum((m - avg_matmul_mem)**2 for m in matmul_mems) / num_repeats)

    # -----------------------
    # Reporting
    # -----------------------
    time_imp = (avg_baseline_time - avg_einsum_time) / avg_baseline_time * 100 if avg_baseline_time != float('inf') else float('inf')
    mem_imp = (avg_baseline_mem - avg_einsum_mem) / avg_baseline_mem * 100 if avg_baseline_mem != float('inf') else float('inf')

    time_imp_matmul = (avg_baseline_time - avg_matmul_time) / avg_baseline_time * 100 if avg_baseline_time != float('inf') else float('inf')
    mem_imp_matmul = (avg_baseline_mem - avg_matmul_mem) / avg_baseline_mem * 100 if avg_baseline_mem != float('inf') else float('inf')

    print(f"Config (B={B}, d_in={d_in}, d_out={d_out}):")
    if baseline_failed:
        print(f"  Baseline: OOM")
    else:
        print(f"  Baseline: {avg_baseline_time:.4f} ({std_baseline_time:.4f}) ms, {avg_baseline_mem:.2f} ({std_baseline_mem:.2f}) MB")
    print(f"  Einsum: {avg_einsum_time:.4f} ({std_einsum_time:.4f}) ms ({time_imp:.1f}% imp.), {avg_einsum_mem:.2f} ({std_einsum_mem:.2f}) MB ({mem_imp:.1f}% imp.)")
    print(f"  Matmul: {avg_matmul_time:.4f} ({std_matmul_time:.4f}) ms ({time_imp_matmul:.1f}% imp.), {avg_matmul_mem:.2f} ({std_matmul_mem:.2f}) MB ({mem_imp_matmul:.1f}% imp.)")
    print("-" * 30)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # ==========================================================
    # RUN THE script multiple times to warm up the GPU and get more stable measurements
    # ==========================================================

    # Configuration (B, d_in, d_out, try_baseline)
    # I have seen that if a configuration causes Out of Memory (OOM) for the baseline
    # it might affect the benchmark as well. So better to avoid the OOM.
    configs = [
        (128, 64, 10, True, 500),
        (512, 64, 10, True, 500),
        (2048, 64, 10, True, 500),
        (128, 64, 100, True, 500),
        (512, 64, 100, True, 500),
        (2048, 64, 100, True, 500),
        (256, 2048, 100, True, 500),
        (1024, 2048, 100, True, 200),
        (4096, 2048, 100, True, 200),
        (256, 2048, 1000, True, 100),
        (1024, 2048, 1000, False, 50),
        (4096, 2048, 1000, False, 50),
    ]

    for B, d_in, d_out, try_baseline, num_repeats in configs:
        benchmark_per_config(B, d_in, d_out, try_baseline, device=device, num_repeats=num_repeats)