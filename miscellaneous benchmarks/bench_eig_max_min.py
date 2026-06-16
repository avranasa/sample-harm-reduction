"""
This script benchmarks different algorithms for approximating the extremal (min/max) eigenvalues 
of positive semi-definite matrices (e.g., our Q matrix). It compares standard eigenvalue 
decompositions (like torch.linalg.eigvalsh) against iterative methods such as power iteration, 
shifted power iteration, inverse iteration, and the Lanczos algorithm to evaluate speed and accuracy 
trade-offs. We chose Lanczos as the best method for our publication.
"""

import argparse
import time
import torch

def power_iteration_max(q: torch.Tensor, iters: int) -> torch.Tensor:
    v = torch.randn(q.shape[0], device=q.device, dtype=q.dtype)
    v = v / v.norm()
    for _ in range(iters):
        v = q @ v
        v = v / v.norm()
    return (v @ (q @ v)) / (v @ v)

def power_iteration_min_shifted(q: torch.Tensor, iters: int, mu: torch.Tensor) -> torch.Tensor:
    # Estimate max eigenvalue of (mu*I - Q)
    v = torch.randn(q.shape[0], device=q.device, dtype=q.dtype)
    v = v / v.norm()
    for _ in range(iters):
        v = (mu * v) - (q @ v)
        v = v / v.norm()
    lambda_max_shifted = (v @ ((mu * v) - (q @ v))) / (v @ v)
    return mu - lambda_max_shifted

def inverse_iteration_min_solve(q: torch.Tensor, iters: int) -> torch.Tensor:
    v = torch.randn(q.shape[0], device=q.device, dtype=q.dtype)
    v = v / v.norm()
    for _ in range(iters):
        v = torch.linalg.solve(q, v)
        v = v / v.norm()
    return (v @ (q @ v)) / (v @ v)

def lanczos_extremal1(Q: torch.Tensor, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Lanczos tries to tri-diagonalize the matrix Q in the Krylov subspace spanned by {v, Q v, Q^2 v, ...} 
    # starting from a random vector v. It turns that tri-diagonalize is much cheaper than full diagonalization in the
    # eigenvector subspace (SVD), and the extremal eigenvalues of the tri-diagonal matrix approximate those of Q.
    # We use the classical 3-term Lanczos recurrence and optionally apply batched reorthogonalization
    # as a numerical correction on the residual vector. This keeps the tridiagonal coefficients consistent.
    B = Q.shape[0]
    v = torch.randn(B, device=Q.device, dtype=Q.dtype)
    v = v / v.norm()
    v_prev = torch.zeros_like(v)
    beta_prev = torch.tensor(0.0, device=Q.device, dtype=Q.dtype)
    alphas, betas = [], []
    V_stack = [v]  # Basis vectors used only for numerical reorthogonalization of residual
    for j in range(iters):
        w = Q @ v
        w = w - beta_prev * v_prev
        alpha = v @ w
        w = w - alpha * v

        # Full reorthogonalization as a corrective step (keeps 3-term alpha/beta definitions above)
        V_matrix = torch.stack(V_stack)
        w = w - V_matrix.T @ (V_matrix @ w)
        
        beta = w.norm()
        alphas.append(alpha)
        if beta.item() < 1e-12: 
            # If beta is zero it means Q^j is linear combination of {v, Q v, ..., Q^(j-1) v} and we have 
            # already found an invariant subspace containing the extremal eigenvalues, so we can stop.
            # It also means Q has at most j distinct eigenvalues, so we have already found all of them.
            break
        betas.append(beta)
        v_prev, v = v, w / beta
        beta_prev = beta
        V_stack.append(v) # the v is normalized and orthogonalized against all previous vectors
        
    alpha_diag = torch.stack(alphas)
    if len(alphas) <= 1:
        return alpha_diag[0], alpha_diag[0]
    
    k = len(alphas)
    t = torch.zeros((k, k), device=Q.device, dtype=Q.dtype)
    t.diagonal().copy_(alpha_diag)
    beta_stack = torch.stack(betas)[:k - 1]
    t.diagonal(1).copy_(beta_stack)
    t.diagonal(-1).copy_(beta_stack)
    
    eigs = torch.linalg.eigvalsh(t)
    return eigs[0], eigs[-1]



def lanczos_extremal(q: torch.Tensor, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = q.shape[0]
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
        return alpha_diag, alpha_diag
    
    k = len(alphas)
    t = torch.zeros((k, k), device=q.device, dtype=q.dtype)
    t.diagonal().copy_(alpha_diag)
    beta_stack = torch.stack(betas)[:k - 1]
    t.diagonal(1).copy_(beta_stack)
    t.diagonal(-1).copy_(beta_stack)
    
    eigs = torch.linalg.eigvalsh(t)
    return eigs[0], eigs[-1]

def bench_op(label: str, fn, runs: int, device: torch.device):
    if device.type == "cuda": torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs): fn()
    if device.type == "cuda": torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - start) * 1000.0 / runs
    print(f"{label:35s}: {avg_ms:8.3f} ms")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, default=2048)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    
    g = torch.randn(args.b, args.n, device=device, dtype=dtype)
    q = g @ g.t()
    mu = (g.norm()**2) + 1e-6 # Safe upper bound

    print(f"B={args.b}, N={args.n}, Device={device}\n" + "-"*50)
    # warmup
    for _ in range(100):
        garbage = torch.linalg.eigh(q)
    runs = 10
    
    bench_op("1) linalg.eigvalsh (baseline)", lambda: torch.linalg.eigvalsh(q), runs, device)
    bench_op("2) linalg.eigh", lambda: torch.linalg.eigh(q), runs, device)
    bench_op("3) Power Iter (Max)", lambda: power_iteration_max(q, args.iters), runs, device)
    bench_op("4) Shifted Power (Min)", lambda: power_iteration_min_shifted(q, args.iters, mu), runs, device)
    # Lanczos by far the best with respect to speed/accuracy tradeoff for both min and max
    # on T4 gpu with B=4096, 100 iters it is more than 10x faster than eigvalsh
    bench_op("5) Lanczos (Min/Max)", lambda: lanczos_extremal(q, args.iters), runs, device) 
    bench_op("6) Lanczos_all_orth (Min/Max)", lambda: lanczos_extremal1(q, args.iters), runs, device)   
    bench_op("7) Inverse Iter (Min, Solve)", lambda: inverse_iteration_min_solve(q, args.iters), runs, device)  # can get very slow

    with torch.no_grad():
        ref_eigs = torch.linalg.eigvals(q).real
        ref_max, ref_min = ref_eigs.max(), ref_eigs.min()
        
        methods = {
            "eigh": (torch.linalg.eigvalsh(q).max(), torch.linalg.eigvalsh(q).min()),
            "Power/Shift": (power_iteration_max(q, args.iters), power_iteration_min_shifted(q, args.iters, mu)),
            "Lanczos": lanczos_extremal(q, args.iters)[::-1], # returns min, max
            "Lanczos_AllOrth": lanczos_extremal1(q, args.iters)[::-1], # returns min, max
            "InvIter(Solve)": (None, inverse_iteration_min_solve(q, args.iters))
        }

        print("\nAccuracy Check (vs eigvals):")
        print(f"{'Method':15s} | {'Max Err (Rel)':15s} | {'Min Err (Rel)':15s}")
        for name, (m_max, m_min) in methods.items():
            err_max = f"{(m_max - ref_max).abs()/ref_max:.2e}" if m_max is not None else "N/A"
            err_min = f"{(m_min - ref_min).abs()/ref_min:.2e}" if m_min is not None else "N/A"
            print(f"{name:15s} | {err_max:15s} | {err_min:15s} | {m_min} | {m_max}")

if __name__ == "__main__":
    main()