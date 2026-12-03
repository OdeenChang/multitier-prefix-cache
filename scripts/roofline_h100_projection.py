#!/usr/bin/env python3
"""
Analytical Roofline Calibration for Paper B:
Maps our exact Theorem 4 overlap formula and critical-depth cut d* across real hardware regimes:
  1. RTX 5060 Laptop (NF4 Qwen2.5-7B, measured directly in gpu_nvme_overlap.json)
  2. H100 SXM5 FP16 + Llama-3-70B (328 KB/tok KV) + Shared Gen4 NVMe (1.5 GB/s & 3.0 GB/s per req)
  3. H100 SXM5 FP16 + Llama-3-70B + InfiniBand/RDMA (12.5 GB/s per req)
  4. B200 FP8 + Llama-3-70B + Shared Gen5 NVMe (2.5 GB/s per req)

All FLOPs and KV bytes derived directly from exact Transformer architecture formulas:
  Prefill FLOPs per token at depth d (with 1-token causal attention):
    FFN + QKV/O projections: 2 * N_params_active  (constant alpha term!)
    Attention (QK^T + AV):   4 * n_layers * n_q_heads * head_dim * d  (linear beta*d term!)
  KV bytes per token (bf16/fp16):
    2 * n_layers * n_kv_heads * head_dim * 2 bytes
"""

import json
import math

def analyze_hw(name, n_params_b, n_layers, n_q_heads, n_kv_heads, head_dim,
               eff_tflops, bw_gbps, L=32768, block_tok=64):
    kv_bytes_per_tok = 2 * n_layers * n_kv_heads * head_dim * 2  # fp16/bf16
    kv_mb_total = L * kv_bytes_per_tok / 1e6

    # Per-block (block_tok tokens) compute time at starting token depth d_tok
    flops_const_per_tok = 2.0 * n_params_b * 1e9
    flops_attn_per_tok_per_depth = 4.0 * n_layers * n_q_heads * head_dim

    n_blk = L // block_tok
    alpha_ms = (block_tok * flops_const_per_tok + 0.5 * block_tok * (block_tok - 1) * flops_attn_per_tok_per_depth) / (eff_tflops * 1e9)
    beta_ms = (block_tok * block_tok * flops_attn_per_tok_per_depth) / (eff_tflops * 1e9)
    tau_r_ms = (block_tok * kv_bytes_per_tok) / (bw_gbps * 1e6)

    # Critical read depth d_r* (in tokens) where marginal compute == IO read time
    d_r_blk = max(0.0, (tau_r_ms - alpha_ms) / beta_ms)
    d_r_tok = int(min(L, round(d_r_blk * block_tok)))

    # Full GPU recompute & Full IO load
    t_gpu = sum(alpha_ms + beta_ms * i for i in range(n_blk))
    t_io = n_blk * tau_r_ms

    # Optimal Parallel Contiguous Split d*_ovl minimizing max(T_comp(0..d), T_io(d..L))
    best_d_blk, best_par = 0, 1e18
    cum_comp = 0.0
    for d in range(n_blk + 1):
        io_rem = (n_blk - d) * tau_r_ms
        par = max(cum_comp, io_rem)
        if par < best_par:
            best_par = par
            best_d_blk = d
        if d < n_blk:
            cum_comp += (alpha_ms + beta_ms * d)

    d_ovl_tok = best_d_blk * block_tok
    return {
        "regime": name,
        "L_tokens": L,
        "kv_kb_per_tok": round(kv_bytes_per_tok / 1024.0, 1),
        "kv_total_mb": round(kv_mb_total, 1),
        "alpha_ms_per_64tok": round(alpha_ms, 3),
        "beta_ms_per_64tok_blk": round(beta_ms, 5),
        "tau_r_ms_per_64tok": round(tau_r_ms, 3),
        "d_r_star_tokens": d_r_tok,
        "d_ovl_star_tokens": d_ovl_tok,
        "full_gpu_ms": round(t_gpu, 1),
        "full_io_ms": round(t_io, 1),
        "par_split_ms": round(best_par, 1),
        "speedup_vs_gpu": round(t_gpu / best_par, 2),
        "speedup_vs_io": round(t_io / best_par, 2),
        "ssd_write_saved_pct": round(100.0 * d_ovl_tok / L, 1),
    }


def main():
    # Llama-3-70B: 70B params, 80 layers, 64 Q heads, 8 KV heads, 128 head_dim (320 KB/tok bf16)
    # Qwen2.5-32B: 32.5B params, 64 layers, 40 Q heads, 8 KV heads, 128 head_dim (256 KB/tok bf16)
    # Llama-2-13B (MHA): 13B params, 40 layers, 40 Q heads, 40 KV heads, 128 head_dim (800 KB/tok fp16)
    configs = [
        ("H100-FP16 (4xTP) Llama-3-70B | Shared NVMe (1.5 GB/s)", 70.0, 80, 64, 8, 128, 2200.0, 1.5, 32768),
        ("H100-FP16 (4xTP) Llama-3-70B | Dedicated NVMe (3.5 GB/s)", 70.0, 80, 64, 8, 128, 2200.0, 3.5, 32768),
        ("H100-FP16 (4xTP) Llama-3-70B | RDMA (12.5 GB/s)", 70.0, 80, 64, 8, 128, 2200.0, 12.5, 32768),
        ("H100-FP16 (1x) Qwen2.5-32B | Shared NVMe (1.5 GB/s)", 32.5, 64, 40, 8, 128, 600.0, 1.5, 32768),
        ("H100-FP16 (1x) Llama-2-13B MHA | Dedicated NVMe (3.5 GB/s)", 13.0, 40, 40, 40, 128, 600.0, 3.5, 16384),
        ("B200-FP8 (4xTP) Llama-3-70B | Shared Gen5 NVMe (2.5 GB/s)", 70.0, 80, 64, 8, 128, 6000.0, 2.5, 32768),
    ]
    rows = [analyze_hw(*c) for c in configs]
    print(f"{'Datacenter Regime':<58} {'L':>6} {'d_r*':>7} {'d_ovl*':>7} {'GPU(ms)':>8} {'IO(ms)':>8} {'Par(ms)':>8} {'vsIO':>6} {'WrSav%':>7}")
    print("-" * 124)
    for r in rows:
        print(f"{r['regime']:<58} {r['L_tokens']:6d} {r['d_r_star_tokens']:7d} {r['d_ovl_star_tokens']:7d} "
              f"{r['full_gpu_ms']:8.1f} {r['full_io_ms']:8.1f} {r['par_split_ms']:8.1f} "
              f"{r['speedup_vs_io']:5.2f}x {r['ssd_write_saved_pct']:6.1f}%")
    from pathlib import Path
    out_p = Path(__file__).resolve().parent.parent / "results" / "roofline_datacenter.json"
    with open(out_p, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
