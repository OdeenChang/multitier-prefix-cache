# Shallow-Recompute, Deep-Offload: Multi-Tier LLM Prefix Caching

Artifact repository for **Yuyang Zhang**, *"Shallow-Recompute, Deep-Offload: The Telescoping Value Law and Contiguous Split Architecture for Multi-Tier LLM Prefix Caching"* (2026).

## Key Results Verified by This Repository
1. **Exact Adversarial Theorem Verifiers (`src/verify_theorems.cpp`)**:
   - **Theorem 1**: Unbounded negative utility of blind multi-tier offloading (`Cost(Blind)/Cost(No-T2)` up to `43.1×` even with infinite Tier-2 capacity).
   - **Theorem 2**: Exact $\Omega(c_{\max}/\tau_r)$ separation (`4.81×` to `94.59×`, verified to `1e-9`) between single-tier uncapped `Sym-Landlord` and Telescoping `SplitTier-LL` in HBM.
   - **Theorem 3**: Exact HiGHS 2-tier MILP (`scripts/exact_2tier_milp_v2.py`) proving zero-MSA **`OPT_PC_ContigSplit == OPT_GT_GT`** under both Copy-Keep SSD (`1122.0 == 1122.0`, `-84.4%` writes vs `OPT_PC_PC`) and Exclusive Tier-2 (`1272.0 == 1272.0`).
   - **Theorem 4**: Parallel compute–I/O overlap minimax law verified both analytically (`scripts/roofline_h100_projection.py`) and physically on **RTX 5060 + Cold Samsung NVMe SSD + `Qwen2.5-7B-Instruct`** (`scripts/gpu_nvme_overlap_bench.py`, `scripts/gpu_nvme_contention_bench.py`).
   - **Theorem 5**: Exact $M$-tier online competitive bounds via Telescoping Landlord + Ski-Rental Write Admission ($\le 2\times$ write-gate competitive factor across all repetition counts $m$).
2. **4 Production Traces (`1.26B` Blocks, 2-Tier + 3-Tier, `src/multitier_benchmark.cpp`)**:
   - Zero-MSA `ContigSplit` gains **`+10.5` to `+53.5 pp` NetLSR** over stock `Blind-PC+PC` on NVMe while cutting SSD writes by **`84.6%` to `98.9%`** (up to `94×` flash endurance).
   - 3-Tier `Telescope-3Tier-APL` cuts Tier-3 NVMe writes by **`81.1%`–`97.9%`** on `freeinference` (656M) and `chutes` (604M).
3. **1,200-Run True-CRN Two-Resource (GPU + Shared NVMe) Closed-Loop Queueing (`src/closed_loop_2tier_crn.cpp`)**:
   - `ContigSplit-LRU` drops burst collapse rate from **`18/20–19/20` (`Blind-PC+PC`) down to `0/20`**, cutting median P99 TTFT by **`70%–76%`** and SSD writes by **`72%–86%`**.

## Quick Reproduction
```bash
make verify      # Exact C++ adversarial theorem verifier (Theorems 1-5)
make milp        # Exact HiGHS 2-tier MILP (Copy-Keep + Exclusive + real slices)
make closedloop  # 1,200-run True-CRN two-resource closed-loop queueing study
make mooncake    # Mooncake-Conv & Tool 2-tier + 3-tier + Pareto sweep
make figures     # Regenerate all 5 vector PDF figures
make paper       # Compile paper/main.pdf via tectonic
make audit       # Automated end-to-end consistency audit
```
