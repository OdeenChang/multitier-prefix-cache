# Shallow-Recompute, Deep-Offload: Multi-Tier LLM Prefix Caching

Artifact repository for **Yuyang Zhang**, *"Shallow-Recompute, Deep-Offload: The Telescoping Value Law and Contiguous Split Architecture for Multi-Tier LLM Prefix Caching"* (2026).

## Key Results Verified by This Repository
1. **Exact Numerical Instance & Boundary Checker (`src/verify_theorems.cpp`)**:
   - **Theorem 1**: State-machine verification of unbounded negative utility of blind offloading (finite-$R$ eviction-time Copy-Keep `1.38×–34.57×`, steady-state Copy-Keep `1.38×–34.48×`, Exclusive `1.72×–43.10×`).
   - **Theorem 2**: Exact $\Omega(c_{\max}/\tau_r)$ weighted single-object separation (`2.68×` to `94.59×` across $k_1 \in \{2, 4, 8\}$, verified to `1e-9`) between uncapped `Sym-Landlord` and Telescoping `SplitTier-LL` in HBM.
   - **Theorem 3**: Exact HiGHS additive-cost 2-tier MILP (`scripts/exact_2tier_milp_v2.py`) proving zero-MSA **`OPT_PC_ContigSplit == OPT_GT_GT`** on alternating 2-chain instances under both Copy-Keep (`1122.0 == 1122.0`, `-84.4%` writes vs `OPT_PC_PC`) and Exclusive (`1272.0 == 1272.0`), plus explicit write-payback and capacity-starvation boundary checks.
   - **Theorem 4**: Exact discrete minimax overlap $d_{\mathrm{int}}^* = \arg\min_{\{\lfloor d^*\rfloor, \lceil d^*\rceil\}} T_{\mathrm{par}}(d)$ (including asymmetric edge case $L=2, \alpha=1, \beta=16, \tau_r=16$) + physical RTX 5060 + Samsung NVMe check on stock `Qwen2.5-7B-Instruct` (`scripts/gpu_nvme_overlap_bench.py`, `scripts/gpu_nvme_contention_bench.py`) + H100/B200 analytical roofline (`scripts/roofline_h100_projection.py`).
   - **Theorem 5**: Abstract $K$-tier demand-paging competitive bounds (`Virtual-Telescope-LL`) + exact isolated-block Ski-Rental $\le 2.00\times$ check (including non-divisible $v=0.6, w=1.0 \implies 1.8333\times$).
2. **4 Production Traces (`1.26B` Blocks, 2-Tier + 3-Tier, `src/multitier_benchmark.cpp`)**:
   - Exact integer logical write counters (`t2_wr`, `t3_wr`) and exact `hit2_flag` service-source snapshots.
   - Zero-MSA `ContigSplit` outperforms `Blind-PC+PC` by **`+10.4` to `+53.5 pp` NetLSR** on NVMe while cutting logical SSD writes by **`84.6%` to `99.5%`**.
   - 3-Tier `Telescope-3Tier-APL` cuts logical Tier-3 NVMe writes by **`81.1%`–`97.9%`** on `freeinference` (656M) and `chutes` (604M).
3. **1,200-Run Event-Accurate True-CRN Two-Resource (GPU + Shared NVMe) Closed-Loop Study (`src/closed_loop_2tier_crn.cpp`)**:
   - Event-accurate HBM/Tier-2 residency (lookups at service start, commits at completion, Tier-2 reads gated by async write completion `ready_t <= t_start`), exact in-window ($t_{\mathrm{done}} \le 120\text{ s}$) completed throughput, and explicit post-horizon censoring percentage (`censored_pct`).
   - `ContigSplit-LRU` drops burst SLA exceedance (`P99 >= 5s`) from **`18/20–19/20` (`Blind-PC+PC`) down to `0/20`**, raises in-window completed throughput by up to **`+48.0%`** (`5.21` vs `3.52 turns/s`), and cuts logical SSD writes by **`68%–83%`**.

## Quick Reproduction
```bash
make verify      # Exact C++ instance & boundary checker (Theorems 1-5)
make milp        # Exact HiGHS 2-tier additive-cost MILP
make closedloop  # 1,200-run event-accurate True-CRN two-resource closed-loop study
make mooncake    # Mooncake-Conv & Tool 2-tier + 3-tier + Pareto sweep
make roofline    # H100/B200 analytical roofline projections
make figures     # Regenerate all 5 vector PDF figures
make paper       # Compile paper/main.pdf via tectonic
make audit       # Automated numerical consistency audit
```
