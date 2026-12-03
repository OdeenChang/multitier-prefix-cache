# Shallow-Recompute, Deep-Offload: Multi-Tier LLM Prefix Caching

Artifact repository for **Yuyang Zhang**, *"Shallow-Recompute, Deep-Offload: The Telescoping Value Law and Contiguous Split Architecture for Multi-Tier LLM Prefix Caching"* (2026).

## Key Results Verified by This Repository
1. **Exact Numerical Instance & Boundary Checker (`src/verify_theorems.cpp`)**:
   - **Theorem 1**: State-machine verification of unbounded negative utility of blind offloading ($L=64, R=50, \tau_r \in [80, 1500] > c_{\max}=73$: finite-$R$ eviction-time Copy-Keep `1.93×–36.23×`, steady-state Copy-Keep `1.93×–36.14×`, Exclusive `2.41×–45.18×`).
   - **Theorem 2**: Exact $\Omega(c_{\max}/\tau_r)$ weighted single-object separation (`2.68×` to `94.59×` across $k_1 \in \{2, 4, 8\}$, verified to `1e-9`) under the tightened premise $M\tau_r > 2c_s$ (with explicit regression check on $k_1=3,\tau_r=2,c_s=3$ at $M=2.5$ vs. $M=3.1$).
   - **Theorem 3**: Exact HiGHS additive-cost 2-tier MILP (`scripts/exact_2tier_milp_v2.py`) proving zero-MSA **`OPT_PC_ContigSplit == OPT_GT_GT`** on alternating 2-chain instances under both Copy-Keep (`1122.0 == 1122.0`, `-84.4%` writes vs `OPT_PC_PC`) and Exclusive (`1272.0 == 1272.0`), plus explicit write-payback tie ($L=3,\tau_w=1,R=1$), strict starvation, and asymmetric static-pinning ($L=4,k_2=4,\tau_w=2,R=10$) boundary checks.
   - **Theorem 4**: Exact discrete minimax overlap $d_{\mathrm{int}}^* = \arg\min_{\{\lfloor d^*\rfloor, \lceil d^*\rceil\}} T_{\mathrm{par}}(d)$ (including asymmetric edge case $L=2, \alpha=1, \beta=16, \tau_r=16$) + physical RTX 5060 + Samsung NVMe check on stock `Qwen2.5-7B-Instruct` (`scripts/gpu_nvme_overlap_bench.py`, `scripts/gpu_nvme_contention_bench.py`) + H100/B200 analytical roofline (`scripts/roofline_h100_projection.py`).
   - **Theorem 5**: Abstract $K$-tier HBM-inserting demand-paging competitive bounds (`Virtual-Telescope-LL`, verified via 200-step exact DP + explicit HBM-bypass counterexample showing ratio $\to 11\times$) + exact isolated-block Ski-Rental $\le 2.00\times$ check (including non-divisible $v=0.6, w=1.0 \implies 1.8333\times$).
2. **4 Production Traces (`1.26B` Blocks, 2-Tier + 3-Tier, `src/multitier_benchmark.cpp`)**:
   - Exact integer logical write counters (`t2_wr`, `t3_wr`), clean separation of service-time snapshots (`hit2_flag` / `src_tier`) from post-update backing state, and leaf-to-root Exclusive removal.
   - Zero-MSA `ContigSplit-APL` outperforms `Blind-PC+PC` by **`+10.35` to `+53.49 pp` NetLSR** on NVMe while cutting logical SSD writes by **`87.8%` to `99.5%`** across all four traces.
   - 3-Tier gap-tolerant `Telescope-3Tier-APL` cuts logical Tier-3 NVMe writes by **`81%–98%`** on `freeinference` (656M) and `chutes` (604M).
3. **1,400-Run Event-Accurate True-CRN Two-Resource (GPU + Shared NVMe) Closed-Loop Study (`src/closed_loop_2tier_crn.cpp`)**:
   - Event-accurate HBM/Tier-2 residency (lookups at service start, commits at completion, Tier-2 reads gated by async write completion `ready_t <= t_start`), exact in-window ($t_{\mathrm{done}} \le 120\text{ s}$) completed throughput, explicit post-horizon censoring (`censored_pct`), and paired serial overlap ablation (`ContigSplit-Serial` vs `ContigSplit-LRU`).
   - `ContigSplit-LRU` drops burst SLA exceedance (`P99 >= 5s`) to **`0/20`** at `Homog 0.6/s` and `Hetero 1.2/s` (vs. `19/20` and `18/20` for `Blind-PC+PC`, and `13/20` and `16/20` for `ContigSplit-Serial`), raising in-window completed throughput by **`+48.0%`** at `Homog 0.8/s` (`+54.7%` at `1.0/s`) and **`+43.1%`** at `Hetero 2.0/s`.

## Quick Reproduction
```bash
make verify      # Exact C++ instance & boundary checker (Theorems 1-5)
make milp        # Exact HiGHS 2-tier additive-cost MILP
make closedloop  # 1,400-run event-accurate True-CRN study (incl. ContigSplit-Serial ablation)
make mooncake    # Mooncake-Conv & Tool 2-tier + 3-tier + Pareto sweep
make roofline    # H100/B200 analytical roofline projections
make figures     # Regenerate all 5 vector PDF figures
make paper       # Compile paper/main.pdf AND double-blind paper/main_anonymous.pdf via tectonic
make audit       # Automated quantitative boundary, consistency, and anonymity audit
```
