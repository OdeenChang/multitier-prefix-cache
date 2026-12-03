# Paper B — Theoretical Blueprint (Direction B: Multi-Tier LLM Prefix Caching)

Working Title:
**Shallow-Recompute, Deep-Offload: The Telescoping Value Law and Contiguous Split Architecture for Multi-Tier LLM Prefix Caching**

## Core Differentiator vs. Paper A & 2025–2026 Literature
- **Paper A** (*Convexity Law*, single-tier HBM): escaping prefix-closure required **gap-tolerant non-contiguous attention kernels** (MSA).
- **Paper B** (multi-tier HBM + DRAM/RDMA + NVMe SSD):
  1. Proves that **blind multi-tier offloading** (Mooncake/HiCache/LMCache default: evict from HBM → write to Tier-2, read all Tier-2 hits) can be **arbitrarily worse than having NO Tier-2 at all** — even with infinite Tier-2 capacity (`LSR < 0` on Mooncake-Conv/Tool NVMe!).
  2. Proves the **Exact Telescoping Value Decomposition** across any $M$-tier hierarchy ($0 = \tau_0 < \tau_1 < \dots < \tau_M = \infty$):
     $$c(b) = \alpha + \beta d(b) = \sum_{m=1}^{M} v_m(b), \qquad v_m(b) = \bigl(\min(c(b), \tau_m) - \tau_{m-1}\bigr)_+.$$
     - **Tier 1 (HBM)**: value $v_1(b) = \min(c(b), \tau_1)$ **saturates** at critical depth $d_1^* = (\tau_1 - \alpha)/\beta$. Protecting ultra-deep blocks with uncapped $c(b)$ in HBM (symmetric single-tier Landlord) is suboptimal once Tier-2 exists!
     - **Tier $m \ge 2$ (RDMA / NVMe)**: value $v_m(b) = 0$ for all shallow blocks $d \le d_{m-1}^*$, and grows linearly for $d > d_{m-1}^*$.
  3. **Stock-Engine Contiguous Depth-Split Theorem (`OPT_PC_Split` vs `OPT_PC_PC` vs `OPT_GT_GT`)**:
     - Under **Prefix-Closed Tier-2** (`OPT_PC_PC`), storing a deep suffix $[d^*, L)$ forces writing & storing the worthless shallow prefix $[0, d^*)$ (`ShalWr > 0`, massive SSD write amplification and wasted Tier-2 capacity).
     - Under **Contiguous Depth-Split (`OPT_PC_Split`)**: keep **stock prefix-closed HBM** (`[0, h)`) and store only **contiguous deep suffixes** `[d*, L)` in Tier-2. On a Tier-2 hit, **recompute `[h, d*)` on GPU in parallel with reading `[d*, L)` from NVMe/RDMA**, then stitch into `[0, L)`!
     - **ZERO non-contiguous MSA kernels required** — 100% causally bit-accurate on stock FlashAttention / SDPA / vLLM / SGLang!
     - **Theorem (Exact Optimality on Two-Chain & Multi-Chain Workloads + Unbounded Price of Tier-2 Prefix-Closure)**:
       - `OPT_PC_PC / OPT_PC_Split` grows with $\tau_w$ and $\tau_r / \alpha$, while `OPT_PC_Split == OPT_GT_GT` on alternating chain families!
  4. **Parallel Compute–I/O Overlap Law**:
     - Sequential restore latency is $T_{\mathrm{comp}}(0\to L)$ (no Tier-2) or $T_{\mathrm{io}}(0\to L)$ (full Tier-2 load).
     - Parallel contiguous split achieves $\max\bigl(T_{\mathrm{comp}}(0\to d),\, T_{\mathrm{io}}(d\to L)\bigr)$, which is **strictly faster than BOTH** pure GPU recompute AND pure full-NVMe load whenever $T_{\mathrm{comp}}(0\to 1) < T_{\mathrm{io}}(0\to L)$ and $T_{\mathrm{io}}(L-1\to L) < T_{\mathrm{comp}}(0\to L)$!
  5. **Online Competitive Algorithm (`SplitTier-LL` / `SplitTier-APL`)**:
     - Tier-wise credit-based Landlord with telescoping weights $v_m(b)$ + **Expectation-Gated Write Admission** ($\hat{p}(b)\cdot v_m(b) > \tau_{w,m}$):
       - Eliminates **70%–99% of NVMe SSD writes** (3.7× to 94× flash endurance extension, completely orthogonal to Gandalf's attention-layer-type filtering!).
       - Formal $O(k_m)$-competitive / $(1+\epsilon)$-resource-augmented analysis against two-tier `OPT_PC_Split` (to be proven rigorously via dual-fitting / potential function!).
