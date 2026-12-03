#!/usr/bin/env python3
"""
Exact Two-Tier Offline MILP Solver (HiGHS) for Paper B:
Supports BOTH:
  - Copy-Keep (Write-Once / Inclusive-Retention) Tier-2 (real immutable KV SSD semantics:
    reading from Tier-2 into HBM does NOT delete the copy on Tier-2!)
  - Exclusive Tier-2 (classical exclusive two-tier paging)

Compares 4 exact architectures on IDENTICAL traces & Theorem 3 instances:
  1) OPT_NoT2          : Prefix-Closed HBM only (k2 = 0)
  2) OPT_PC_PC         : Prefix-Closed HBM + Prefix-Closed Tier-2 (full prefix offload)
  3) OPT_PC_ContigSplit: Stock Prefix-Closed HBM + Contiguous Deep-Suffix Tier-2
                         (ZERO non-contiguous MSA kernels! Enforces h2[t, parent] <= h2[t, child]
                          on served Tier-2 suffix blocks, with optional trailing new tokens!)
  4) OPT_GT_GT         : Unrestricted Gap-Tolerant HBM + Gap-Tolerant Tier-2 (theoretical ceiling)

All solutions solved to 0.0% MIP gap via HiGHS.
"""

import json
import sys
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix


def solve_2tier_milp(
    reqs, parents, depths, k1, k2, alpha, beta, tau_r, tau_w,
    pc_hbm=False, pc_t2=False, contig_suffix_t2=False, copy_keep=True
):
    """
    Exact 2-tier offline caching MILP.
      - pc_hbm: HBM state S1_t must be prefix-closed.
      - pc_t2 : Tier-2 state S2_t must be prefix-closed.
      - contig_suffix_t2: On every request r_t = (b_0,...,b_{L-1}), Tier-2 read hits form
            a single contiguous block range [s, e) with NO interior recompute holes
            (specifically: if b_i is a T2 hit and b_j is a T2 hit with i < m < j, then
             b_m must be an HBM or T2 hit — and combined with prefix-closed HBM [0, h),
             b_m must be a T2 hit! So h2[t, b_i] + h2[t, b_j] - h2[t, b_m] <= 1, and
             even stronger: suffix-closed up to the deepest T2 hit!).
            Here we enforce the STRICT contiguous-segment invariant:
            HBM serves [0, h), GPU recomputes [h, s), Tier-2 reads [s, e), GPU computes [e, L).
            This is 100% stock-FlashAttention / vLLM compatible with ZERO MSA kernels!
      - copy_keep:
            True  -> Reading b from Tier-2 into HBM keeps the copy in Tier-2 (write-once SSD).
                     In this mode x[t,u] and y[t,u] can BOTH be 1 simultaneously (subject to
                     |S1| <= k1 and |S2| <= k2); writing into T2 pays tau_w only when y transitions 0 -> 1.
            False -> Exclusive: x[t,u] + y[t,u] <= 1; reading from T2 removes from T2.
    """
    N = len(reqs)
    first_seen, last_seen = {}, {}
    for t, r in enumerate(reqs):
        for u in r:
            if u not in first_seen:
                first_seen[u] = t
            last_seen[u] = t

    total_full_comp = sum(alpha + beta * depths[u] for r in reqs for u in r)
    req_sets = [set(r) for r in reqs]

    x_idx, y_idx, w_idx, h1_idx, h2_idx = {}, {}, {}, {}, {}
    # For strict contiguous T2 segment [s, e): auxiliary indicator z_start[t, i] = max(0, h2[t,i] - h2[t,i-1])
    # A binary vector h2[0..L-1] is a single contiguous segment iff sum_i z_start[t,i] <= 1!
    zs_idx = {}
    n_vars = 0

    for t in range(N - 1):
        for u, fs in first_seen.items():
            if fs <= t < last_seen[u]:
                x_idx[(t, u)] = n_vars; n_vars += 1
                if k2 > 0:
                    y_idx[(t, u)] = n_vars; n_vars += 1
                    w_idx[(t, u)] = n_vars; n_vars += 1

    for t in range(1, N):
        for i, u in enumerate(reqs[t]):
            if (t - 1, u) in x_idx:
                h1_idx[(t, u)] = n_vars; n_vars += 1
                if k2 > 0:
                    h2_idx[(t, u)] = n_vars; n_vars += 1
                    if contig_suffix_t2:
                        zs_idx[(t, i)] = n_vars; n_vars += 1

    # Objective: minimize sum(-c(u)*h1 + (tau_r - c(u))*h2) + sum(tau_w * w)
    c = np.zeros(n_vars, dtype=np.float64)
    for (t, u), idx in h1_idx.items():
        c[idx] = -(alpha + beta * depths[u])
    for (t, u), idx in h2_idx.items():
        c[idx] = tau_r - (alpha + beta * depths[u])
    for (t, u), idx in w_idx.items():
        c[idx] = tau_w

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)

    # Serving-pin constraint: u in reqs[t] => x[t, u] = 1
    for (t, u), idx in x_idx.items():
        if u in req_sets[t]:
            lb[idx] = 1.0
            ub[idx] = 1.0
            if not copy_keep and k2 > 0:
                ub[y_idx[(t, u)]] = 0.0
                ub[w_idx[(t, u)]] = 0.0

    # At t = 0: can write reqs[0] to T2 in copy_keep (after computing it in HBM), or wait until eviction.
    # Under exclusive mode, at t=0 reqs[0] is pinned in HBM so y[0,u]=0.
    # Under copy_keep mode, a block computed at t=0 can be offloaded to T2 at t=0 (paying tau_w) if desired!
    # Wait: to be 100% apples-to-apples with eviction-time offloading (write only when evicted OR on compute),
    # in copy_keep writing at t=0 vs t=1 has the exact same write cost tau_w, so allowing w[t,u] whenever
    # u is in HBM (x[t,u]=1 or x[t-1,u]=1) models real async write-on-compute/evict cleanly!

    rows, cols, vals, rhs_ub = [], [], [], []
    rid = 0

    def add_le(terms, rhs):
        nonlocal rid
        for col, val in terms:
            rows.append(rid); cols.append(col); vals.append(val)
        rhs_ub.append(float(rhs))
        rid += 1

    # 1. Capacity constraints
    for t in range(N - 1):
        forced_dead = sum(1 for u in reqs[t] if last_seen[u] == t)
        t_x = [(x_idx[(t, u)], 1.0) for u in first_seen if (t, u) in x_idx]
        if t_x:
            add_le(t_x, k1 - forced_dead)
        if k2 > 0:
            t_y = [(y_idx[(t, u)], 1.0) for u in first_seen if (t, u) in y_idx]
            if t_y:
                add_le(t_y, k2)

    # 2. Exclusive constraint (only if copy_keep=False)
    if k2 > 0 and not copy_keep:
        for (t, u), xi in x_idx.items():
            add_le([(xi, 1.0), (y_idx[(t, u)], 1.0)], 1.0)

    # 3. Persistence & write transitions
    for (t, u), xi in x_idx.items():
        if t >= 1 and u not in req_sets[t]:
            # Cannot enter HBM unless requested at t
            add_le([(xi, 1.0), (x_idx[(t - 1, u)], -1.0)], 0.0)
        if k2 > 0:
            yi = y_idx[(t, u)]
            wi = w_idx[(t, u)]
            if t == 0:
                # At t=0, y[0,u] <= w[0,u], and can only write if u was computed (u in reqs[0], always true since fs==0)
                add_le([(yi, 1.0), (wi, -1.0)], 0.0)
            else:
                if (t - 1, u) in y_idx:
                    # Stayed in T2 or written at step t
                    add_le([(yi, 1.0), (y_idx[(t - 1, u)], -1.0), (wi, -1.0)], 0.0)
                    # Can only write at step t if u was in HBM at t-1 OR requested at t
                    if u not in req_sets[t]:
                        add_le([(wi, 1.0), (x_idx[(t - 1, u)], -1.0)], 0.0)
                else:
                    # First seen at step t -> must write to be in T2
                    add_le([(yi, 1.0), (wi, -1.0)], 0.0)

    # 4. Hit constraints at step t >= 1
    for (t, u), h1i in h1_idx.items():
        add_le([(h1i, 1.0), (x_idx[(t - 1, u)], -1.0)], 0.0)
        if k2 > 0:
            h2i = h2_idx[(t, u)]
            add_le([(h2i, 1.0), (y_idx[(t - 1, u)], -1.0)], 0.0)
            add_le([(h1i, 1.0), (h2i, 1.0)], 1.0)

    # 5. Prefix-closure constraints
    if pc_hbm:
        for (t, u), xi in x_idx.items():
            p = parents[u]
            if p != -1:
                add_le([(xi, 1.0), (x_idx[(t, p)], -1.0)], 0.0)
    if pc_t2 and k2 > 0:
        for (t, u), yi in y_idx.items():
            p = parents[u]
            if p != -1:
                add_le([(yi, 1.0), (y_idx[(t, p)], -1.0)], 0.0)

    # 6. Stock-Engine Contiguous Segment constraint for Tier-2 read hits (ZERO MSA kernels!)
    #    For every request r_t = (b_0,...,b_{L-1}), the binary vector h2[t, b_i] has AT MOST ONE
    #    0->1 transition (i.e., at most one contiguous segment [s, e) of T2 hits!).
    #    Combined with prefix-closed HBM [0, h), every request executes:
    #      [0, h) HBM hit  ||  [h, s) GPU shallow recompute || [s, e) T2 contiguous read  -> [e, L) GPU tail
    #    ZERO non-contiguous attention masks!
    if contig_suffix_t2 and k2 > 0:
        for t in range(1, N):
            r = reqs[t]
            z_terms = []
            for i, u in enumerate(r):
                if (t, i) not in zs_idx:
                    continue
                zi = zs_idx[(t, i)]
                h2_cur = h2_idx[(t, u)]
                z_terms.append((zi, 1.0))
                if i == 0 or (t, r[i - 1]) not in h2_idx:
                    # z[t,i] >= h2[t, b_i]
                    add_le([(h2_cur, 1.0), (zi, -1.0)], 0.0)
                else:
                    h2_prev = h2_idx[(t, r[i - 1])]
                    # z[t,i] >= h2[t, b_i] - h2[t, b_{i-1}]
                    add_le([(h2_cur, 1.0), (h2_prev, -1.0), (zi, -1.0)], 0.0)
            if z_terms:
                add_le(z_terms, 1.0)

    A_mat = csc_matrix((vals, (rows, cols)), shape=(rid, n_vars))
    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A_mat, -np.inf, np.array(rhs_ub)),
        options={"disp": False, "mip_rel_gap": 0.0},
    )
    if res.status != 0:
        raise RuntimeError(f"2-Tier MILP failed: {res.status} {res.message}")

    sol = res.x
    net_cost = total_full_comp + float(res.fun)
    net_lsr = (1.0 - net_cost / total_full_comp) * 100.0
    n_writes = sum(sol[idx] for idx in w_idx.values()) if k2 > 0 else 0.0
    n_h1 = sum(sol[idx] for idx in h1_idx.values())
    n_h2 = sum(sol[idx] for idx in h2_idx.values()) if k2 > 0 else 0.0
    shallow_writes = (
        sum(sol[idx] for (t, u), idx in w_idx.items() if alpha + beta * depths[u] <= tau_r + 1e-9)
        if k2 > 0
        else 0.0
    )
    return {
        "net_cost": round(net_cost, 3),
        "full_comp": round(total_full_comp, 3),
        "net_lsr": round(net_lsr, 3),
        "t2_writes": int(round(n_writes)),
        "shallow_writes": int(round(shallow_writes)),
        "h1_hits": int(round(n_h1)),
        "h2_hits": int(round(n_h2)),
    }


def build_two_chain_instance(L=16, rounds=5):
    """
    Theorem 3 exact two-chain alternating instance:
      Chain A: blocks 0..L-1 (depths 0..L-1)
      Chain B: blocks L..2L-1 (depths 0..L-1)
      Requests: A, B, A, B, ... (2*rounds total)
    """
    parents = {}
    depths = {}
    chain_a = list(range(L))
    chain_b = list(range(L, 2 * L))
    for i, u in enumerate(chain_a):
        parents[u] = -1 if i == 0 else chain_a[i - 1]
        depths[u] = i
    for i, u in enumerate(chain_b):
        parents[u] = -1 if i == 0 else chain_b[i - 1]
        depths[u] = i
    reqs = []
    for _ in range(rounds):
        reqs.append(chain_a)
        reqs.append(chain_b)
    return reqs, parents, depths


def extract_long_mooncake_slice(path, min_len=12, max_len=24, target_reqs=40):
    """Extract a dense real slice with long chains (L up to 24) so deep blocks exceed d*."""
    from collections import Counter
    raw = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            h = obj.get("hash_ids", [])
            if len(h) >= 4:
                raw.append(h[:max_len])
    # Pick top roots that have repeated long requests
    root_long = Counter(r[0] for r in raw if len(r) >= min_len)
    top_roots = {k for k, _ in root_long.most_common(6)}
    picked = [r for r in raw if r[0] in top_roots][:target_reqs]
    # Re-index into a strict prefix tree (unique node ID per path prefix)
    node_map = {}
    parents, depths = {}, {}
    reqs = []
    nxt = 0
    for r in picked:
        cur_p = -1
        path_ids = []
        for d, blk in enumerate(r):
            key = (cur_p, blk)
            if key not in node_map:
                node_map[key] = nxt
                parents[nxt] = cur_p
                depths[nxt] = d
                nxt += 1
            u = node_map[key]
            path_ids.append(u)
            cur_p = u
        reqs.append(path_ids)
    return reqs, parents, depths


def main():
    t0 = time.time()
    all_out = []

    # 1. Theorem 3 Exact Alternating 2-Chain Instance (BOTH Copy-Keep AND Exclusive!)
    L, rounds = 16, 6
    reqs_2c, par_2c, dep_2c = build_two_chain_instance(L=L, rounds=rounds)
    # A=1, B=1, tau_r=6, tau_w=2 -> critical depth d_r*=5 (c(5)=6<=6), deep blocks are d=6..15 (10 blocks/chain)
    # Set k1 = L = 16, k2 = 20 (= 2*10 deep blocks -> fits BOTH deep suffixes, CANNOT fit both full prefixes 2*16=32!)
    for ck in [True, False]:
        mode = "CopyKeep" if ck else "Exclusive"
        k1, k2 = L, 20
        A, B, tr, tw = 1.0, 1.0, 6.0, 2.0
        print(f"\n=== Theorem 3 Exact 2-Chain ({mode}, L={L}, R={rounds}, k1={k1}, k2={k2}, tr={tr}, tw={tw}) ===")
        print(f"{'Architecture':<20} {'NetCost':>9} {'NetLSR%':>8} {'T2Wr':>6} {'ShalWr':>7} {'H1Hit':>6} {'H2Hit':>6}")
        for label, ck2, pc1, pc2, cs2 in [
            ("OPT_NoT2", 0, True, False, False),
            ("OPT_PC_PC", k2, True, True, False),
            ("OPT_PC_ContigSplit", k2, True, False, True),
            ("OPT_GT_GT", k2, False, False, False),
        ]:
            r = solve_2tier_milp(reqs_2c, par_2c, dep_2c, k1, ck2, A, B, tr, tw,
                                 pc_hbm=pc1, pc_t2=pc2, contig_suffix_t2=cs2, copy_keep=ck)
            print(f"{label:<20} {r['net_cost']:9.1f} {r['net_lsr']:8.2f} {r['t2_writes']:6d} {r['shallow_writes']:7d} {r['h1_hits']:6d} {r['h2_hits']:6d}")
            all_out.append({"instance": f"Thm3_2Chain_{mode}", "arch": label, "copy_keep": ck, "k1": k1, "k2": ck2, **r})

    # 2. Real Long-Context Mooncake-Tool & Conv Slices (optional if external trace JSONLs present)
    import os
    from pathlib import Path
    data_dir = Path(os.environ.get("TRACE_DATA_DIR", "/home/odeen/01-projects/prefix-cache-theory/data"))
    tool_p = data_dir / "toolagent_trace.jsonl"
    conv_p = data_dir / "conversation_trace.jsonl"
    if tool_p.exists() and conv_p.exists():
        mt_reqs, mt_p, mt_d = extract_long_mooncake_slice(str(tool_p), min_len=14, max_len=24, target_reqs=45)
        Lmax = max(len(r) for r in mt_reqs)
        k1, k2 = Lmax + 2, Lmax * 2
        A, B, tr, tw = 1.0, 1.0, 8.0, 3.0
        print(f"\n=== Real Mooncake-Tool Long Slice (CopyKeep, N={len(mt_reqs)}, Lmax={Lmax}, k1={k1}, k2={k2}, tr={tr}, tw={tw}) ===")
        print(f"{'Architecture':<20} {'NetCost':>9} {'NetLSR%':>8} {'T2Wr':>6} {'ShalWr':>7} {'H1Hit':>6} {'H2Hit':>6}")
        for label, ck2, pc1, pc2, cs2 in [
            ("OPT_NoT2", 0, True, False, False),
            ("OPT_PC_PC", k2, True, True, False),
            ("OPT_PC_ContigSplit", k2, True, False, True),
            ("OPT_GT_GT", k2, False, False, False),
        ]:
            r = solve_2tier_milp(mt_reqs, mt_p, mt_d, k1, ck2, A, B, tr, tw,
                                 pc_hbm=pc1, pc_t2=pc2, contig_suffix_t2=cs2, copy_keep=True)
            print(f"{label:<20} {r['net_cost']:9.1f} {r['net_lsr']:8.2f} {r['t2_writes']:6d} {r['shallow_writes']:7d} {r['h1_hits']:6d} {r['h2_hits']:6d}")
            all_out.append({"instance": "MooncakeTool_Long_CopyKeep", "arch": label, "copy_keep": True, "k1": k1, "k2": ck2, **r})

        mc_reqs, mc_p, mc_d = extract_long_mooncake_slice(str(conv_p), min_len=14, max_len=24, target_reqs=45)
        Lmax2 = max(len(r) for r in mc_reqs)
        k1, k2 = Lmax2 + 2, Lmax2 * 2
        print(f"\n=== Real Mooncake-Conv Long Slice (CopyKeep, N={len(mc_reqs)}, Lmax={Lmax2}, k1={k1}, k2={k2}, tr={tr}, tw={tw}) ===")
        print(f"{'Architecture':<20} {'NetCost':>9} {'NetLSR%':>8} {'T2Wr':>6} {'ShalWr':>7} {'H1Hit':>6} {'H2Hit':>6}")
        for label, ck2, pc1, pc2, cs2 in [
            ("OPT_NoT2", 0, True, False, False),
            ("OPT_PC_PC", k2, True, True, False),
            ("OPT_PC_ContigSplit", k2, True, False, True),
            ("OPT_GT_GT", k2, False, False, False),
        ]:
            r = solve_2tier_milp(mc_reqs, mc_p, mc_d, k1, ck2, A, B, tr, tw,
                                 pc_hbm=pc1, pc_t2=pc2, contig_suffix_t2=cs2, copy_keep=True)
            print(f"{label:<20} {r['net_cost']:9.1f} {r['net_lsr']:8.2f} {r['t2_writes']:6d} {r['shallow_writes']:7d} {r['h1_hits']:6d} {r['h2_hits']:6d}")
            all_out.append({"instance": "MooncakeConv_Long_CopyKeep", "arch": label, "copy_keep": True, "k1": k1, "k2": ck2, **r})

    out_path = Path(__file__).resolve().parent.parent / "results" / "exact_2tier_milp_v2.json"
    with open(out_path, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved -> {out_path} ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
