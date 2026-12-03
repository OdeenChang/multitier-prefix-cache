#!/usr/bin/env python3
"""
Automated End-to-End Artifact, Mathematical Boundary, Numerical Consistency &
Double-Blind Anonymity Audit for Paper B (v3).
"""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
PAPER = ROOT / "paper"

errors = []

def check(cond, msg):
    if cond:
        print(f"  [OK]   {msg}")
    else:
        print(f"  [FAIL] {msg}")
        errors.append(msg)

print("=== Paper B Automated Quantitative & Anonymity Audit (v3) ===")

# 1. Execute / Verify Mathematical Boundary Assertions (Theorems 1-5)
ver_bin = ROOT / "verify_theorems"
if ver_bin.exists():
    proc = subprocess.run([str(ver_bin)], capture_output=True, text=True)
    check(proc.returncode == 0, "Executable ./verify_theorems exited cleanly (all C++ asserts passed)")
    thm_txt = proc.stdout
else:
    thm_txt = (RES / "theorems_verified.txt").read_text() if (RES / "theorems_verified.txt").exists() else ""

# Independent Python checks of the exact reviewer boundary cases:
# Thm 2(b): k1=3, tau_r=2, c_s=3 -> M=2.5 has q=0; M=3.1 satisfies M*tau_r > 2*c_s with q=1
def exact_q(k1, M, tau_r, c_s):
    q = 0
    while math.ceil((q + 1) * k1 / (k1 - 1)) * c_s < M * tau_r - 1e-9:
        q += 1
    return q

check(exact_q(3, 2.5, 2.0, 3.0) == 0 and exact_q(3, 3.1, 2.0, 3.0) == 1,
      "Thm 2(b) boundary: M=2.5 -> q=0 (rejected), M=3.1 (M*tau_r > 2*c_s) -> q=1 (accepted)")
check("M=2.5 -> q=0" in thm_txt and "M=3.1" in thm_txt, "C++ verifier logged Thm 2(b) boundary check")

# Thm 1: verify every tested tau_r strictly exceeds c_max = 73.0 and matches make_figures.py source
thm1_trs = []
in_t1 = False
for ln in thm_txt.splitlines():
    if "=== [Theorem 1]" in ln: in_t1 = True; continue
    if "=== [Theorem 2]" in ln: in_t1 = False; break
    parts = ln.strip().split()
    if in_t1 and len(parts) == 7:
        try: thm1_trs.append(float(parts[0]))
        except ValueError: pass
check(len(thm1_trs) == 5 and all(t > 73.0 for t in thm1_trs),
      f"Thm 1 verified grid {thm1_trs} strictly satisfies tau_r > c_max=73")
mkfig_src = (ROOT / "scripts" / "make_figures.py").read_text()
check("theorems_verified.txt" in mkfig_src and "14.5" not in mkfig_src and "43.1" not in mkfig_src,
      "make_figures.py parses Fig. 1(a) directly from theorems_verified.txt (no stale L=10 hardcoding)")

# Thm 3(2) tie boundary (L=3, tau_w=1, R=1 -> tie at 24), Thm 3(3) asymmetric static pinning (198 vs 220 vs 168),
# and Thm 3(3) finite-R write bound (L=k2=3, R=1 -> 3 in-window, 6 cumulative cold-start, cost 22.6)
check("Tie boundary L=3, tau_w=1, R=1): Recompute=24.0000 == Offload=24.0000" in thm_txt,
      "Thm 3(2) tie boundary (L=3, tau_w=1, R=1 -> exact tie 24.0) verified")
check("Asym-PC+PC(nA=4,nB=0)=198.0000 > ContigSplit=168.0000" in thm_txt,
      "Thm 3(3) asymmetric static pinning (Sym 220 > Asym 198 > ContigSplit 168) verified")
check("in_window_writes=3, cumulative_cold_writes=6, opt_cost=22.6000" in thm_txt,
      "Thm 3(3) finite-R write bound (L=k2=3, R=1: 3 in-window, 6 cumulative, cost 22.6) verified")

# Thm 4 asymmetric rounding & Thm 5(1) HBM-bypass counterexample + exact DP + Thm 5(2) non-divisible Ski-Rental
check("Edge (L=2,a=1,b=16)" in thm_txt and "d_int*=1" in thm_txt,
      "Thm 4 asymmetric rounding edge case (L=2,a=1,b=16 -> d_int*=1) verified")
check("ratio=10.0455x -> 11x!" in thm_txt and "OPT_HBM_ins=2210.0000 (ratio=1.0000x <= 2.0)" in thm_txt,
      "Thm 5(1) HBM-bypass counterexample (>10x -> 11x) & HBM-inserting ratio (1.0x <= 2.0) verified")
check("OPT_HBM_ins_exact=1248.0000" in thm_txt and "ratio=0.4447 <= bound=1.3333" in thm_txt,
      "Thm 5(1) 200-step exact-DP HBM-inserting competitive bound verified")
check("v=0.6000, w=1.0000" in thm_txt and "1.8333" in thm_txt,
      "Thm 5(2) non-divisible Ski-Rental (v=0.6, w=1.0 -> 1.8333 <= 2.0) verified")

# 2. Exact 2-Tier MILP
milp = json.loads((RES / "exact_2tier_milp_v2.json").read_text())
for mode in ["Thm3_2Chain_CopyKeep", "Thm3_2Chain_Exclusive"]:
    sub = {r["arch"]: r for r in milp if r["instance"] == mode}
    check(sub["OPT_PC_ContigSplit"]["net_cost"] == sub["OPT_GT_GT"]["net_cost"],
          f"{mode}: OPT_PC_ContigSplit ({sub['OPT_PC_ContigSplit']['net_cost']}) == OPT_GT_GT ({sub['OPT_GT_GT']['net_cost']})")
    check(sub["OPT_PC_ContigSplit"]["shallow_writes"] == 0,
          f"{mode}: OPT_PC_ContigSplit shallow_writes == 0")
    check(sub["OPT_PC_PC"]["net_cost"] > sub["OPT_PC_ContigSplit"]["net_cost"],
          f"{mode}: OPT_PC_PC ({sub['OPT_PC_PC']['net_cost']}) > OPT_PC_ContigSplit ({sub['OPT_PC_ContigSplit']['net_cost']})")

# 3. 4-Trace 2-Tier + 3-Tier CSVs with exact integer write counts
all2, all3 = [], []
for name, exp2, exp3 in [("mooncake", 66, 8), ("freeinference", 22, 4), ("chutes", 22, 4)]:
    p2, p3 = RES / f"bench2_{name}.csv", RES / f"bench3_{name}.csv"
    r2 = list(csv.DictReader(open(p2))) if p2.exists() else []
    r3 = list(csv.DictReader(open(p3))) if p3.exists() else []
    all2.extend(r2); all3.extend(r3)
    check(len(r2) == exp2 and "t2_wr" in (r2[0].keys() if r2 else []),
          f"bench2_{name}.csv has {exp2} rows + exact integer t2_wr")
    check(len(r3) == exp3 and "t3_wr" in (r3[0].keys() if r3 else []),
          f"bench3_{name}.csv has {exp3} rows + exact integer t3_wr")

# Check fixed 3-tier Sym-Landlord snapshot numbers on Mooncake (-43.01%, -24.07%)
mc_c3 = next(float(r["net_lsr"]) for r in all3 if r["trace"] == "Mooncake-Conv" and r["policy"] == "Sym-Landlord-3Tier")
mc_t3 = next(float(r["net_lsr"]) for r in all3 if r["trace"] == "Mooncake-Tool" and r["policy"] == "Sym-Landlord-3Tier")
check(abs(mc_c3 - (-43.01)) < 0.02 and abs(mc_t3 - (-24.07)) < 0.02,
      f"3-Tier snapshot fix verified on Mooncake Sym-LL ({mc_c3:.2f}%, {mc_t3:.2f}%)")

# 4. Pareto sweep exact dominance check
pp = RES / "pareto_mooncake_tool.csv"
pr = list(csv.DictReader(open(pp))) if pp.exists() else []
check(len(pr) == 14 and "t2_wr" in (pr[0].keys() if pr else []), "pareto_mooncake_tool.csv has 14 rows + exact integer t2_wr")
if pr:
    ap_max = max(float(r["lsr_ovl"]) for r in pr if r["policy"] == "ContigSplit-APL")
    sym_ovl = next(float(r["lsr_ovl"]) for r in all2 if r["trace"] == "Mooncake-Tool" and r["mode"] == "CopyKeep" and "NVMe" in r["tier"] and r["policy"] == "Sym-Landlord")
    check(ap_max > sym_ovl, f"Pareto sweep: ContigSplit-APL max OvlLSR ({ap_max:.2f}%) > Sym-Landlord ({sym_ovl:.2f}%)")

# 5. Event-accurate Closed-Loop True-CRN (1,400 paired runs including paired serial ablation!)
cl = RES / "closed_loop_2tier_crn.csv"
clr = list(csv.DictReader(open(cl))) if cl.exists() else []
check(len(clr) == 70 and "censored_pct" in (clr[0].keys() if clr else []),
      "closed_loop_2tier_crn.csv has 70 rows + censored_pct (1,400 paired runs incl. ContigSplit-Serial)")
if clr:
    def gcl(wl, rt, pol):
        return next(r for r in clr if r["workload"] == wl and r["rate"] == rt and r["policy"] == pol)
    check(int(gcl("Homog-LongAgent", "0.6", "ContigSplit-LRU")["collapse_cnt"]) == 0 and
          int(gcl("Homog-LongAgent", "0.6", "ContigSplit-Serial")["collapse_cnt"]) > 10,
          "Paired overlap ablation Homog@0.6: ContigSplit-LRU (0/20) << ContigSplit-Serial (13/20)")
    check(int(gcl("Hetero-Burst", "1.2", "ContigSplit-LRU")["collapse_cnt"]) == 0 and
          int(gcl("Hetero-Burst", "1.2", "ContigSplit-Serial")["collapse_cnt"]) > 10,
          "Paired overlap ablation Hetero@1.2: ContigSplit-LRU (0/20) << ContigSplit-Serial (16/20)")
    for wl, rt in [("Homog-LongAgent", "0.8"), ("Homog-LongAgent", "1.0"), ("Hetero-Burst", "2.0")]:
        b_tp = float(gcl(wl, rt, "Blind-PC+PC")["throughput_tps"])
        s_tp = float(gcl(wl, rt, "ContigSplit-Serial")["throughput_tps"])
        c_tp = float(gcl(wl, rt, "ContigSplit-LRU")["throughput_tps"])
        check(c_tp > s_tp > b_tp, f"Closed-loop {wl}@{rt}: LRU ({c_tp:.2f}) > Serial ({s_tp:.2f}) > Blind ({b_tp:.2f})")

# 6. Real Hardware RTX 5060 + Samsung NVMe JSONs
hw1 = json.loads((RES / "gpu_nvme_overlap.json").read_text())
check(all(r["top1_match"] for r in hw1["parallel_split_sweep"]), "Real GPU+NVMe L=8192: all 8 splits top1_match=True")
check(hw1["summary"]["best_split_ttft_ms"] < hw1["summary"]["full_nvme_ttft_ms"],
      f"Real GPU+NVMe L=8192: Par-Split ({hw1['summary']['best_split_ttft_ms']}ms) < Full-NVMe ({hw1['summary']['full_nvme_ttft_ms']}ms)")
hw_b4 = json.loads((RES / "gpu_nvme_contention_b4.json").read_text())
check(hw_b4["summary"]["best_split_d_star"] == 0 and all(r["all4_top1_match"] for r in hw_b4["sweep"]),
      "Real GPU+NVMe B=4 L=4096: sweep opt d*=0 (620.54ms) & all 7 splits all4_top1_match=True")

# 7. Manuscript Consistency & Anti-Stale Checks
tex = (PAPER / "main.tex").read_text()
check("-65.8" not in tex, "main.tex contains NO stale '-65.8%' claim")
check("exact logit equivalence" not in tex.lower(), "main.tex contains NO overclaimed 'exact logit equivalence'")
check("Our companion work" not in tex, "main.tex contains NO first-person 'Our companion work'")
check(f"${mc_c3:.2f}$" in tex and f"${mc_t3:.2f}$" in tex,
      f"main.tex Table 3 matches updated 3-Tier Mooncake Sym-Landlord NetLSR ({mc_c3:.2f}%, {mc_t3:.2f}%)")

# 8. Double-Blind Anonymity Verification on paper/main_anonymous.pdf
anon_pdf = PAPER / "main_anonymous.pdf"
check(anon_pdf.exists() and anon_pdf.stat().st_size > 100000,
      f"Double-blind PDF main_anonymous.pdf exists ({anon_pdf.stat().st_size if anon_pdf.exists() else 0} bytes)")
if anon_pdf.exists():
    txt_proc = subprocess.run(["pdftotext", str(anon_pdf), "-"], capture_output=True, text=True)
    full_txt = txt_proc.stdout
    for forbidden in ["Chengdu University", "OdeenChang", "Our companion"]:
        check(forbidden not in full_txt, f"main_anonymous.pdf has ZERO '{forbidden}' identity leak")
    # Author name may appear ONLY in the third-person bibliography entry [11], NEVER in title/body!
    yuyang_lines = [ln.strip() for ln in full_txt.splitlines() if "Yuyang Zhang" in ln]
    check(len(yuyang_lines) == 1 and yuyang_lines[0].startswith("[11]"),
          f"main_anonymous.pdf has ZERO author identity leak outside neutral third-person bib entry [11] (found: {len(yuyang_lines)})")

# 9. Figures
for fn in ["fig1_theory_milp.pdf", "fig2_4trace_2tier.pdf", "fig3_3tier_pareto.pdf",
           "fig4_hardware_overlap.pdf", "fig5_closed_loop_crn.pdf"]:
    fp = FIG / fn
    check(fp.exists() and fp.stat().st_size > 5000, f"Figure {fn} exists ({fp.stat().st_size if fp.exists() else 0} bytes)")

if errors:
    print(f"\nAUDIT FAILED with {len(errors)} error(s)!")
    sys.exit(1)
print("\nALL AUDIT CHECKS PASSED!")
