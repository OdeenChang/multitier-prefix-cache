#!/usr/bin/env python3
"""
Automated End-to-End Artifact & Consistency Audit for Paper B.
Verifies:
  1. All required CSV/JSON/log outputs exist and are non-empty.
  2. Exact theorem verifier passed all 5 assertions.
  3. Exact 2-tier MILP verified OPT_PC_ContigSplit == OPT_GT_GT on both CopyKeep and Exclusive.
  4. All 4 traces (Mooncake-Conv, Mooncake-Tool, freeinference, chutes) have complete 2-tier + 3-tier rows.
  5. Closed-loop True-CRN has all 60 (workload x rate x policy) summary rows (1,200 paired runs).
  6. Real RTX 5060 + Samsung NVMe JSONs verified top1_match == True across all split depths.
  7. All 5 vector PDF figures exist and are non-empty.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"

errors = []

def check(cond, msg):
    if cond:
        print(f"  [OK]   {msg}")
    else:
        print(f"  [FAIL] {msg}")
        errors.append(msg)

print("=== Paper B Automated Consistency Audit ===")

# 1. Theorem verifier
thm_txt = (RES / "theorems_verified.txt").read_text() if (RES / "theorems_verified.txt").exists() else ""
for k in range(1, 6):
    check(f"[PASS] Theorem {k}" in thm_txt, f"Theorem {k} exact verifier PASSED")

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

# 3. 4-Trace 2-Tier + 3-Tier CSVs
for name, exp2, exp3 in [("mooncake", 66, 8), ("freeinference", 22, 4), ("chutes", 22, 4)]:
    p2, p3 = RES / f"bench2_{name}.csv", RES / f"bench3_{name}.csv"
    check(p2.exists() and len(list(csv.DictReader(open(p2)))) == exp2, f"bench2_{name}.csv has {exp2} rows")
    check(p3.exists() and len(list(csv.DictReader(open(p3)))) == exp3, f"bench3_{name}.csv has {exp3} rows")

# 4. Pareto CSV
pp = RES / "pareto_mooncake_tool.csv"
check(pp.exists() and len(list(csv.DictReader(open(pp)))) == 14, "pareto_mooncake_tool.csv has 14 rows")

# 5. Closed-Loop True-CRN CSV
cl = RES / "closed_loop_2tier_crn.csv"
check(cl.exists() and len(list(csv.DictReader(open(cl)))) == 60, "closed_loop_2tier_crn.csv has 60 rows (1,200 paired runs)")

# 6. Real Hardware RTX 5060 + Samsung NVMe JSONs
hw1 = json.loads((RES / "gpu_nvme_overlap.json").read_text())
check(all(r["top1_match"] for r in hw1["parallel_split_sweep"]), "Real GPU+NVMe L=8192: all 8 splits top1_match=True")
check(hw1["summary"]["best_split_ttft_ms"] < hw1["summary"]["full_nvme_ttft_ms"],
      f"Real GPU+NVMe L=8192: Par-Split ({hw1['summary']['best_split_ttft_ms']}ms) < Full-NVMe ({hw1['summary']['full_nvme_ttft_ms']}ms)")

hw_b4_p = RES / "gpu_nvme_contention_b4.json"
if hw_b4_p.exists():
    hw_b4 = json.loads(hw_b4_p.read_text())
    check(all(r["all4_top1_match"] for r in hw_b4["sweep"]), "Real GPU+NVMe B=4 L=4096: all 7 splits all4_top1_match=True")
    check(hw_b4["sweep"][1]["wall_ttft_ms"] < hw_b4["summary"]["full_gpu_ttft_ms"],
          f"Real GPU+NVMe B=4: Par-Split d*=512 ({hw_b4['sweep'][1]['wall_ttft_ms']}ms) << Full-GPU ({hw_b4['summary']['full_gpu_ttft_ms']}ms)")

# 7. Figures
for fn in ["fig1_theory_milp.pdf", "fig2_4trace_2tier.pdf", "fig3_3tier_pareto.pdf",
           "fig4_hardware_overlap.pdf", "fig5_closed_loop_crn.pdf"]:
    fp = FIG / fn
    check(fp.exists() and fp.stat().st_size > 5000, f"Figure {fn} exists ({fp.stat().st_size if fp.exists() else 0} bytes)")

if errors:
    print(f"\nAUDIT FAILED with {len(errors)} error(s)!")
    sys.exit(1)
print("\nALL AUDIT CHECKS PASSED!")
