"""Inspect the exact 17 validation failures of our Champion v4_lora_v3_ep2_redflag (103/120 = 85.83%).
Checks whether a 3-instance-correct SQL was ALREADY inside checks (selection gap) vs never generated (generation gap).
Strictly validation only — never touches test!
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "official" / "MP3_SQL_student_package"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT / "submission"))

from mp3_sql.common import load_bank, result_fingerprint
from mp3_sql.score import load_cases
from diagnose_coverage import fast_execute_sql

rows, manifest, folder = load_bank("validation")
cases, case_root = load_cases("validation", folder)
row_map = {r["id"]: r for r in rows}

sc = json.loads((ROOT / "outputs" / "ablations" / "v4_lora_v3_ep2_redflag_validation_score.json").read_text(encoding="utf-8"))
pr = json.loads((ROOT / "outputs" / "ablations" / "v4_lora_v3_ep2_redflag_validation.json").read_text(encoding="utf-8"))
pm = {p["id"]: p for p in pr["predictions"]}

fails = [x["id"] for x in sc["per_question"] if not x["passed"]]
print(f"Champion v4_lora_v3_ep2_redflag val fails: {len(fails)} / 120")

sel_solvable = 0
for tid in fails:
    row = row_map[tid]
    tables = [t["name"] for t in manifest["databases"][row["db_id"]]["schema"]]
    checks = [e for e in pm[tid]["trace"] if e.get("tool") == "check"]
    correct_in_trace = []
    for e in checks:
        sql = e["sql"]
        ok3 = True
        for case in cases["tasks"][tid]:
            res = fast_execute_sql(case_root / case["path"], sql, tables)
            if not (res["ok"] and result_fingerprint(res, row["ordered"]) == case["expected"]):
                ok3 = False
                break
        if ok3:
            correct_in_trace.append(sql)
    if correct_in_trace:
        sel_solvable += 1
    tag = "IN_TRACE_SELECTION_GAP" if correct_in_trace else "NOT_IN_TRACE"
    passed_cnt = sum(1 for e in checks if e["observation"].get("matches_example"))
    print(f"[{tag:22s}] {tid} | checks={len(checks)} pub_pass={passed_cnt} exp_rc={row['example'].get('row_count')} | Q: {row['question'][:80]}")
    print(f"   SUB: {pm[tid]['sql'].replace(chr(10), ' ')[:150]}")
    if correct_in_trace:
        print(f"   WIN: {correct_in_trace[0].replace(chr(10), ' ')[:150]}")

print(f"\nSUMMARY: {sel_solvable}/{len(fails)} failures ALREADY had a 3-instance-correct SQL inside trace!")
