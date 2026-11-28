"""Inspect the 19 residual failures of v2_ep3_smart_verify_retrieve on VALIDATION only.
Strictly never reads test split or test references.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ABL = ROOT / "outputs" / "ablations"
PKG_DATA = ROOT / "official" / "MP3_SQL_student_package" / "mp3_sql" / "data"

sc = json.loads((ABL / "v2_ep3_smart_verify_retrieve_validation_score.json").read_text(encoding="utf-8"))
pr = json.loads((ABL / "v2_ep3_smart_verify_retrieve_validation.json").read_text(encoding="utf-8"))
llm_rows = [
    json.loads(l)
    for l in (ABL / "v2_ep3_smart_verify_retrieve_validation_llm.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
val_rows = {
    json.loads(l)["id"]: json.loads(l)
    for l in (PKG_DATA / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
}

pm = {p["id"]: p for p in pr["predictions"]}
llm_by_tid = {}
for r in llm_rows:
    llm_by_tid.setdefault(r["task_id"], []).append(r)

fails = [x for x in sc["per_question"] if not x["passed"]]
print(f"Total validation fails: {len(fails)} / {sc['n']} (acc={sc['accuracy']:.2f}%)")

cats = Counter()
for x in fails:
    tid = x["id"]
    pred = pm[tid]
    row = val_rows[tid]
    checks = [e for e in pred["trace"] if e.get("tool") == "check"]
    passed = [e for e in checks if e["observation"].get("matches_example")]
    lcalls = llm_by_tid.get(tid, [])
    has_schema = any(e.get("tool") == "schema" for e in pred["trace"])
    has_ret = any(e.get("tool") == "retrieve" for e in pred["trace"])
    has_probe = any(e.get("tool") == "execute" for e in pred["trace"])
    exp_rc = row["example"].get("row_count", -1)
    if not passed:
        cat = "NO_PUB_PASS"
    elif exp_rc == 0:
        cat = "EMPTY_FALSE_PASS"
    else:
        cat = "NONEMPTY_FALSE_PASS"
    cats[cat] += 1
    inst_str = "".join("1" if c["passed"] else "0" for c in x["cases"])
    print(f"\n[{cat}] {tid} (db={row['db_id']}, inst={inst_str}, calls={pred['tool_calls']}/8, llm={len(lcalls)}, sch={has_schema}, ret={has_ret}, prb={has_probe}, exp_rc={exp_rc}, ord={row['ordered']})")
    print(f"  Q  : {row['question']}")
    print(f"  SUB: {pred['sql'].replace(chr(10), ' ')}")
    if lcalls:
        for lc in lcalls:
            g = lc["generated_text"].replace("\n", " ")[:180]
            print(f"  LLM[{lc['call_idx']},{lc['mode']},t={lc['temperature']}]: {g}")
    # Show last check feedback if no pub pass
    if not passed and checks:
        fb = checks[-1]["observation"]
        print(f"  LAST_FB: ok={fb['ok']} rc={fb['row_count']} cols={len(fb['columns'])} err={fb['error']}")

print("\n=== FAILURE CATEGORY SUMMARY ===")
print(dict(cats))
