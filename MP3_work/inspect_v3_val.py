"""Analyze the 19 residual failures of v3r32_ep2_lp_empty_w6 on VALIDATION (budget & error categories)."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ABL = ROOT / "outputs" / "ablations"
PKG_DATA = ROOT / "official" / "MP3_SQL_student_package" / "mp3_sql" / "data"

sc = json.loads((ABL / "v3r32_ep2_lp_empty_w6_validation_score.json").read_text(encoding="utf-8"))
pr = json.loads((ABL / "v3r32_ep2_lp_empty_w6_validation.json").read_text(encoding="utf-8"))
val_rows = {json.loads(l)["id"]: json.loads(l) for l in (PKG_DATA / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
pm = {p["id"]: p for p in pr["predictions"]}

fails = [x for x in sc["per_question"] if not x["passed"]]
cats = Counter()
for x in fails:
    tid = x["id"]
    pred = pm[tid]
    row = val_rows[tid]
    checks = [e for e in pred["trace"] if e.get("tool") == "check"]
    passed = [e for e in checks if e["observation"].get("matches_example")]
    cat = "NO_PUB" if not passed else ("EMPTY_FP" if row["example"].get("row_count") == 0 else "NONEMPTY_FP")
    cats[cat] += 1
    tools = [e["tool"] for e in pred["trace"]]
    print(f"[{cat:11s}] {tid} calls={pred['tool_calls']}/8 tools={tools}")
    print(f"  Q  : {row['question']}")
    print(f"  SUB: {pred['sql'].replace(chr(10), ' ')}")
print("\nSummary:", len(fails), dict(cats))
