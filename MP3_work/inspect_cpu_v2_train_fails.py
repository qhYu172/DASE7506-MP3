"""Inspect residual failures of cpu_harness_v2 on TRAIN split ONLY."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sc = json.loads((ROOT / "outputs" / "cpu_v2_train_score.json").read_text(encoding="utf-8"))
pr = json.loads((ROOT / "outputs" / "cpu_v2_train.json").read_text(encoding="utf-8"))
gold = {
    json.loads(l)["id"]: json.loads(l)
    for l in (ROOT / "official" / "MP3_SQL_student_package" / "mp3_sql" / "data" / "train_memory.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
}
pm = {p["id"]: p for p in pr["predictions"]}
fails = [x["id"] for x in sc["per_question"] if not x["passed"]]

nopub, empty_fp, nonempty_fp = [], [], []
for tid in fails:
    trace = pm[tid]["trace"]
    checks = [e for e in trace if e.get("tool") == "check"]
    passed = [e for e in checks if e["observation"].get("matches_example")]
    if not passed:
        nopub.append(tid)
    elif any(e["observation"].get("row_count") == 0 for e in passed):
        empty_fp.append(tid)
    else:
        nonempty_fp.append(tid)

print(f"TRAIN cpu_v2 fails={len(fails)}: no_pub={len(nopub)}, empty_fp={len(empty_fp)}, nonempty_fp={len(nonempty_fp)}")
print("\n=== 10 NO_PUB_PASS ON TRAIN ===")
for tid in nopub[:10]:
    g = gold[tid]
    checks = [e for e in pm[tid]["trace"] if e.get("tool") == "check"]
    last_fb = checks[-1]["observation"]
    print(f"[{tid}] calls={pm[tid]['tool_calls']} ok={last_fb['ok']} rc={last_fb['row_count']} cols={len(last_fb['columns'])}")
    print(f"  Q  : {g['question']}")
    print(f"  SUB: {pm[tid]['sql'].replace(chr(10), ' ')}")
    print(f"  GLD: {g['gold_sql']}")

print("\n=== 8 NONEMPTY FALSE-PASS ON TRAIN ===")
for tid in nonempty_fp[:8]:
    g = gold[tid]
    print(f"[{tid}] Q: {g['question']}")
    print(f"  SUB: {pm[tid]['sql'].replace(chr(10), ' ')}")
    print(f"  GLD: {g['gold_sql']}")
