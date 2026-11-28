"""Build rich 5-view SFT v2 dataset strictly from TRAIN split ONLY (480 tasks).
Never reads validation or test splits, references, or databases.
Views:
  1. full_repair: schema+FKs + draft + hints + execution feedback + retrieved[0]
  2. draft_only: schema+FKs + draft + feedback + retrieved[0] (no hints!)
  3. from_scratch: schema+FKs + question + example shape + retrieved[:2] (no draft/hints -> breaks anchor bias!)
  4. multiturn_recovery: real failing SQL from cpu_harness_v2 train traces + exact error/rc feedback + probed values -> gold_sql
  5. verify_empty_disambig: empty-result or multi-pass/false-pass tasks WITH probed values -> gold_sql
"""
import json
import sys
from collections import Counter
from pathlib import Path
import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "official" / "MP3_SQL_student_package"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT / "submission"))

from mp3_sql.common import load_bank, read_jsonl, result_fingerprint
from mp3_sql.environment import Tools
from mp3_sql.score import load_cases
from diagnose_coverage import fast_execute_sql
from cpu_harness_v2 import normalize, _extract_string_eq_cols, _resolve_table_for_col
from prompt_utils import SYSTEM_PROMPT, build_repair_prompt


def eval_pub_and_all3(sql, row, folder, manifest, expected_pub, cases_for_task, case_root, tables, cache):
    meta = manifest["databases"][row["db_id"]]
    pub_key = (meta["public_sha256"], sql)
    pub = cache.get(pub_key)
    if pub is None:
        pub = fast_execute_sql(folder / meta["public_path"], sql, tables)
        cache[pub_key] = pub
    fb = {
        "ok": pub["ok"],
        "columns": pub["columns"],
        "rows": pub["rows"][:8],
        "row_count": len(pub["rows"]),
        "truncated": len(pub["rows"]) > 8,
        "error": pub["error"],
        "matches_example": bool(pub["ok"] and result_fingerprint(pub, row["ordered"]) == expected_pub),
    }
    all3 = True
    for case in cases_for_task:
        key = (case["database_sha256"], sql)
        res = cache.get(key)
        if res is None:
            res = fast_execute_sql(case_root / case["path"], sql, tables)
            cache[key] = res
        if not (res["ok"] and result_fingerprint(res, row["ordered"]) == case["expected"]):
            all3 = False
            break
    return fb, all3


def main():
    rows, manifest, folder = load_bank("train")
    cases, case_root = load_cases("train", folder)
    public_results = json.loads((folder / "public_results.json").read_text(encoding="utf-8"))
    hints_map = json.loads((folder / "repair_hints.json").read_text(encoding="utf-8"))
    gold_map = {x["id"]: x["gold_sql"] for x in read_jsonl(folder / "train_memory.jsonl")}
    tools = Tools(folder, manifest, isolated=False, cache={})
    cache = {}

    # Also load cpu_v2_train trace if available for realistic multi-turn error recovery
    cpu_v2_train_map = {}
    cpu_v2_path = ROOT / "outputs" / "cpu_v2_train.json"
    if cpu_v2_path.exists():
        doc = json.loads(cpu_v2_path.read_text(encoding="utf-8"))
        cpu_v2_train_map = {p["id"]: p for p in doc.get("predictions", [])}

    records = []
    view_counts = Counter()

    for row in rows:
        tid = row["id"]
        gold_raw = gold_map[tid]
        gold = normalize(gold_raw) or gold_raw.strip()
        schema = manifest["databases"][row["db_id"]]["schema"]
        tables = [t["name"] for t in schema]
        exp_pub = public_results[tid]
        cases_for_task = cases["tasks"][tid]
        draft = row["issue_sql"]
        raw_hints = hints_map[tid]["suggestions"]

        d_fb, d_all3 = eval_pub_and_all3(draft, row, folder, manifest, exp_pub, cases_for_task, case_root, tables, cache)

        votes = Counter()
        ordered_hints = []
        for h in raw_hints:
            nh = normalize(h)
            if nh:
                votes[nh] += 1
                if nh not in ordered_hints:
                    ordered_hints.append(nh)
        ordered_hints.sort(key=lambda s: -votes[s])

        hint_attempts = []
        any_hint_all3 = False
        any_pub_pass = d_fb["matches_example"]
        pub_pass_cands = []
        if d_fb["matches_example"]:
            pub_pass_cands.append(("draft", draft, d_fb, d_all3))

        for hs in ordered_hints[:4]:
            h_fb, h_all3 = eval_pub_and_all3(hs, row, folder, manifest, exp_pub, cases_for_task, case_root, tables, cache)
            any_hint_all3 = any_hint_all3 or h_all3
            any_pub_pass = any_pub_pass or h_fb["matches_example"]
            lbl = f"hint_v{votes[hs]}"
            hint_attempts.append({"label": lbl, "sql": hs, "fb": h_fb, "all3": h_all3})
            if h_fb["matches_example"]:
                pub_pass_cands.append((lbl, hs, h_fb, h_all3))

        retrieved = tools.retrieve(row, row["question"] + " " + draft)[:2]

        # Probe distinct values for string-literal filters in draft/hints/gold (from public DB only!)
        probed = {}
        meta = manifest["databases"][row["db_id"]]
        for cand_sql in [draft] + ordered_hints[:2]:
            try:
                tree = sqlglot.parse_one(cand_sql, read="sqlite")
                for tbl_a, cname, lval, _ in _extract_string_eq_cols(tree)[:3]:
                    tname = _resolve_table_for_col(tree, tbl_a, cname, schema)
                    if tname and (tname.lower(), cname.lower()) not in probed:
                        psql = f'SELECT DISTINCT "{cname}" FROM "{tname}" LIMIT 30'
                        pres = fast_execute_sql(folder / meta["public_path"], psql, tables)
                        if pres["ok"]:
                            probed[(tname, cname)] = [r[0] for r in pres["rows"] if r]
            except Exception:
                pass

        target_text = f"```sql\n{gold}\n```"
        full_attempts = [{"label": "draft", "sql": draft, "fb": d_fb}] + [
            {"label": a["label"], "sql": a["sql"], "fb": a["fb"]} for a in hint_attempts
        ]

        # View 1: Full-context repair (480)
        p1 = build_repair_prompt(
            row["question"], row["ordered"], row["example"], schema,
            full_attempts, probed_values=probed if (probed and (not any_pub_pass or row["example"].get("row_count") == 0)) else None,
            retrieved=retrieved[:1], mode="repair",
        )
        records.append({"id": tid, "view": "full_repair", "system": SYSTEM_PROMPT, "user": p1, "assistant": target_text})
        view_counts["full_repair"] += 1

        # View 2: Draft-only repair (480)
        p2 = build_repair_prompt(
            row["question"], row["ordered"], row["example"], schema,
            [{"label": "draft", "sql": draft, "fb": d_fb}],
            probed_values=probed if (probed and not d_fb["matches_example"]) else None,
            retrieved=retrieved[:1], mode="repair",
        )
        records.append({"id": tid, "view": "draft_only", "system": SYSTEM_PROMPT, "user": p2, "assistant": target_text})
        view_counts["draft_only"] += 1

        # View 3: From-scratch schema-grounded generation (480 - zero draft/hint anchor bias!)
        p3 = build_repair_prompt(
            row["question"], row["ordered"], row["example"], schema,
            [], probed_values=probed if probed else None,
            retrieved=retrieved[:2], mode="scratch",
        )
        records.append({"id": tid, "view": "from_scratch", "system": SYSTEM_PROMPT, "user": p3, "assistant": target_text})
        view_counts["from_scratch"] += 1

        # View 4: Hard multi-turn recovery (for tasks where draft+hints didn't solve all 3, using real trace attempts!)
        if not (d_all3 or any_hint_all3):
            extra_attempts = list(full_attempts)
            if tid in cpu_v2_train_map:
                seen_s = {normalize(a["sql"]) for a in extra_attempts}
                for ev in cpu_v2_train_map[tid]["trace"]:
                    if ev.get("tool") == "check":
                        ns = normalize(ev["sql"])
                        if ns and ns not in seen_s:
                            extra_attempts.append({"label": "ast_attempt", "sql": ev["sql"], "fb": ev["observation"]})
                            seen_s.add(ns)
            mode = "verify" if any_pub_pass else "repair"
            p4 = build_repair_prompt(
                row["question"], row["ordered"], row["example"], schema,
                extra_attempts, probed_values=probed if probed else None,
                retrieved=retrieved[:2], mode=mode,
            )
            records.append({"id": tid, "view": "multiturn_recovery", "system": SYSTEM_PROMPT, "user": p4, "assistant": target_text})
            view_counts["multiturn_recovery"] += 1

        # View 5: Verification / empty-result & false-pass disambiguation
        has_false_pass = any(not a3 for _, _, _, a3 in pub_pass_cands)
        is_empty = row["example"].get("row_count", -1) == 0
        if len(pub_pass_cands) >= 2 or has_false_pass or is_empty:
            p5 = build_repair_prompt(
                row["question"], row["ordered"], row["example"], schema,
                full_attempts, probed_values=probed if probed else None,
                retrieved=retrieved[:1], mode="verify",
            )
            records.append({"id": tid, "view": "verify_disambig", "system": SYSTEM_PROMPT, "user": p5, "assistant": target_text})
            view_counts["verify_disambig"] += 1

    out_path = ROOT / "outputs" / "sft_train_v2.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} SFT v2 examples to {out_path}")
    print("View breakdown:", dict(view_counts))


if __name__ == "__main__":
    main()
