"""Build SFT v4 (with real public-DB sample table rows) + DPO v4 preference pairs
STRICTLY from the official TRAIN split (480 tasks).
Never reads validation or test splits, references, or databases.
"""
import copy
import json
import random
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


def shuffle_schema(schema, rng):
    s = copy.deepcopy(schema)
    rng.shuffle(s)
    for t in s:
        if t.get("foreign_keys"):
            rng.shuffle(t["foreign_keys"])
    return s


def pick_probe_tables(sql_list, schema, max_tables=2):
    """Pick up to max_tables referenced tables (matching schema names) for SELECT * LIMIT 5."""
    valid = {t["name"].lower(): t["name"] for t in schema}
    chosen = []
    for s in sql_list:
        try:
            tree = sqlglot.parse_one(s, read="sqlite")
            for tbl in tree.find_all(exp.Table):
                if tbl.name and tbl.name.lower() in valid:
                    real = valid[tbl.name.lower()]
                    if real not in chosen:
                        chosen.append(real)
                        if len(chosen) >= max_tables:
                            return chosen
        except Exception:
            continue
    for t in schema:
        if t["name"] not in chosen:
            chosen.append(t["name"])
            if len(chosen) >= max_tables:
                break
    return chosen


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
    rng = random.Random(7506)
    rows, manifest, folder = load_bank("train")
    cases, case_root = load_cases("train", folder)
    public_results = json.loads((folder / "public_results.json").read_text(encoding="utf-8"))
    hints_map = json.loads((folder / "repair_hints.json").read_text(encoding="utf-8"))
    gold_map = {x["id"]: x["gold_sql"] for x in read_jsonl(folder / "train_memory.jsonl")}
    cache = {}

    cpu_v2_train_map = {}
    cpu_v2_path = ROOT / "outputs" / "cpu_v2_train.json"
    if cpu_v2_path.exists():
        doc = json.loads(cpu_v2_path.read_text(encoding="utf-8"))
        cpu_v2_train_map = {p["id"]: p for p in doc.get("predictions", [])}

    sft_records = []
    dpo_records = []
    view_counts = Counter()
    dpo_counts = Counter()

    for row in rows:
        tid = row["id"]
        gold_raw = gold_map[tid]
        gold = normalize(gold_raw) or gold_raw.strip()
        schema = manifest["databases"][row["db_id"]]["schema"]
        tables = [t["name"] for t in schema]
        meta = manifest["databases"][row["db_id"]]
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
        wrong_cands_false_pass = []
        wrong_cands_fail = []

        dn = normalize(draft) or draft
        if not d_all3:
            if d_fb["matches_example"]:
                wrong_cands_false_pass.append(dn)
            elif d_fb["ok"]:
                wrong_cands_fail.append(dn)

        for hs in ordered_hints[:4]:
            h_fb, h_all3 = eval_pub_and_all3(hs, row, folder, manifest, exp_pub, cases_for_task, case_root, tables, cache)
            any_hint_all3 = any_hint_all3 or h_all3
            any_pub_pass = any_pub_pass or h_fb["matches_example"]
            lbl = f"hint_v{votes[hs]}"
            hint_attempts.append({"label": lbl, "sql": hs, "fb": h_fb, "all3": h_all3})
            if not h_all3:
                if h_fb["matches_example"] and hs not in wrong_cands_false_pass:
                    wrong_cands_false_pass.append(hs)
                elif hs not in wrong_cands_fail:
                    wrong_cands_fail.append(hs)

        # Fetch real public-DB sample rows (SELECT * FROM tbl LIMIT 5) for primary table(s)
        sample_tables = pick_probe_tables(ordered_hints[:1] + [draft], schema, max_tables=2)
        table_samples = {}
        for st in sample_tables:
            tsql = f'SELECT * FROM "{st}" LIMIT 5'
            tres = fast_execute_sql(folder / meta["public_path"], tsql, tables)
            if tres["ok"] and tres["rows"]:
                table_samples[st] = {"columns": tres["columns"], "rows": tres["rows"][:4]}

        # Probe distinct string-eq values
        probed = {}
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

        # View 1: Full-context repair WITH table sample rows
        p1 = build_repair_prompt(
            row["question"], row["ordered"], row["example"], schema,
            full_attempts, probed_values=probed if probed else None,
            table_samples=table_samples if table_samples else None,
            mode="repair",
        )
        sft_records.append({"id": tid, "view": "full_repair", "system": SYSTEM_PROMPT, "user": p1, "assistant": target_text})
        view_counts["full_repair"] += 1

        # View 2: Draft-only repair (shuffled schema + sample rows)
        p2 = build_repair_prompt(
            row["question"], row["ordered"], row["example"], shuffle_schema(schema, rng),
            [{"label": "draft", "sql": draft, "fb": d_fb}],
            probed_values=probed if probed else None,
            table_samples=table_samples if table_samples else None,
            mode="repair",
        )
        sft_records.append({"id": tid, "view": "draft_only_shuf", "system": SYSTEM_PROMPT, "user": p2, "assistant": target_text})
        view_counts["draft_only_shuf"] += 1

        # View 3: From-scratch (shuffled schema + sample rows -> pure grounded Text-to-SQL!)
        p3 = build_repair_prompt(
            row["question"], row["ordered"], row["example"], shuffle_schema(schema, rng),
            [], probed_values=probed if probed else None,
            table_samples=table_samples if table_samples else None,
            mode="scratch",
        )
        sft_records.append({"id": tid, "view": "from_scratch_shuf", "system": SYSTEM_PROMPT, "user": p3, "assistant": target_text})
        view_counts["from_scratch_shuf"] += 1

        # View 4: Hard multi-turn recovery (2x for unsolved train tasks)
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
            for rep_i in range(2):
                sc_i = schema if rep_i == 0 else shuffle_schema(schema, rng)
                p4 = build_repair_prompt(
                    row["question"], row["ordered"], row["example"], sc_i,
                    extra_attempts, probed_values=probed if probed else None,
                    table_samples=table_samples if table_samples else None,
                    mode=mode,
                )
                sft_records.append({"id": tid, "view": f"hard_recovery_{rep_i}", "system": SYSTEM_PROMPT, "user": p4, "assistant": target_text})
                view_counts["hard_recovery"] += 1

        # View 5: Verify mode (empty / multi-pass / false-pass) WITH sample rows
        is_empty = row["example"].get("row_count", -1) == 0
        if wrong_cands_false_pass or is_empty or len([a for a in hint_attempts if a["fb"]["matches_example"]]) >= 2:
            p5 = build_repair_prompt(
                row["question"], row["ordered"], row["example"], schema,
                full_attempts, probed_values=probed if probed else None,
                table_samples=table_samples if table_samples else None,
                mode="verify",
            )
            sft_records.append({"id": tid, "view": "verify_disambig", "system": SYSTEM_PROMPT, "user": p5, "assistant": target_text})
            view_counts["verify_disambig"] += 1

        # === BUILD DPO PREFERENCE PAIRS (strictly from TRAIN!) ===
        # Priority 1: False-passing rejected candidates (gold_sql > false_pass_sql) in BOTH verify & scratch modes!
        for rej in wrong_cands_false_pass[:2]:
            if rej == gold:
                continue
            rej_text = f"```sql\n{rej}\n```"
            p_ver = build_repair_prompt(
                row["question"], row["ordered"], row["example"], schema,
                full_attempts, probed_values=probed if probed else None,
                table_samples=table_samples if table_samples else None,
                mode="verify",
            )
            dpo_records.append({
                "id": tid, "kind": "false_pass_verify", "system": SYSTEM_PROMPT,
                "user": p_ver, "chosen": target_text, "rejected": rej_text,
            })
            dpo_counts["false_pass_verify"] += 1

            p_scr = build_repair_prompt(
                row["question"], row["ordered"], row["example"], schema,
                [], probed_values=probed if probed else None,
                table_samples=table_samples if table_samples else None,
                mode="scratch",
            )
            dpo_records.append({
                "id": tid, "kind": "false_pass_scratch", "system": SYSTEM_PROMPT,
                "user": p_scr, "chosen": target_text, "rejected": rej_text,
            })
            dpo_counts["false_pass_scratch"] += 1

        # Priority 2: Hard failing candidates (gold_sql > wrong_hint/draft) in repair mode
        for rej in wrong_cands_fail[:1]:
            if rej == gold:
                continue
            rej_text = f"```sql\n{rej}\n```"
            dpo_records.append({
                "id": tid, "kind": "hard_fail_repair", "system": SYSTEM_PROMPT,
                "user": p1, "chosen": target_text, "rejected": rej_text,
            })
            dpo_counts["hard_fail_repair"] += 1

    sft_path = ROOT / "outputs" / "sft_train_v4.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for r in sft_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dpo_path = ROOT / "outputs" / "dpo_train_v4.jsonl"
    with dpo_path.open("w", encoding="utf-8") as f:
        for r in dpo_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(sft_records)} SFT v4 examples -> {sft_path}")
    print("SFT breakdown:", dict(view_counts))
    print(f"Wrote {len(dpo_records)} DPO v4 preference pairs -> {dpo_path}")
    print("DPO breakdown:", dict(dpo_counts))


if __name__ == "__main__":
    main()
