"""Fast diagnostic script for MP3 train and validation splits ONLY.
Strictly never reads test split or test references.
Uses in-process read-only SQLite mirroring mp3_sql.sqlite_tool semantics
for fast offline analysis (never modifies official code).
"""
import json
import math
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "official" / "MP3_SQL_student_package"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT / "submission"))

from mp3_sql.common import load_bank, result_fingerprint, read_jsonl
from mp3_sql.environment import Tools
from mp3_sql.score import load_cases
from cpu_harness_v2 import normalize
from mp3_sql.sqlite_tool import validate_sql
repairs = lambda sql, q: []

ALLOWED_FUNCTIONS = set(
    "count sum avg total min max abs round coalesce ifnull nullif lower upper length "
    "trim ltrim rtrim substr substring replace instr like glob printf format date "
    "datetime time julianday strftime unixepoch typeof group_concat hex unicode "
    "char concat concat_ws iif sign ceil ceiling floor pow power sqrt log log10 ln "
    "json_extract json_array_length json_valid row_number rank dense_rank lag lead "
    "ntile first_value last_value nth_value cume_dist percent_rank".split()
)


def fast_execute_sql(database, sql, tables):
    try:
        validate_sql(sql)
    except ValueError as error:
        return {"ok": False, "columns": [], "rows": [],
                "error": {"type": "InvalidSQL", "message": str(error)}}
    allowed_tables = {name.casefold() for name in tables}

    def authorize(action, arg1, arg2, db, source):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if (action == sqlite3.SQLITE_READ and (arg1 or "").casefold() in allowed_tables
                and db in ("main", None)):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in ALLOWED_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    deadline = time.monotonic() + 0.6
    steps = [0]

    def progress():
        steps[0] += 1000
        return steps[0] > 5_000_000 or time.monotonic() > deadline

    try:
        uri = Path(database).absolute().as_uri() + "?mode=ro&immutable=1"
        with sqlite3.connect(uri, uri=True) as c:
            c.enable_load_extension(False)
            c.execute("PRAGMA query_only=ON")
            c.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
            c.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 16_000)
            c.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 100)
            c.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 100)
            c.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 20)
            c.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP, 100_000)
            c.set_authorizer(authorize)
            c.set_progress_handler(progress, 1000)
            cursor = c.execute(sql)
            rows = cursor.fetchmany(5001)
            if len(rows) > 5000:
                raise ValueError("Result exceeds 5000 rows")
            output = []
            for row in rows:
                cells = []
                for value in row:
                    if isinstance(value, bytes):
                        value = "blob:" + value.hex()
                    if isinstance(value, str) and len(value.encode()) > 4000:
                        raise ValueError("Result cell exceeds 4000 bytes")
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError("Non-finite SQL result")
                    cells.append(value)
                output.append(cells)
            return {"ok": True, "columns": [item[0] for item in cursor.description],
                    "rows": output, "error": None}
    except (sqlite3.Error, ValueError, MemoryError) as error:
        return {"ok": False, "columns": [], "rows": [],
                "error": {"type": type(error).__name__, "message": str(error)[:300]}}


def eval_sql_on_task(sql, row, folder, manifest, expected_pub, cases_for_task, case_root, tables, cache):
    meta = manifest["databases"][row["db_id"]]
    pub_key = (meta["public_sha256"], sql)
    pub_raw = cache.get(pub_key)
    if pub_raw is None:
        pub_raw = fast_execute_sql(folder / meta["public_path"], sql, tables)
        cache[pub_key] = pub_raw
    pub_pass = bool(pub_raw["ok"] and result_fingerprint(pub_raw, row["ordered"]) == expected_pub)

    inst_passes = []
    for case in cases_for_task:
        key = (case["database_sha256"], sql)
        res = cache.get(key)
        if res is None:
            res = fast_execute_sql(case_root / case["path"], sql, tables)
            cache[key] = res
        passed = bool(res["ok"] and result_fingerprint(res, row["ordered"]) == case["expected"])
        inst_passes.append(passed)
    return {
        "ok": bool(pub_raw["ok"]),
        "error": pub_raw.get("error"),
        "row_count": len(pub_raw.get("rows") or []),
        "cols": len(pub_raw.get("columns") or []),
        "pub_pass": pub_pass,
        "all3_pass": all(inst_passes),
        "inst_passes": inst_passes,
    }


def classify_error(eval_res, expected_example):
    if not eval_res["ok"]:
        raw_err = eval_res["error"]
        if isinstance(raw_err, dict):
            err = f"{raw_err.get('type', '')}: {raw_err.get('message', raw_err)}".lower()
        else:
            err = str(raw_err or "").lower()
        if "no such column" in err:
            return "err:no_such_column"
        if "no such table" in err:
            return "err:no_such_table"
        if "ambiguous" in err:
            return "err:ambiguous_col"
        if "syntax error" in err or "parse error" in err:
            return "err:syntax"
        if "misuse of aggregate" in err:
            return "err:aggregate"
        return f"err:other({err[:45]})"
    if eval_res["pub_pass"]:
        return "pub_pass"
    exp_cols = len(expected_example.get("columns") or [])
    exp_rows = expected_example.get("row_count", -1)
    if eval_res["cols"] != exp_cols:
        return "wrong:col_count"
    if eval_res["row_count"] == 0 and exp_rows > 0:
        return "wrong:empty_when_nonempty"
    if eval_res["row_count"] != exp_rows:
        return "wrong:row_count"
    return "wrong:values_or_order"


def analyze_split(split):
    assert split in ("train", "validation"), "NEVER run diagnostics on test!"
    t0 = time.perf_counter()
    rows, manifest, folder = load_bank(split)
    cases, case_root = load_cases(split, folder)
    public_results = json.loads((folder / "public_results.json").read_text(encoding="utf-8"))
    hints_map = json.loads((folder / "repair_hints.json").read_text(encoding="utf-8"))
    gold_map = {}
    if split == "train":
        for item in read_jsonl(folder / "train_memory.jsonl"):
            gold_map[item["id"]] = item["gold_sql"]
    cache = {}

    stats = Counter()
    err_types_draft = Counter()
    err_types_unsolved = Counter()
    unsolved_records = []
    selection_gap_records = []
    draft_vs_hint_conflict = Counter()

    for row in rows:
        tid = row["id"]
        tables = [t["name"] for t in manifest["databases"][row["db_id"]]["schema"]]
        cases_for_task = cases["tasks"][tid]
        exp_pub = public_results[tid]
        draft = row["issue_sql"]
        raw_hints = hints_map[tid]["suggestions"]

        d_res = eval_sql_on_task(draft, row, folder, manifest, exp_pub, cases_for_task, case_root, tables, cache)
        err_types_draft[classify_error(d_res, row["example"])] += 1

        hint_votes = Counter()
        hint_evals = {}
        for h in raw_hints:
            if not isinstance(h, str):
                continue
            nh = normalize(h)
            key = nh or h
            hint_votes[key] += 1
            if key not in hint_evals:
                hint_evals[key] = eval_sql_on_task(key, row, folder, manifest, exp_pub, cases_for_task, case_root, tables, cache)

        ast_evals = {}
        for base_sql in [draft] + list(hint_evals.keys()):
            for rep in repairs(base_sql, row["question"]):
                nr = normalize(rep)
                if nr and nr != normalize(draft) and nr not in hint_evals and nr not in ast_evals:
                    ast_evals[nr] = eval_sql_on_task(nr, row, folder, manifest, exp_pub, cases_for_task, case_root, tables, cache)

        d_pub, d_3 = d_res["pub_pass"], d_res["all3_pass"]
        h_pub = any(v["pub_pass"] for v in hint_evals.values())
        h_3 = any(v["all3_pass"] for v in hint_evals.values())
        a_3 = any(v["all3_pass"] for v in ast_evals.values())
        dh_pub = d_pub or h_pub
        dh_3 = d_3 or h_3
        dha_3 = dh_3 or a_3

        stats["n"] += 1
        stats["draft_pub"] += int(d_pub)
        stats["draft_3"] += int(d_3)
        stats["draft_false_pass"] += int(d_pub and not d_3)
        stats["hint_pub"] += int(h_pub)
        stats["hint_3"] += int(h_3)
        stats["dh_pub"] += int(dh_pub)
        stats["dh_3"] += int(dh_3)
        stats["dha_3"] += int(dha_3)
        draft_vs_hint_conflict[(d_3, h_3)] += 1

        pool = {}
        dn = normalize(draft) or draft
        pool[dn] = (d_res, "draft", hint_votes.get(dn, 0))
        for k, v in hint_evals.items():
            if k not in pool:
                pool[k] = (v, "hint", hint_votes[k])
            else:
                pool[k] = (pool[k][0], "draft+hint", hint_votes[k])

        pub_passing = [(k, v, src, cnt) for k, (v, src, cnt) in pool.items() if v["pub_pass"]]
        if dh_3:
            stats["solvable_dh"] += 1
            if len(pub_passing) == 1:
                stats["solvable_dh_unique_pub_pass"] += 1
            elif len(pub_passing) > 1:
                stats["solvable_dh_multi_pub_pass"] += 1
                best_vote = max(pub_passing, key=lambda x: (x[3], 1 if "draft" in x[2] else 0))
                if best_vote[1]["all3_pass"]:
                    stats["solvable_dh_multi_consensus_ok"] += 1
                else:
                    selection_gap_records.append({
                        "id": tid,
                        "db_id": row["db_id"],
                        "question": row["question"],
                        "ordered": row["ordered"],
                        "draft_3": d_3,
                        "gold_sql": gold_map.get(tid),
                        "candidates": [
                            {"sql": k, "src": src, "votes": cnt, "all3": v["all3_pass"], "row_count": v["row_count"]}
                            for k, v, src, cnt in pub_passing
                        ],
                    })
        else:
            stats["unsolved_dh"] += 1
            if dh_pub:
                stats["unsolved_dh_has_false_pass"] += 1
                err_types_unsolved["all_pub_pass_are_false_pass"] += 1
            else:
                stats["unsolved_dh_no_pub_pass"] += 1
                all_cands = [v for v, _, _ in pool.values()]
                ok_cands = [v for v in all_cands if v["ok"]]
                et = classify_error(ok_cands[0] if ok_cands else all_cands[0], row["example"])
                err_types_unsolved[et] += 1
            unsolved_records.append({
                "id": tid,
                "db_id": row["db_id"],
                "question": row["question"],
                "ordered": row["ordered"],
                "draft": draft,
                "draft_err": classify_error(d_res, row["example"]),
                "dh_pub": dh_pub,
                "ast_fixed": a_3,
                "gold_sql": gold_map.get(tid),
                "unique_hints": [
                    {"sql": k, "votes": hint_votes[k], "err": classify_error(v, row["example"]), "pub": v["pub_pass"]}
                    for k, v in hint_evals.items()
                ],
            })

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "split": split,
        "elapsed_sec": elapsed,
        "stats": dict(stats),
        "rates_pct": {
            "draft_3": round(100 * stats["draft_3"] / stats["n"], 2),
            "hint_oracle_3": round(100 * stats["hint_3"] / stats["n"], 2),
            "draft_or_hint_oracle_3": round(100 * stats["dh_3"] / stats["n"], 2),
            "draft_or_hint_or_basic_ast_oracle_3": round(100 * stats["dha_3"] / stats["n"], 2),
            "draft_or_hint_pub_oracle": round(100 * stats["dh_pub"] / stats["n"], 2),
        },
        "draft_vs_hint_truth_matrix": {
            f"draft={k[0]}_hint={k[1]}": v for k, v in sorted(draft_vs_hint_conflict.items())
        },
        "err_types_draft": dict(err_types_draft.most_common()),
        "err_types_unsolved_dh": dict(err_types_unsolved.most_common()),
        "selection_gap_count": len(selection_gap_records),
        "unsolved_dh_count": len(unsolved_records),
    }
    return summary, selection_gap_records, unsolved_records


def main():
    out_dir = ROOT / "outputs" / "diagnostics_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        summary, sel_gap, unsolved = analyze_split(split)
        (out_dir / f"{split}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / f"{split}_selection_gap.json").write_text(json.dumps(sel_gap, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / f"{split}_unsolved_dh.json").write_text(json.dumps(unsolved, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"=== {split.upper()} ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
