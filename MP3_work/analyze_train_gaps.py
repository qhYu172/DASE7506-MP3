"""Deep error taxonomy on TRAIN split ONLY (480 tasks).
Categorizes the 123 tasks where neither draft nor 4 cached hints pass all 3 instances,
by comparing best hint/draft AST against gold_sql on TRAIN only.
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
from mp3_sql.common import load_bank

rows, manifest, folder = load_bank("train")
row_map = {r["id"]: r for r in rows}
unsolved = json.loads((ROOT / "outputs" / "diagnostics_v2" / "train_unsolved_dh.json").read_text(encoding="utf-8"))

# Print 1 sample schema structure
sample_db = rows[0]["db_id"]
print("=== SAMPLE SCHEMA ===")
print(json.dumps(manifest["databases"][sample_db]["schema"][:2], indent=2))

cats = Counter()
examples = {}


def parse_safe(sql):
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None


for item in unsolved:
    gold = item["gold_sql"]
    g_ast = parse_safe(gold)
    # Pick best hint (highest votes) or draft
    cands = sorted(item["unique_hints"], key=lambda x: (-int(x["pub"]), -x["votes"]))
    best = cands[0]["sql"] if cands else item["draft"]
    b_ast = parse_safe(best)

    tags = []
    if g_ast is None or b_ast is None:
        tags.append("parse_fail")
    else:
        g_is_set = isinstance(g_ast, (exp.Except, exp.Intersect, exp.Union))
        b_is_set = isinstance(b_ast, (exp.Except, exp.Intersect, exp.Union))
        if g_is_set != b_is_set:
            tags.append(f"set_op({type(g_ast).__name__}_vs_{type(b_ast).__name__})")
        if isinstance(g_ast, exp.Select) and isinstance(b_ast, exp.Select):
            g_dist = bool(g_ast.args.get("distinct"))
            b_dist = bool(b_ast.args.get("distinct"))
            if g_dist != b_dist:
                tags.append(f"distinct(gold={g_dist})")
            g_cols = len(g_ast.expressions)
            b_cols = len(b_ast.expressions)
            if g_cols != b_cols:
                tags.append(f"col_count(gold={g_cols},best={b_cols})")
            g_joins = [(j.args.get("side") or "INNER").upper() for j in g_ast.find_all(exp.Join)]
            b_joins = [(j.args.get("side") or "INNER").upper() for j in b_ast.find_all(exp.Join)]
            if len(g_joins) != len(b_joins):
                tags.append(f"join_count(gold={len(g_joins)},best={len(b_joins)})")
            elif g_joins != b_joins:
                tags.append("join_type_diff(LEFT_vs_INNER)")
            g_gb = bool(g_ast.args.get("group"))
            b_gb = bool(b_ast.args.get("group"))
            if g_gb != b_gb:
                tags.append(f"group_by(gold={g_gb})")
            g_lim = bool(g_ast.args.get("limit"))
            b_lim = bool(b_ast.args.get("limit"))
            if g_lim != b_lim:
                tags.append(f"limit(gold={g_lim})")
            g_sub = len(list(g_ast.find_all(exp.Subquery)))
            b_sub = len(list(b_ast.find_all(exp.Subquery)))
            if g_sub != b_sub:
                tags.append(f"subquery(gold={g_sub},best={b_sub})")
            g_lits = sorted(str(l.this) for l in g_ast.find_all(exp.Literal) if l.is_string)
            b_lits = sorted(str(l.this) for l in b_ast.find_all(exp.Literal) if l.is_string)
            if g_lits != b_lits:
                if [x.lower() for x in g_lits] == [x.lower() for x in b_lits]:
                    tags.append("string_literal_CASE_only")
                else:
                    tags.append("string_literal_diff")
            g_tables = sorted({t.name.lower() for t in g_ast.find_all(exp.Table) if t.name})
            b_tables = sorted({t.name.lower() for t in b_ast.find_all(exp.Table) if t.name})
            if g_tables != b_tables:
                tags.append("table_set_diff")
        if not tags:
            tags.append("same_skeleton_col_or_pred_diff")

    for t in tags:
        cats[t] += 1
        if t not in examples:
            examples[t] = {"id": item["id"], "q": item["question"], "best": best, "gold": gold, "err": cands[0]["err"] if cands else item["draft_err"]}

print("\n=== UNSOLVED TRAIN (123) DIFF TAGS ===")
for k, v in cats.most_common():
    print(f"  {k:35s}: {v:3d}")

print("\n=== EXAMPLE PER TOP TAG ===")
for k, _ in cats.most_common(12):
    ex = examples[k]
    print(f"\n[{k}] ({ex['err']}) Q: {ex['q']}")
    print(f"  BEST: {ex['best']}")
    print(f"  GOLD: {ex['gold']}")
