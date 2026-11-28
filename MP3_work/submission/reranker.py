"""Lightweight, dependency-free Pairwise ML Candidate Reranker for MP3 SQL Repair Agent.
Features are strictly computed from tool observations (question, schema, execution feedback,
hint votes, probed values, and LLM verification signals). Weights are fit strictly on train
with GroupKFold(db_id) CV and loaded from a tiny JSON file (< 2 KB).
"""
import json
import re
from pathlib import Path
import sqlglot
from sqlglot import exp

from cpu_harness_v2 import _extract_string_eq_cols, _resolve_table_for_col, _schema_index, normalize

FEATURE_NAMES = [
    "hint_vote_frac",
    "is_draft",
    "is_llm_verified_frac",
    "is_llm_generated",
    "empty_x_hint_vote_frac",
    "empty_x_is_draft",
    "empty_x_is_llm_verified_frac",
    "has_distinct_asked",
    "has_distinct_unasked",
    "has_count_distinct_unasked",
    "has_limit_on_plural_unordered",
    "extra_joins_vs_min",
    "n_joins_norm",
    "has_order_by_when_ordered",
    "has_order_by_id_when_alpha",
    "has_is_not_null_unasked",
    "has_type_mismatch_join",
    "fk_join_ratio",
    "has_dup_proj",
    "has_dup_lit_across_cols",
    "probed_val_exact_match",
    "probed_val_case_mismatch",
    "has_set_op",
    "has_subquery",
    "rel_sql_len",
]


def extract_candidate_features(
    sql,
    obs,
    votes,
    is_draft,
    fb,
    schema=None,
    probed_values=None,
    llm_verify_frac=0.0,
    is_llm_gen=False,
    min_joins_in_pool=0,
    min_len_in_pool=1,
):
    q = (obs["task"]["question"] or "").lower()
    ordered = bool(obs.get("ordered", False))
    probed_values = probed_values or {}
    ns = normalize(sql) or sql
    v_frac = min(4, votes.get(ns, 0)) / 4.0
    is_empty = 1.0 if fb.get("row_count", 0) == 0 else 0.0

    feats = {k: 0.0 for k in FEATURE_NAMES}
    feats["hint_vote_frac"] = v_frac
    feats["is_draft"] = 1.0 if is_draft else 0.0
    feats["is_llm_verified_frac"] = float(llm_verify_frac)
    feats["is_llm_generated"] = 1.0 if is_llm_gen else 0.0
    feats["empty_x_hint_vote_frac"] = is_empty * v_frac
    feats["empty_x_is_draft"] = is_empty * (1.0 if is_draft else 0.0)
    feats["empty_x_is_llm_verified_frac"] = is_empty * float(llm_verify_frac)
    feats["rel_sql_len"] = min(3.0, (len(ns) - min_len_in_pool) / max(40.0, float(min_len_in_pool)))

    try:
        tree = sqlglot.parse_one(ns, read="sqlite")
    except Exception:
        return [feats[k] for k in FEATURE_NAMES]

    q_asks_distinct = bool(re.search(r"\b(distinct|unique|different)\b", q))
    q_asks_plural = bool(re.search(r"\b(what are|list|show|find all|names|dates|titles|ids|countries|cities|students|customers|employees)\b", q))
    q_has_superlative = bool(re.search(r"\b(most|least|highest|lowest|largest|smallest|oldest|youngest|first|last|latest|earliest|maximum|minimum|max|min|top|best|worst|single|only one|one)\b", q))
    sl = ns.lower()

    if isinstance(tree, exp.SetOperation):
        feats["has_set_op"] = 1.0
    if any(True for _ in tree.find_all(exp.Subquery)):
        feats["has_subquery"] = 1.0

    joins = list(tree.find_all(exp.Join))
    n_joins = len(joins)
    feats["n_joins_norm"] = min(4.0, float(n_joins)) / 4.0
    feats["extra_joins_vs_min"] = min(3.0, float(max(0, n_joins - min_joins_in_pool)))

    if schema and joins:
        col_types, fk_pairs = _schema_index(schema)
        alias_map = {}
        for tbl in tree.find_all(exp.Table):
            if tbl.name:
                alias_map[tbl.name.lower()] = tbl.name.lower()
                if tbl.alias:
                    alias_map[tbl.alias.lower()] = tbl.name.lower()
        fk_hits, join_eqs = 0, 0
        for join in joins:
            on_expr = join.args.get("on")
            if on_expr:
                for eq in on_expr.find_all(exp.EQ):
                    if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                        t1 = alias_map.get((eq.this.table or "").lower())
                        t2 = alias_map.get((eq.expression.table or "").lower())
                        c1 = eq.this.name.lower()
                        c2 = eq.expression.name.lower()
                        if t1 and t2 and t1 != t2:
                            join_eqs += 1
                            if frozenset({(t1, c1), (t2, c2)}) in fk_pairs:
                                fk_hits += 1
                            else:
                                ty1, ty2 = col_types.get((t1, c1)), col_types.get((t2, c2))
                                if ty1 in ("num", "str") and ty2 in ("num", "str") and ty1 != ty2:
                                    feats["has_type_mismatch_join"] = 1.0
        if join_eqs > 0:
            feats["fk_join_ratio"] = fk_hits / float(join_eqs)

    str_eqs = _extract_string_eq_cols(tree)
    if len(str_eqs) >= 2 and isinstance(tree, exp.Select):
        lit_to_cols = {}
        for _, cname, lval, _ in str_eqs:
            lit_to_cols.setdefault(lval.lower(), set()).add(cname.lower())
        if any(len(cs) >= 2 and len(lv) >= 2 for lv, cs in lit_to_cols.items()):
            feats["has_dup_lit_across_cols"] = 1.0

    if probed_values and str_eqs:
        for tbl_a, cname, lval, _ in str_eqs:
            tname = _resolve_table_for_col(tree, tbl_a, cname, schema)
            vals = probed_values.get((tname.lower() if tname else "", cname.lower()))
            if vals:
                str_vals = [v for v in vals if isinstance(v, str)]
                if str_vals:
                    if lval in str_vals:
                        feats["probed_val_exact_match"] = 1.0
                    elif any(v.lower() == lval.lower() for v in str_vals):
                        feats["probed_val_case_mismatch"] = 1.0

    if isinstance(tree, exp.Select):
        proj_sqls = [e.sql(dialect="sqlite").lower() for e in tree.expressions]
        if len(proj_sqls) >= 2 and len(set(proj_sqls)) < len(proj_sqls):
            feats["has_dup_proj"] = 1.0
        has_distinct = bool(tree.args.get("distinct"))
        if has_distinct:
            if q_asks_distinct:
                feats["has_distinct_asked"] = 1.0
            else:
                feats["has_distinct_unasked"] = 1.0
        if "count(distinct" in sl and not q_asks_distinct:
            feats["has_count_distinct_unasked"] = 1.0
        if tree.args.get("limit") and not ordered and q_asks_plural and not q_has_superlative:
            feats["has_limit_on_plural_unordered"] = 1.0
        if ordered and tree.args.get("order"):
            feats["has_order_by_when_ordered"] = 1.0
        if re.search(r"order\s+by\s+[a-z0-9_.]*_id\b", sl) and re.search(r"\b(alphabet|name|address|title|date|time|age)\b", q):
            feats["has_order_by_id_when_alpha"] = 1.0
        if "is not null" in sl and not re.search(r"\b(not null|non-null|known|have a|with a)\b", q):
            feats["has_is_not_null_unasked"] = 1.0

    return [feats[k] for k in FEATURE_NAMES]


def score_with_weights(feat_vec, weights_dict):
    w = weights_dict.get("weights", [])
    if len(w) != len(feat_vec):
        return 0.0
    return sum(float(wi) * float(xi) for wi, xi in zip(w, feat_vec))
