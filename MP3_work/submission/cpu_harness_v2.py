"""CPU Harness v2: Schema-aware, feedback-driven SQL Repair Agent.
Strictly uses only tool observations and optional config; zero access to benchmark files.
"""
import json
import re
from collections import Counter
from pathlib import Path
import sqlglot
from sqlglot import exp


def normalize(sql):
    if not isinstance(sql, str) or not sql.strip():
        return None
    try:
        trees = sqlglot.parse(sql, read="sqlite")
        if len(trees) != 1 or not isinstance(trees[0], (exp.Select, exp.SetOperation)):
            return None
        if any(isinstance(n, (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop,
                              exp.Command, exp.Into)) for n in trees[0].walk()):
            return None
        result = trees[0].sql(dialect="sqlite")
        return result if len(result.encode("utf-8")) <= 16000 else None
    except Exception:
        return None


def _cell_type(val):
    if val is None:
        return "null"
    if isinstance(val, (int, float)):
        return "num"
    if isinstance(val, str):
        s = val.strip()
        try:
            float(s)
            return "num_str"
        except Exception:
            return "str"
    return "other"


def _row_signature(rows):
    if not rows:
        return None
    ncols = len(rows[0])
    sig = []
    for c in range(ncols):
        types = Counter(_cell_type(r[c]) for r in rows if c < len(r) and r[c] is not None)
        sig.append(types.most_common(1)[0][0] if types else "null")
    return sig


def _types_compatible(t1, t2):
    if t1 == t2 or t1 == "null" or t2 == "null":
        return True
    if {t1, t2} == {"num", "num_str"}:
        return True
    return False


def _extract_string_eq_cols(tree):
    """Return list of (table_or_alias, col_name, literal_str, eq_node) for simple col = 'str'."""
    out = []
    for eq in tree.find_all(exp.EQ):
        col, lit = None, None
        if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Literal) and eq.expression.is_string:
            col, lit = eq.this, eq.expression
        elif isinstance(eq.expression, exp.Column) and isinstance(eq.this, exp.Literal) and eq.this.is_string:
            col, lit = eq.expression, eq.this
        if col is not None and lit is not None:
            out.append((col.table or "", col.name, str(lit.this), eq))
    return out


def _resolve_table_for_col(tree, tbl_alias, col_name, schema):
    """Resolve SQL table name from alias or schema lookup."""
    alias_map = {}
    tables_in_q = []
    for tbl in tree.find_all(exp.Table):
        if tbl.name:
            tables_in_q.append(tbl.name)
            alias_map[tbl.name.lower()] = tbl.name
            if tbl.alias:
                alias_map[tbl.alias.lower()] = tbl.name
    if tbl_alias and tbl_alias.lower() in alias_map:
        return alias_map[tbl_alias.lower()]
    if schema:
        c_low = col_name.lower()
        for t in schema:
            if t["name"].lower() in {x.lower() for x in tables_in_q}:
                if any(c["name"].lower() == c_low for c in t["columns"]):
                    return t["name"]
    return tables_in_q[0] if len(tables_in_q) == 1 else None


def feedback_ast_repairs(sql, fb, example, question, ordered, schema=None, probed_values=None):
    """Generate targeted, prioritized SQL repairs driven directly by execution feedback."""
    probed_values = probed_values or {}
    candidates = []  # list of (priority, sql)
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return []
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        return []

    # SetOperation (UNION / INTERSECT / EXCEPT): support probed-value & case-insensitive literal fixes!
    if isinstance(tree, exp.SetOperation):
        str_eqs = _extract_string_eq_cols(tree)
        if str_eqs and probed_values:
            new = tree.copy()
            changed = False
            for tbl_a, cname, lval, _ in str_eqs:
                tname = _resolve_table_for_col(tree, tbl_a, cname, schema)
                vals = probed_values.get((tname.lower() if tname else "", cname.lower()))
                if vals:
                    lv = lval.lower()
                    matched_val = next((v for v in vals if isinstance(v, str) and v.lower() == lv and v != lval), None)
                    if matched_val is not None:
                        for eq in new.find_all(exp.EQ):
                            for side in ("this", "expression"):
                                node = eq.args.get(side)
                                if isinstance(node, exp.Literal) and node.is_string and str(node.this) == lval:
                                    eq.set(side, exp.Literal.string(matched_val))
                                    changed = True
            if changed:
                candidates.append((6, new.sql(dialect="sqlite")))
        if str_eqs and not fb.get("matches_example"):
            new = tree.copy()
            changed = False
            for eq in list(new.find_all(exp.EQ)):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Literal) and eq.expression.is_string:
                    eq.set("this", exp.Lower(this=eq.this.copy()))
                    eq.set("expression", exp.Literal.string(str(eq.expression.this).lower()))
                    changed = True
                elif isinstance(eq.expression, exp.Column) and isinstance(eq.this, exp.Literal) and eq.this.is_string:
                    eq.set("expression", exp.Lower(this=eq.expression.copy()))
                    eq.set("this", exp.Literal.string(str(eq.this.this).lower()))
                    changed = True
            if changed:
                candidates.append((13, new.sql(dialect="sqlite")))
        best_so = {}
        for prio, s in candidates:
            ns = normalize(s)
            if ns and (ns not in best_so or prio < best_so[ns]):
                best_so[ns] = prio
        return sorted(best_so.items(), key=lambda kv: kv[1])

    q = question.lower()
    ok = bool(fb.get("ok"))
    err = fb.get("error") or {}
    err_msg = (err.get("message", "") if isinstance(err, dict) else str(err)).lower()
    res_rows = fb.get("rows") or []
    res_cols = fb.get("columns") or []
    res_rc = fb.get("row_count", 0)
    exp_rows = example.get("rows") or []
    exp_cols = example.get("columns") or []
    exp_rc = example.get("row_count", -1)
    n_res_cols = len(res_cols)
    n_exp_cols = len(exp_cols)

    # 1. Execution error repairs using schema
    if not ok and schema:
        # Build schema index
        table_cols = {t["name"].lower(): (t["name"], [c["name"] for c in t["columns"]]) for t in schema}
        # Fix "no such column: X" or "ambiguous column name: X"
        m_nsc = re.search(r"no such column:\s*([a-z0-9_.]+)", err_msg)
        if m_nsc:
            bad = m_nsc.group(1)
            bad_col = bad.split(".")[-1].lower()
            # Find best matching column among tables in query
            q_tables = [t.name.lower() for t in tree.find_all(exp.Table) if t.name]
            for qt in q_tables:
                if qt in table_cols:
                    real_t, cols = table_cols[qt]
                    for c in cols:
                        cl = c.lower()
                        if cl != bad_col and (bad_col in cl or cl in bad_col or cl.replace("_", "") == bad_col.replace("_", "")):
                            new = tree.copy()
                            changed = False
                            for cn in new.find_all(exp.Column):
                                if cn.name.lower() == bad_col:
                                    cn.set("this", exp.to_identifier(c))
                                    changed = True
                            if changed:
                                candidates.append((10, new.sql(dialect="sqlite")))

    if not ok:
        best_err = {}
        for prio, s in candidates:
            ns = normalize(s)
            if ns and (ns not in best_err or prio < best_err[ns]):
                best_err[ns] = prio
        return sorted(best_err.items(), key=lambda kv: kv[1])

    # 2. Column count mismatch repairs (VERY HIGH PRECISION!)
    def _norm_cell(v):
        if v is None:
            return ("null", "")
        if isinstance(v, (int, float)):
            s = str(v) if isinstance(v, int) else format(round(v, 6), ".6f").rstrip("0").rstrip(".")
            return ("num", "0" if s == "-0" else s)
        return ("str", str(v))

    if n_exp_cols > 0 and n_res_cols != n_exp_cols and len(tree.expressions) == n_res_cols:
        exp_sig = _row_signature(exp_rows)
        res_sig = _row_signature(res_rows)
        if n_res_cols > n_exp_cols and n_res_cols <= 6:
            # Drop extra columns (and optionally reorder!) using exact row-value or type matching
            from itertools import permutations
            exp_norm = [tuple(_norm_cell(c) for c in r) for r in exp_rows] if exp_rows else []
            exp_cmp = (exp_norm if ordered else sorted(exp_norm)) if exp_norm else None
            exact_found = False
            if exp_cmp and res_rows and res_rc == exp_rc:
                for idxs in permutations(range(n_res_cols), n_exp_cols):
                    cand_norm = [tuple(_norm_cell(r[i]) for i in idxs) for r in res_rows]
                    cand_cmp = cand_norm if ordered else sorted(cand_norm)
                    if cand_cmp == exp_cmp:
                        new = tree.copy()
                        new.set("expressions", [tree.expressions[i].copy() for i in idxs])
                        candidates.append((2, new.sql(dialect="sqlite")))
                        exact_found = True
                        break
            if not exact_found:
                from itertools import combinations
                for idxs in combinations(range(n_res_cols), n_exp_cols):
                    score = 20
                    if exp_sig and res_sig:
                        compat = sum(_types_compatible(res_sig[i], exp_sig[j]) for j, i in enumerate(idxs))
                        if compat == n_exp_cols:
                            score -= 10
                    dropped = [i for i in range(n_res_cols) if i not in idxs]
                    if not re.search(r"\b(id|ids|code|number)\b", q):
                        if all("id" in (res_cols[i] or "").lower() for i in dropped):
                            score -= 4
                    new = tree.copy()
                    new.set("expressions", [tree.expressions[i].copy() for i in idxs])
                    candidates.append((score, new.sql(dialect="sqlite")))
        elif n_res_cols + 1 == n_exp_cols:
            # Missing 1 column: commonly COUNT(*) when GROUP BY or HAVING is present
            if tree.args.get("group") or tree.args.get("having"):
                new = tree.copy()
                new.set("expressions", list(new.expressions) + [exp.Count(this=exp.Star())])
                candidates.append((15, new.sql(dialect="sqlite")))

    # 3. General column-order permutation alignment (for 2 <= cols <= 5) when values/types are permuted!
    if 2 <= n_exp_cols == n_res_cols <= 5 and len(tree.expressions) == n_res_cols and not fb.get("matches_example"):
        from itertools import permutations
        exp_sig = _row_signature(exp_rows)
        res_sig = _row_signature(res_rows)

        exact_perm = None
        if exp_rows and res_rows and res_rc == exp_rc:
            exp_norm = [tuple(_norm_cell(c) for c in r) for r in exp_rows]
            exp_cmp = exp_norm if ordered else sorted(exp_norm)
            for perm in permutations(range(n_res_cols)):
                if perm == tuple(range(n_res_cols)):
                    continue
                cand_norm = [tuple(_norm_cell(r[i]) for i in perm) for r in res_rows]
                cand_cmp = cand_norm if ordered else sorted(cand_norm)
                if cand_cmp == exp_cmp:
                    exact_perm = perm
                    break
        if exact_perm is not None:
            new = tree.copy()
            new.set("expressions", [tree.expressions[i].copy() for i in exact_perm])
            candidates.append((2, new.sql(dialect="sqlite")))
        elif exp_sig and res_sig and exp_sig != res_sig:
            for perm in permutations(range(n_res_cols)):
                if perm == tuple(range(n_res_cols)):
                    continue
                if all(_types_compatible(res_sig[perm[j]], exp_sig[j]) for j in range(n_exp_cols)):
                    new = tree.copy()
                    new.set("expressions", [tree.expressions[i].copy() for i in perm])
                    candidates.append((8, new.sql(dialect="sqlite")))
                    break
        elif n_exp_cols == 2 and res_rc == exp_rc and exp_rc > 0:
            new = tree.copy()
            new.set("expressions", [tree.expressions[1].copy(), tree.expressions[0].copy()])
            candidates.append((16, new.sql(dialect="sqlite")))

    # 4. DISTINCT toggle driven by row_count mismatch!
    if n_exp_cols == n_res_cols and not fb.get("matches_example"):
        has_distinct = bool(tree.args.get("distinct"))
        if not has_distinct and exp_rc >= 0 and res_rc > exp_rc:
            new = tree.copy()
            new.set("distinct", exp.Distinct())
            candidates.append((12, new.sql(dialect="sqlite")))
        elif has_distinct and exp_rc >= 0 and res_rc < exp_rc:
            new = tree.copy()
            new.set("distinct", None)
            candidates.append((14, new.sql(dialect="sqlite")))

    # 5. LEFT JOIN <-> INNER JOIN toggle driven by row_count mismatch
    joins = list(tree.find_all(exp.Join))
    if joins and not fb.get("matches_example") and n_exp_cols == n_res_cols:
        has_left = any((j.args.get("side") or "").upper() == "LEFT" for j in joins)
        if has_left and exp_rc >= 0 and res_rc > exp_rc:
            new = tree.copy()
            for j in new.find_all(exp.Join):
                if (j.args.get("side") or "").upper() == "LEFT":
                    j.set("side", None)
            candidates.append((15, new.sql(dialect="sqlite")))
        elif not has_left and exp_rc >= 0 and res_rc < exp_rc:
            new = tree.copy()
            for j in new.find_all(exp.Join):
                if not j.args.get("side"):
                    j.set("side", "LEFT")
            candidates.append((22, new.sql(dialect="sqlite")))

    # 6. Case-insensitive / probed value string literal repair when empty or fewer rows!
    if not fb.get("matches_example") and exp_rc > 0 and res_rc < exp_rc:
        str_eqs = _extract_string_eq_cols(tree)
        if str_eqs:
            # 6a. Exact probed value replacement if available
            for tbl_a, cname, lval, _ in str_eqs:
                tname = _resolve_table_for_col(tree, tbl_a, cname, schema)
                vals = probed_values.get((tname.lower() if tname else "", cname.lower()))
                if vals:
                    # Match case-insensitively or substring
                    lv = lval.lower()
                    matched_val = None
                    for v in vals:
                        if isinstance(v, str) and v.lower() == lv and v != lval:
                            matched_val = v
                            break
                    if matched_val is None:
                        for v in vals:
                            if isinstance(v, str) and (lv in v.lower() or v.lower() in lv) and v != lval:
                                matched_val = v
                                break
                    if matched_val is not None:
                        new = tree.copy()
                        for eq in new.find_all(exp.EQ):
                            for side in ("this", "expression"):
                                node = eq.args.get(side)
                                if isinstance(node, exp.Literal) and node.is_string and str(node.this) == lval:
                                    eq.set(side, exp.Literal.string(matched_val))
                        candidates.append((9, new.sql(dialect="sqlite")))
            # 6b. General LOWER(col) = 'lower' (works across all 3 DB instances!)
            new = tree.copy()
            changed = False
            for eq in list(new.find_all(exp.EQ)):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Literal) and eq.expression.is_string:
                    eq.set("this", exp.Lower(this=eq.this.copy()))
                    eq.set("expression", exp.Literal.string(str(eq.expression.this).lower()))
                    changed = True
                elif isinstance(eq.expression, exp.Column) and isinstance(eq.this, exp.Literal) and eq.this.is_string:
                    eq.set("expression", exp.Lower(this=eq.expression.copy()))
                    eq.set("this", exp.Literal.string(str(eq.this.this).lower()))
                    changed = True
            if changed:
                candidates.append((13, new.sql(dialect="sqlite")))

    # 7. LIMIT 1 when ordered/sorted and expected 1 row but got multiple
    if not fb.get("matches_example") and exp_rc == 1 and res_rc > 1 and tree.args.get("order") and not tree.args.get("limit"):
        new = tree.copy()
        new.set("limit", exp.Limit(expression=exp.Literal.number(1)))
        candidates.append((16, new.sql(dialect="sqlite")))

    # 8. ORDER BY direction flip when values/order mismatch
    if not fb.get("matches_example") and tree.args.get("order") and n_exp_cols == n_res_cols:
        orders = list(tree.find_all(exp.Ordered))
        for idx, _ in enumerate(orders):
            new = tree.copy()
            target = list(new.find_all(exp.Ordered))[idx]
            target.set("desc", not bool(target.args.get("desc")))
            candidates.append((19, new.sql(dialect="sqlite")))

    # 9. Comparison boundary flips (> <-> >=, < <-> <=)
    if not fb.get("matches_example") and re.search(r"\b(at least|at most|more than|less than|older|younger|over|under|before|after|greater|smaller|higher|lower)\b", q):
        mapping = {exp.GT: exp.GTE, exp.GTE: exp.GT, exp.LT: exp.LTE, exp.LTE: exp.LT}
        for idx, node in enumerate(tree.walk()):
            if type(node) in mapping:
                new = tree.copy()
                old = list(new.walk())[idx]
                old.replace(mapping[type(node)](this=old.this.copy(), expression=old.expression.copy()))
                candidates.append((21, new.sql(dialect="sqlite")))

    # 10. Question-driven DISTINCT toggle even when row_count matches (to verify semantics)
    if re.search(r"\b(unique|different|distinct)\b", q) and not tree.args.get("distinct"):
        new = tree.copy()
        new.set("distinct", exp.Distinct())
        candidates.append((24, new.sql(dialect="sqlite")))

    # 11. Negation relational rewrite: WHERE col <> 'X' (or != 'X') -> SELECT proj FROM main_tbl EXCEPT SELECT proj FROM ... WHERE col = 'X'
    # Fixes classic multi-row negation bug (7 cases on train!) where != fails for 1-to-many joins!
    if not fb.get("matches_example") and re.search(r"\b(not|never|no|without|except)\b", q) and tree.args.get("where"):
        neqs = list(tree.args["where"].find_all(exp.NEQ))
        if len(neqs) == 1 and tree.args.get("from"):
            neq = neqs[0]
            # Build positive branch (replacing <> with =)
            pos_tree = tree.copy()
            pos_tree.set("distinct", None)
            for n2 in list(pos_tree.args["where"].find_all(exp.NEQ)):
                n2.replace(exp.EQ(this=n2.this.copy(), expression=n2.expression.copy()))
            # Build universe branch (same projections from base FROM table, or same joins without WHERE)
            base_from = tree.args["from"].copy()
            proj_unqual = []
            can_unqual = True
            for e in tree.expressions:
                if isinstance(e, exp.Column):
                    proj_unqual.append(exp.Column(this=e.this.copy()))
                elif isinstance(e, exp.Alias) and isinstance(e.this, exp.Column):
                    proj_unqual.append(exp.Column(this=e.this.this.copy()))
                else:
                    can_unqual = False
                    break
            if can_unqual and proj_unqual:
                univ = exp.Select(expressions=proj_unqual).from_(base_from.this.copy())
                exc = exp.Except(this=univ, expression=pos_tree, distinct=True)
                candidates.append((11, exc.sql(dialect="sqlite")))
            # Also try universe with same JOINs (minus WHERE) in case projected col is on a joined table
            univ_full = tree.copy()
            univ_full.set("where", None)
            univ_full.set("distinct", None)
            exc_full = exp.Except(this=univ_full, expression=pos_tree, distinct=True)
            candidates.append((12, exc_full.sql(dialect="sqlite")))

    # Deduplicate preserving best priority
    best_by_sql = {}
    for prio, s in candidates:
        ns = normalize(s)
        if ns and (ns not in best_by_sql or prio < best_by_sql[ns]):
            best_by_sql[ns] = prio
    return sorted(best_by_sql.items(), key=lambda kv: kv[1])


def feedback_ast_repairs_sql(sql, fb, example, question, ordered, schema=None, probed_values=None):
    return [s for s, _ in feedback_ast_repairs(sql, fb, example, question, ordered, schema, probed_values)]


def _schema_index(schema):
    """Build lookup maps for tables, columns, column types, and undirected FK pairs."""
    if not schema:
        return {}, set()
    col_types = {}  # (tbl_low, col_low) -> simplified type ('num' | 'str' | 'other')
    fk_pairs = set()  # frozenset({(t1, c1), (t2, c2)})
    for t in schema:
        tl = t["name"].lower()
        for c in t.get("columns", []):
            ct = (c.get("type") or "").lower()
            if any(k in ct for k in ("int", "num", "real", "floa", "doub", "dec")):
                st = "num"
            elif any(k in ct for k in ("char", "text", "clob", "str", "var")):
                st = "str"
            else:
                st = "other"
            col_types[(tl, c["name"].lower())] = st
        for fk in t.get("foreign_keys") or []:
            src = (fk.get("from") or "").lower()
            rt = (fk.get("table") or "").lower()
            rc = (fk.get("to") or "").lower()
            if src and rt and rc:
                fk_pairs.add(frozenset({(tl, src), (rt, rc)}))
    return col_types, fk_pairs


def semantic_score(sql, obs, votes, is_draft, fb, schema=None, probed_values=None):
    """Schema-grounded heuristic semantic score for choosing among public-example-passing candidates."""
    q = obs["task"]["question"].lower()
    probed_values = probed_values or {}
    score = 0.0
    # 1. Hint vote consensus (strongest signal from 4 Qwen3-8B draws)
    score += 3.0 * votes.get(sql, 0)
    if is_draft:
        score += 1.5
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return score

    # 2. Schema-aware JOIN / FK sanity & duplicate-literal guardrails (works for Select & SetOperation!)
    if schema:
        col_types, fk_pairs = _schema_index(schema)
        alias_map = {}
        for tbl in tree.find_all(exp.Table):
            if tbl.name:
                alias_map[tbl.name.lower()] = tbl.name.lower()
                if tbl.alias:
                    alias_map[tbl.alias.lower()] = tbl.name.lower()
        for join in tree.find_all(exp.Join):
            on_expr = join.args.get("on")
            if on_expr:
                for eq in on_expr.find_all(exp.EQ):
                    if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                        t1 = alias_map.get((eq.this.table or "").lower())
                        t2 = alias_map.get((eq.expression.table or "").lower())
                        c1 = eq.this.name.lower()
                        c2 = eq.expression.name.lower()
                        if t1 and t2 and t1 != t2:
                            pair = frozenset({(t1, c1), (t2, c2)})
                            if pair in fk_pairs:
                                score += 0.8
                            else:
                                # Penalize type mismatch on JOIN (e.g. INTEGER id = TEXT details!)
                                ty1 = col_types.get((t1, c1))
                                ty2 = col_types.get((t2, c2))
                                if ty1 in ("num", "str") and ty2 in ("num", "str") and ty1 != ty2:
                                    score -= 4.0

    # 3. Duplicate identical string literal across two DIFFERENT columns in AND (e.g. LName='Linda' AND Fname='Linda')
    str_eqs = _extract_string_eq_cols(tree)
    if len(str_eqs) >= 2:
        lit_to_cols = {}
        for tbl_a, cname, lval, _ in str_eqs:
            lit_to_cols.setdefault(lval.lower(), set()).add(cname.lower())
        for lv, cols_set in lit_to_cols.items():
            if len(cols_set) >= 2 and len(lv) >= 2:
                # Only penalize if inside a single Select (not INTERSECT/UNION across branches)
                if isinstance(tree, exp.Select):
                    score -= 4.5

    # 4. Probed-value consistency check (catches empty false passes like 'morning' when DB has 'Morning'!)
    if probed_values and str_eqs:
        for tbl_a, cname, lval, _ in str_eqs:
            tname = _resolve_table_for_col(tree, tbl_a, cname, schema)
            vals = probed_values.get((tname.lower() if tname else "", cname.lower()))
            if vals:
                str_vals = [v for v in vals if isinstance(v, str)]
                if str_vals:
                    if lval in str_vals:
                        score += 2.0
                    elif any(v.lower() == lval.lower() for v in str_vals):
                        score -= 3.5

    if isinstance(tree, exp.Select):
        # Penalize duplicate identical projections (e.g. SELECT T1.Name, T1.Name)
        proj_sqls = [e.sql(dialect="sqlite").lower() for e in tree.expressions]
        if len(proj_sqls) >= 2 and len(set(proj_sqls)) < len(proj_sqls):
            score -= 5.0
        has_distinct = bool(tree.args.get("distinct"))
        q_asks_distinct = bool(re.search(r"\b(distinct|unique|different)\b", q))
        if has_distinct and q_asks_distinct:
            score += 1.2
        elif has_distinct and not q_asks_distinct:
            n_joins = len(list(tree.find_all(exp.Join)))
            if n_joins == 0:
                score -= 0.8
        sql_low = sql.lower()
        if "is not null" in sql_low and not re.search(r"\b(not null|non-null|known|have a|with a)\b", q):
            score -= 0.6
        n_joins = len(list(tree.find_all(exp.Join)))
        score -= 0.15 * n_joins
        if obs.get("ordered") and tree.args.get("order"):
            score += 1.0
    return score


class Agent:
    def __init__(self, config):
        self.config = config or {}
        self.use_schema = self.config.get("use_schema", True)
        self.use_probe = self.config.get("use_probe", True)
        self.use_repairs = self.config.get("use_repairs", True)
        self.selection = self.config.get("selection", "semantic_consensus")
        self.always_check_hints = self.config.get("always_check_hints", True)

    def _probed_values(self, history):
        probed = {}
        for h in history:
            if h["tool"] == "execute" and h["observation"].get("ok"):
                m = re.match(r"^\s*SELECT\s+DISTINCT\s+([^\s,]+)\s+FROM\s+([^\s;]+)\s+LIMIT\s+30\s*$",
                             h["sql"], re.IGNORECASE)
                if m:
                    col = m.group(1).strip('"`[]').lower()
                    tbl = m.group(2).strip('"`[]').lower()
                    vals = [r[0] for r in (h["observation"].get("rows") or []) if r]
                    probed[(tbl, col)] = vals
        return probed

    def act(self, obs):
        history = obs["history"]
        original = obs["issue_sql"]
        question = obs["task"]["question"]
        example = obs["example"]
        ordered = obs.get("ordered", False)
        rem = obs["remaining"]

        # Step 1: Mandatory check of exact original draft
        if not history:
            return {"tool": "check", "sql": original}

        checks = [h for h in history if h["tool"] == "check"]
        executes = [h for h in history if h["tool"] == "execute"]
        hints_ev = [h for h in history if h["tool"] == "repair_hint"]
        schema_ev = [h for h in history if h["tool"] == "schema"]
        schema = schema_ev[0]["observation"] if schema_ev else None
        used_actions = {json.dumps({k: v for k, v in h.items() if k != "observation"}, sort_keys=True) for h in history}

        def is_unused(action):
            return json.dumps(action, sort_keys=True) not in used_actions

        # Step 2: Get repair_hint (always if always_check_hints, or if draft failed)
        draft_passed = bool(checks and checks[0]["observation"].get("matches_example"))
        if not hints_ev and rem > 0 and (self.always_check_hints or not draft_passed):
            return {"tool": "repair_hint"}

        raw_hints = hints_ev[0]["observation"] if hints_ev else []
        votes = Counter()
        ordered_hints = []
        for h in raw_hints:
            nh = normalize(h)
            if nh:
                votes[nh] += 1
                if nh not in ordered_hints:
                    ordered_hints.append(nh)
        # Sort hints by highest vote count first
        ordered_hints.sort(key=lambda s: -votes[s])

        seen_norm = {normalize(h["sql"]) for h in checks if normalize(h["sql"])}
        seen_raw = {h["sql"] for h in checks}

        # Step 3: Check all unique hints (highest-voted first)
        for hs in ordered_hints:
            if hs not in seen_norm and hs not in seen_raw and rem > 0:
                act = {"tool": "check", "sql": hs}
                if is_unused(act):
                    return act

        passed = [h for h in checks if h["observation"].get("matches_example")]

        # Step 4: If NO candidate passed yet, fetch schema (1 call) to unlock schema-aware repairs & probing
        if not passed and self.use_schema and not schema_ev and rem >= 2:
            act = {"tool": "schema"}
            if is_unused(act):
                return act

        # Step 5: If still no pass and empty/fewer rows with string literal, probe distinct column values (at most 1 call)
        probed = self._probed_values(history)
        if not passed and self.use_probe and rem >= 2 and not executes:
            # Pick best executable candidate with string literal equality and row_count < expected
            exp_rc = example.get("row_count", 0)
            for h in sorted(checks, key=lambda x: -votes.get(normalize(x["sql"]), 0)):
                fb = h["observation"]
                if fb.get("ok") and exp_rc > 0 and fb.get("row_count", 0) < exp_rc:
                    try:
                        tree = sqlglot.parse_one(h["sql"], read="sqlite")
                    except Exception:
                        continue
                    for tbl_a, cname, lval, _ in _extract_string_eq_cols(tree):
                        tname = _resolve_table_for_col(tree, tbl_a, cname, schema)
                        if tname and (tname.lower(), cname.lower()) not in probed:
                            probe_sql = f'SELECT DISTINCT "{cname}" FROM "{tname}" LIMIT 30'
                            act = {"tool": "execute", "sql": probe_sql}
                            if is_unused(act):
                                return act

        # Step 6: Feedback-driven AST repairs (prioritize highest-voted executable checks)
        if not passed and self.use_repairs and rem > 0:
            # Rank base queries: executable first, closer col_count/row_count, higher votes
            exp_cols = len(example.get("columns") or [])
            exp_rc = example.get("row_count", 0)
            ranked_checks = sorted(
                checks,
                key=lambda h: (
                    not h["observation"].get("ok"),
                    abs(len(h["observation"].get("columns") or []) - exp_cols),
                    -votes.get(normalize(h["sql"]), 0),
                    abs(h["observation"].get("row_count", 0) - exp_rc),
                ),
            )
            repair_scored = {}
            for src_rank, h in enumerate(ranked_checks):
                for r, prio in feedback_ast_repairs(
                    h["sql"], h["observation"], example, question, ordered, schema=schema, probed_values=probed
                ):
                    if r not in seen_norm and r not in seen_raw:
                        key_score = (prio, src_rank)
                        if r not in repair_scored or key_score < repair_scored[r]:
                            repair_scored[r] = key_score
            repair_queue = [r for r, _ in sorted(repair_scored.items(), key=lambda kv: kv[1])]
            for cand in repair_queue:
                act = {"tool": "check", "sql": cand}
                if is_unused(act):
                    return act

        # Step 7: Final selection among passing candidates (or fallback)
        if passed:
            draft_norm = normalize(original)
            if self.selection == "consensus":
                best = max(passed, key=lambda h: votes.get(normalize(h["sql"]), 0))
            else:
                best = max(
                    passed,
                    key=lambda h: semantic_score(
                        normalize(h["sql"]) or h["sql"],
                        obs,
                        votes,
                        is_draft=(normalize(h["sql"]) == draft_norm),
                        fb=h["observation"],
                        schema=schema,
                    ),
                )
            return {"tool": "submit", "sql": best["sql"]}

        # Fallback: best executable candidate (closest col count & row count, highest votes)
        executable = [h for h in checks if h["observation"].get("ok")]
        if executable:
            exp_cols = len(example.get("columns") or [])
            exp_rc = example.get("row_count", 0)
            best = min(
                executable,
                key=lambda h: (
                    abs(len(h["observation"].get("columns") or []) - exp_cols),
                    -votes.get(normalize(h["sql"]), 0),
                    abs(h["observation"].get("row_count", 0) - exp_rc),
                ),
            )
            return {"tool": "submit", "sql": best["sql"]}
        return {"tool": "submit", "sql": original}


def create_agent(checkpoint=None):
    config = json.loads(Path(checkpoint).read_text(encoding="utf-8-sig")) if checkpoint else {}
    return Agent(config)
