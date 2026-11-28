"""Fit an L2-regularized Pairwise Logistic Candidate Reranker STRICTLY on TRAIN split
using 5-fold GroupKFold(db_id) cross-validation to guarantee unseen-schema generalization.
Outputs tiny submission/reranker_weights.json (< 2 KB, zero external runtime dependencies).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import sqlglot
from sqlglot import exp
import torch

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "official" / "MP3_SQL_student_package"
SUB = ROOT / "submission"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(SUB))

from mp3_sql.common import load_bank, result_fingerprint
from mp3_sql.score import load_cases
from diagnose_coverage import fast_execute_sql
from cpu_harness_v2 import normalize
from reranker import FEATURE_NAMES, extract_candidate_features


def build_candidate_pools(split, pred_path, llm_log_path=None):
    rows, manifest, folder = load_bank(split)
    cases, case_root = load_cases(split, folder)
    row_map = {r["id"]: r for r in rows}
    preds = json.loads(Path(pred_path).read_text(encoding="utf-8"))["predictions"]

    # Map LLM verify & generated SQLs per task from LLM audit log if present
    llm_ver_by_tid = defaultdict(Counter)
    llm_gen_by_tid = defaultdict(set)
    if llm_log_path and Path(llm_log_path).exists():
        from prompt_utils import extract_sql_from_response
        for line in Path(llm_log_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sql = extract_sql_from_response(r.get("generated_text", ""))
            if not sql:
                continue
            tid = r["task_id"]
            llm_gen_by_tid[tid].add(sql)
            if r.get("mode", "").startswith("verify"):
                llm_ver_by_tid[tid][sql] += 1

    cache = {}
    tasks_data = []

    for pred in preds:
        tid = pred["id"]
        row = row_map[tid]
        schema = manifest["databases"][row["db_id"]]["schema"]
        tables = [t["name"] for t in schema]
        trace = pred["trace"]

        checks = [e for e in trace if e.get("tool") == "check"]
        passed = [e for e in checks if e["observation"].get("matches_example")]
        if not passed:
            continue

        hints_ev = [e for e in trace if e.get("tool") == "repair_hint"]
        raw_hints = hints_ev[0]["observation"] if hints_ev else []
        votes = Counter()
        for h in raw_hints:
            nh = normalize(h)
            if nh:
                votes[nh] += 1

        # Reconstruct probed_values from trace
        import re
        probed = {}
        for h in trace:
            if h.get("tool") == "execute" and h["observation"].get("ok"):
                m = re.match(r"^\s*SELECT\s+DISTINCT\s+([^\s,]+)\s+FROM\s+([^\s;]+)\s+LIMIT\s+30\s*$", h["sql"], re.IGNORECASE)
                if m:
                    probed[(m.group(2).strip('"`[]').lower(), m.group(1).strip('"`[]').lower())] = [
                        r[0] for r in (h["observation"].get("rows") or []) if r
                    ]

        # Deduplicate passing candidates by normalized SQL
        uniq_passed = {}
        for h in passed:
            ns = normalize(h["sql"]) or h["sql"]
            if ns not in uniq_passed:
                uniq_passed[ns] = h

        # Compute min joins & min len across passing pool
        def _count_joins(s):
            try:
                return len(list(sqlglot.parse_one(s, read="sqlite").find_all(exp.Join)))
            except Exception:
                return 0

        min_joins = min(_count_joins(s) for s in uniq_passed)
        min_len = min(len(s) for s in uniq_passed)
        draft_norm = normalize(row["issue_sql"])
        ver_cnts = llm_ver_by_tid[tid]
        tot_ver = sum(ver_cnts.values())
        gen_set = llm_gen_by_tid[tid]

        obs = {
            "task": {"id": tid, "question": row["question"]},
            "ordered": row["ordered"],
            "example": row["example"],
        }

        cands = []
        for ns, h in uniq_passed.items():
            # Ground-truth 3-instance evaluation
            all3 = True
            for case in cases["tasks"][tid]:
                key = (case["database_sha256"], h["sql"])
                res = cache.get(key)
                if res is None:
                    res = fast_execute_sql(case_root / case["path"], h["sql"], tables)
                    cache[key] = res
                if not (res["ok"] and result_fingerprint(res, row["ordered"]) == case["expected"]):
                    all3 = False
                    break
            v_frac = (ver_cnts.get(ns, 0) / float(tot_ver)) if tot_ver > 0 else 0.0
            fv = extract_candidate_features(
                ns, obs, votes, is_draft=(ns == draft_norm), fb=h["observation"],
                schema=schema, probed_values=probed,
                llm_verify_frac=v_frac, is_llm_gen=(ns in gen_set),
                min_joins_in_pool=min_joins, min_len_in_pool=min_len,
            )
            cands.append({"sql": h["sql"], "ns": ns, "all3": all3, "feats": fv})

        tasks_data.append({"id": tid, "db_id": row["db_id"], "cands": cands})
    return tasks_data


def fit_pairwise_logreg(train_tasks, l2_reg=1.0, steps=400, lr=0.05):
    diffs = []
    for t in train_tasks:
        pos = [c for c in t["cands"] if c["all3"]]
        neg = [c for c in t["cands"] if not c["all3"]]
        if not pos or not neg:
            continue
        for p in pos:
            for n in neg:
                diffs.append([a - b for a, b in zip(p["feats"], n["feats"])])
    if not diffs:
        return [0.0] * len(FEATURE_NAMES)
    X = torch.tensor(diffs, dtype=torch.float32)  # [M, D]
    w = torch.zeros(X.shape[1], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ w
        loss = torch.nn.functional.softplus(-logits).mean() + 0.5 * l2_reg * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return [round(float(v), 5) for v in w.detach().tolist()]


def eval_weights(tasks, weights):
    correct = 0
    ambig_total = 0
    ambig_correct = 0
    for t in tasks:
        has_pos = any(c["all3"] for c in t["cands"])
        has_neg = any(not c["all3"] for c in t["cands"])
        best = max(t["cands"], key=lambda c: sum(wi * xi for wi, xi in zip(weights, c["feats"])))
        if best["all3"]:
            correct += 1
        if has_pos and has_neg:
            ambig_total += 1
            if best["all3"]:
                ambig_correct += 1
    return correct, ambig_correct, ambig_total


def main():
    abl = ROOT / "outputs" / "ablations"
    train_tasks = build_candidate_pools(
        "train",
        abl / "v4_lora_v3_ep2_redflag_train_pool_train.json",
        abl / "v4_lora_v3_ep2_redflag_train_pool_train_llm.jsonl",
    )
    val_tasks = build_candidate_pools(
        "validation",
        abl / "v4_lora_v3_ep2_redflag_validation.json",
        abl / "v4_lora_v3_ep2_redflag_validation_llm.jsonl",
    )

    n_ambig_tr = sum(1 for t in train_tasks if any(c["all3"] for c in t["cands"]) and any(not c["all3"] for c in t["cands"]))
    n_ambig_va = sum(1 for t in val_tasks if any(c["all3"] for c in t["cands"]) and any(not c["all3"] for c in t["cands"]))
    print(f"Train pools: {len(train_tasks)} (mixed-label ambiguous={n_ambig_tr})")
    print(f"Val pools  : {len(val_tasks)} (mixed-label ambiguous={n_ambig_va})")

    # 5-fold GroupKFold by db_id strictly on TRAIN!
    dbs = sorted({t["db_id"] for t in train_tasks})
    db_fold = {db: i % 5 for i, db in enumerate(dbs)}

    best_reg, best_cv = None, -1
    for reg in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        oof_corr, oof_amb_c, oof_amb_t = 0, 0, 0
        for f in range(5):
            tr_f = [t for t in train_tasks if db_fold[t["db_id"]] != f]
            va_f = [t for t in train_tasks if db_fold[t["db_id"]] == f]
            w_f = fit_pairwise_logreg(tr_f, l2_reg=reg)
            c, ac, at = eval_weights(va_f, w_f)
            oof_corr += c
            oof_amb_c += ac
            oof_amb_t += at
        print(f"  L2={reg:5.2f} -> Train 5-fold GroupKFold OOF: {oof_corr}/{len(train_tasks)} (ambig {oof_amb_c}/{oof_amb_t})")
        if oof_corr > best_cv:
            best_cv = oof_corr
            best_reg = reg

    print(f"\nSelected L2={best_reg} via Train GroupKFold OOF ({best_cv}/{len(train_tasks)})")
    final_w = fit_pairwise_logreg(train_tasks, l2_reg=best_reg)
    val_c, val_ac, val_at = eval_weights(val_tasks, final_w)
    print(f"Held-out Validation (offline pool replay): {val_c}/120 (ambig {val_ac}/{val_at})")
    print("\nLearned weights:")
    for name, val in zip(FEATURE_NAMES, final_w):
        print(f"  {name:32s}: {val:+.4f}")

    # Also fit an UNBIASED structural+hint reranker strictly on cpu_v2_train (zero in-sample LoRA bias!)
    cpu_tr_tasks = build_candidate_pools("train", ROOT / "outputs" / "cpu_v2_train.json", None)
    print(f"\n=== UNBIASED CPU_V2_TRAIN POOLS: {len(cpu_tr_tasks)} ===")
    dbs_c = sorted({t["db_id"] for t in cpu_tr_tasks})
    db_fold_c = {db: i % 5 for i, db in enumerate(dbs_c)}
    best_reg_c, best_cv_c = None, -1
    for reg in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        oof_corr, oof_ac, oof_at = 0, 0, 0
        for f in range(5):
            tr_f = [t for t in cpu_tr_tasks if db_fold_c[t["db_id"]] != f]
            va_f = [t for t in cpu_tr_tasks if db_fold_c[t["db_id"]] == f]
            w_f = fit_pairwise_logreg(tr_f, l2_reg=reg)
            c, ac, at = eval_weights(va_f, w_f)
            oof_corr += c; oof_ac += ac; oof_at += at
        print(f"  [Unbiased] L2={reg:5.2f} -> Train 5-fold GroupKFold OOF: {oof_corr}/{len(cpu_tr_tasks)} (ambig {oof_ac}/{oof_at})")
        if oof_corr > best_cv_c:
            best_cv_c = oof_corr; best_reg_c = reg
    unbiased_w = fit_pairwise_logreg(cpu_tr_tasks, l2_reg=best_reg_c)
    print(f"Selected Unbiased L2={best_reg_c} (OOF {best_cv_c}/{len(cpu_tr_tasks)})")
    # Evaluate unbiased structural reranker + clean calibrated LLM verify weight on held-out val pool
    idx_ver = FEATURE_NAMES.index("is_llm_verified_frac")
    idx_emp_ver = FEATURE_NAMES.index("empty_x_is_llm_verified_frac")
    idx_gen = FEATURE_NAMES.index("is_llm_generated")
    for w_ver in (0.0, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0):
        tw = list(unbiased_w)
        tw[idx_ver] = w_ver
        tw[idx_emp_ver] = 0.5 * w_ver
        tw[idx_gen] = 0.25 * w_ver
        vc, vac, vat = eval_weights(val_tasks, tw)
        print(f"  [Unbiased + w_ver={w_ver:.1f}] Held-out Val pool: {vc}/120 (ambig {vac}/{vat})")

    out_unb = {
        "method": "unbiased_cpu_train_pairwise_logreg_plus_llm_ver",
        "l2_reg": best_reg_c,
        "train_oof_correct": best_cv_c,
        "feature_names": FEATURE_NAMES,
        "weights": unbiased_w,
    }
    (SUB / "reranker_unbiased.json").write_text(json.dumps(out_unb, indent=2), encoding="utf-8")

    out_w = {
        "method": "pairwise_l2_logreg_groupkfold_train_only",
        "l2_reg": best_reg,
        "train_oof_correct": best_cv,
        "feature_names": FEATURE_NAMES,
        "weights": final_w,
    }
    w_path = SUB / "reranker_weights.json"
    w_path.write_text(json.dumps(out_w, indent=2), encoding="utf-8")
    print(f"Saved weights -> {w_path} & {SUB / 'reranker_unbiased.json'}")


if __name__ == "__main__":
    main()
