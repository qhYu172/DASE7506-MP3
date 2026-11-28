"""Hybrid SQL Repair Agent: Schema-Aware CPU Harness + Selective Qwen/Qwen3-0.6B LoRA.
Strictly complies with DASE7506 MP3 rules:
- Uses only tool observations and optional checkpoint config; never accesses DB files or references.
- Offline safetensors-only loading with trust_remote_code=False; loads base + optional LoRA once.
- Enforces <= 6 LLM completions per task and <= 2048 new tokens per completion.
- Supports CPU-only ablation (use_llm=false) and selective LLM repair/verification via config JSON.
"""
import json
import os
import re
import threading
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp

from cpu_harness_v2 import (
    _extract_string_eq_cols,
    _resolve_table_for_col,
    feedback_ast_repairs,
    normalize,
    semantic_score,
)
from prompt_utils import SYSTEM_PROMPT, build_repair_prompt, extract_sql_from_response
from reranker import extract_candidate_features, score_with_weights

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE = {}
_LOG_LOCK = threading.Lock()


def _get_llm(base_dir, adapter_dir, device_pref="auto", cpu_threads=4):
    key = (str(base_dir), str(adapter_dir or ""), str(device_pref))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device_pref == "cuda" or (device_pref == "auto" and torch.cuda.is_available()):
            device = torch.device("cuda")
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            device = torch.device("cpu")
            torch.set_num_threads(int(cpu_threads))
            dtype = torch.float32

        tokenizer = AutoTokenizer.from_pretrained(
            str(base_dir),
            local_files_only=True,
            trust_remote_code=False,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            str(base_dir),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=dtype,
        )
        if adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        else:
            model = base
        model.to(device)
        model.eval()
        bundle = {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "base_dir": str(base_dir),
            "adapter_dir": str(adapter_dir or ""),
        }
        _MODEL_CACHE[key] = bundle
        return bundle


def _log_llm_call(record):
    log_path = os.environ.get("MP3_LLM_LOG")
    if not log_path:
        return
    with _LOG_LOCK:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class HybridAgent:
    def __init__(self, config):
        self.config = config or {}
        self.use_schema = self.config.get("use_schema", True)
        self.use_probe = self.config.get("use_probe", True)
        self.use_repairs = self.config.get("use_repairs", True)
        self.use_retrieve = self.config.get("use_retrieve", False)
        self.use_llm = self.config.get("use_llm", True)
        self.use_llm_verify = self.config.get("use_llm_verify", True)
        self.verify_only_risky = self.config.get("verify_only_risky", True)
        self.max_llm_calls = min(int(self.config.get("max_llm_calls", 4)), 6)
        self.max_new_tokens = min(int(self.config.get("max_new_tokens", 256)), 2048)
        self.max_ast_before_llm = int(self.config.get("max_ast_before_llm", 2))
        self.llm_verify_bonus = float(self.config.get("llm_verify_bonus", 6.0))
        self.llm_repair_bonus = float(self.config.get("llm_repair_bonus", 1.5))
        self.empty_vote_weight = float(self.config.get("empty_vote_weight", 1.2))
        self.verify_skip_strong_nonempty = bool(self.config.get("verify_skip_strong_nonempty", True))
        self.use_beam_diversity = bool(self.config.get("use_beam_diversity", True))
        self.use_scratch_fallback = bool(self.config.get("use_scratch_fallback", True))
        self.probe_on_empty_pass = bool(self.config.get("probe_on_empty_pass", True))
        self.enable_thinking = bool(self.config.get("enable_thinking", False))
        self.verify_only_empty = bool(self.config.get("verify_only_empty", False))
        self.verify_catch_nonempty_redflags = bool(self.config.get("verify_catch_nonempty_redflags", False))
        self.verify_when_draft_disagrees = bool(self.config.get("verify_when_draft_disagrees", False))
        self.only_high_prio_ast_before_llm = bool(self.config.get("only_high_prio_ast_before_llm", False))
        self.dual_verify_scratch = bool(self.config.get("dual_verify_scratch", False))
        self.scratch_verify_bonus = float(self.config.get("scratch_verify_bonus", 5.0))
        self.use_logprob_rerank = bool(self.config.get("use_logprob_rerank", False))
        self.logprob_weight = float(self.config.get("logprob_weight", 8.0))
        self.use_table_sample_probe = bool(self.config.get("use_table_sample_probe", False))
        self.verify_sc_samples = int(self.config.get("verify_sc_samples", 1))
        self.use_learned_reranker = bool(self.config.get("use_learned_reranker", False))
        self.reranker_blend = float(self.config.get("reranker_blend", 1.0))
        self.reranker_weights = None
        if self.use_learned_reranker:
            wp = Path(__file__).resolve().parent / self.config.get("reranker_weights_path", "reranker_weights.json")
            if wp.is_file():
                self.reranker_weights = json.loads(wp.read_text(encoding="utf-8-sig"))
        self.scratch_done = False
        self.llm_scratch_sql = None
        self.llm_verify_votes = Counter()

        # Per-task ephemeral state (fresh agent created per task)
        self.llm_calls = 0
        self.ast_attempts = 0
        self.llm_generated = []
        self.llm_verified_sql = None
        self.verify_done = False

    def _resolve_model_paths(self):
        base_dir = os.environ.get("MP3_BASE_MODEL") or self.config.get("base_model_dir")
        adapter_dir = os.environ.get("MP3_ADAPTER_DIR")
        if adapter_dir is None:
            adapter_dir = self.config.get("adapter_dir")
        if adapter_dir == "":
            adapter_dir = None
        return base_dir, adapter_dir

    def _generate_sql(self, task_id, prompt, mode, temperature=0.0):
        if not self.use_llm or self.llm_calls >= self.max_llm_calls:
            return None
        base_dir, adapter_dir = self._resolve_model_paths()
        if not base_dir or not Path(base_dir).exists():
            return None

        import torch
        device_pref = os.environ.get("MP3_DEVICE", self.config.get("device", "auto"))
        cpu_threads = int(os.environ.get("MP3_CPU_THREADS", self.config.get("cpu_threads", 4)))
        bundle = _get_llm(base_dir, adapter_dir, device_pref=device_pref, cpu_threads=cpu_threads)
        tok = bundle["tokenizer"]
        model = bundle["model"]
        device = bundle["device"]

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        chat_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking
        )
        inputs = tok(chat_text, return_tensors="pt", truncation=True, max_length=1536)
        in_len = int(inputs["input_ids"].shape[1])
        inputs = {k: v.to(device) for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": tok.eos_token_id,
        }
        if temperature > 0.0:
            torch.manual_seed(7506 + self.llm_calls)
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            gen_kwargs.update({"do_sample": False, "temperature": None, "top_p": None, "top_k": None})

        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        new_ids = out_ids[0][in_len:]
        out_len = int(new_ids.shape[0])
        gen_text = tok.decode(new_ids, skip_special_tokens=True)
        self.llm_calls += 1

        _log_llm_call({
            "task_id": task_id,
            "call_idx": self.llm_calls,
            "mode": mode,
            "temperature": temperature,
            "input_tokens": in_len,
            "output_tokens": out_len,
            "base_model": "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca",
            "adapter_dir": bundle["adapter_dir"],
            "prompt": prompt,
            "generated_text": gen_text,
        })
        return extract_sql_from_response(gen_text)

    def _score_candidates_logprob(self, task_id, prompt, sql_list):
        """Compute unpoisoned conditional mean log-prob log P(sql | prompt) for each candidate SQL.
        Runs 0 new tokens; counts conservatively within max_llm_calls budget (<= 6).
        """
        scores = {}
        if not self.use_llm or not sql_list:
            return scores
        base_dir, adapter_dir = self._resolve_model_paths()
        if not base_dir or not Path(base_dir).exists():
            return scores

        import torch
        import torch.nn.functional as F
        device_pref = os.environ.get("MP3_DEVICE", self.config.get("device", "auto"))
        cpu_threads = int(os.environ.get("MP3_CPU_THREADS", self.config.get("cpu_threads", 4)))
        bundle = _get_llm(base_dir, adapter_dir, device_pref=device_pref, cpu_threads=cpu_threads)
        tok = bundle["tokenizer"]
        model = bundle["model"]
        device = bundle["device"]

        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt_str = tok.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompt_ids = tok(prompt_str, add_special_tokens=False, truncation=True, max_length=1400)["input_ids"]
        p_len = len(prompt_ids)

        for sql in sql_list:
            if self.llm_calls >= self.max_llm_calls:
                break
            ans_str = f"```sql\n{sql}\n```"
            ans_ids = tok(ans_str, add_special_tokens=False)["input_ids"]
            if not ans_ids:
                continue
            full_ids = prompt_ids + ans_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(input_ids=inp).logits[0]  # [L, V]
            # Next-token log-probs for answer tokens [p_len .. L-1] predicted from [p_len-1 .. L-2]
            shift_logits = logits[p_len - 1 : len(full_ids) - 1].float()
            shift_labels = inp[0, p_len : len(full_ids)]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(1, shift_labels.unsqueeze(1)).squeeze(1)
            mean_lp = float(tok_lp.mean().item())
            scores[sql] = mean_lp
            self.llm_calls += 1
            _log_llm_call({
                "task_id": task_id,
                "call_idx": self.llm_calls,
                "mode": "logprob_score",
                "temperature": 0.0,
                "input_tokens": len(full_ids),
                "output_tokens": 0,
                "base_model": "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca",
                "adapter_dir": bundle["adapter_dir"],
                "prompt": f"[logprob_rerank len={p_len}]",
                "generated_text": f"{sql} | mean_logp={mean_lp:.4f}",
            })
        return scores

    def _probed_values(self, history):
        probed = {}
        for h in history:
            if h["tool"] == "execute" and h["observation"].get("ok"):
                m = re.match(
                    r"^\s*SELECT\s+DISTINCT\s+([^\s,]+)\s+FROM\s+([^\s;]+)\s+LIMIT\s+30\s*$",
                    h["sql"],
                    re.IGNORECASE,
                )
                if m:
                    col = m.group(1).strip('"`[]').lower()
                    tbl = m.group(2).strip('"`[]').lower()
                    vals = [r[0] for r in (h["observation"].get("rows") or []) if r]
                    probed[(tbl, col)] = vals
        return probed

    def _table_samples(self, history):
        samples = {}
        for h in history:
            if h["tool"] == "execute" and h["observation"].get("ok"):
                m = re.match(
                    r"^\s*SELECT\s+\*\s+FROM\s+([^\s;]+)\s+LIMIT\s+5\s*$",
                    h["sql"],
                    re.IGNORECASE,
                )
                if m:
                    tbl = m.group(1).strip('"`[]')
                    rows = h["observation"].get("rows") or []
                    cols = h["observation"].get("columns") or []
                    if rows and cols:
                        samples[tbl] = {"columns": cols, "rows": rows[:4]}
        return samples

    def _pick_sample_table(self, sql_list, schema, existing_samples):
        if not schema:
            return None
        valid = {t["name"].lower(): t["name"] for t in schema}
        seen_low = {k.lower() for k in existing_samples}
        for s in sql_list:
            try:
                tree = sqlglot.parse_one(s, read="sqlite")
                for tbl in tree.find_all(exp.Table):
                    if tbl.name and tbl.name.lower() in valid and tbl.name.lower() not in seen_low:
                        return valid[tbl.name.lower()]
            except Exception:
                continue
        return None

    def _build_attempts_list(self, checks, original, votes):
        draft_norm = normalize(original)
        llm_set = set(self.llm_generated)
        attempts = []
        for idx, h in enumerate(checks):
            ns = normalize(h["sql"])
            if idx == 0 or (draft_norm and ns == draft_norm):
                lbl = "draft"
            elif ns in llm_set:
                lbl = "llm_attempt"
            elif votes.get(ns, 0) > 0:
                lbl = f"hint_v{votes[ns]}"
            else:
                lbl = "ast_repair"
            attempts.append({"label": lbl, "sql": h["sql"], "fb": h["observation"]})
        return attempts

    def act(self, obs):
        history = obs["history"]
        original = obs["issue_sql"]
        task_id = obs["task"]["id"]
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
        retrieve_ev = [h for h in history if h["tool"] == "retrieve"]
        schema = schema_ev[0]["observation"] if schema_ev else None
        retrieved = retrieve_ev[0]["observation"] if retrieve_ev else None

        used_actions = {
            json.dumps({k: v for k, v in h.items() if k != "observation"}, sort_keys=True)
            for h in history
        }

        def is_unused(action):
            return json.dumps(action, sort_keys=True) not in used_actions

        # Step 2: Request repair_hint
        if not hints_ev and rem > 0:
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
        ordered_hints.sort(key=lambda s: -votes[s])

        seen_norm = {normalize(h["sql"]) for h in checks if normalize(h["sql"])}
        seen_raw = {h["sql"] for h in checks}

        # Step 3: Check top unique hints (up to 3 initially so >= 3 budget remains for schema + repair/LLM)
        for hs in ordered_hints[:3]:
            if hs not in seen_norm and hs not in seen_raw and rem > 0:
                act = {"tool": "check", "sql": hs}
                if is_unused(act):
                    return act

        passed = [h for h in checks if h["observation"].get("matches_example")]
        probed = self._probed_values(history)
        table_samples = self._table_samples(history)

        # Step 4: NO candidate passed yet -> Schema + Probe + High-Precision AST + Iterative LoRA LLM
        if not passed and rem > 0:
            # 4a. Load schema first (crucial for both AST and LLM)
            if self.use_schema and not schema_ev and rem >= 2:
                act = {"tool": "schema"}
                if is_unused(act):
                    return act

            # 4a-bis. Active table-row sampling (SELECT * FROM tbl LIMIT 5) to ground values & column semantics!
            if self.use_table_sample_probe and schema_ev and not table_samples and rem >= 3:
                cand_sqls = [h["sql"] for h in sorted(checks, key=lambda x: -votes.get(normalize(x["sql"]), 0))]
                st = self._pick_sample_table(cand_sqls, schema, table_samples)
                if st:
                    act = {"tool": "execute", "sql": f'SELECT * FROM "{st}" LIMIT 5'}
                    if is_unused(act):
                        return act

            # 4b. Value probing for string equality when empty/fewer rows (allow at rem >= 2, and up to 2 probes if needed!)
            if self.use_probe and len(executes) < 2 and rem >= 2:
                exp_rc = example.get("row_count", 0)
                for h in sorted(checks, key=lambda x: (-int(normalize(x["sql"]) in set(self.llm_generated)), -votes.get(normalize(x["sql"]), 0))):
                    fb = h["observation"]
                    if fb.get("ok") and (fb.get("row_count", 0) == 0 or (exp_rc > 0 and fb.get("row_count", 0) < exp_rc)):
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

            # 4c. High-precision deterministic AST repairs first (up to max_ast_before_llm calls)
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
            if self.use_repairs:
                for src_rank, h in enumerate(ranked_checks):
                    for r, prio in feedback_ast_repairs(
                        h["sql"], h["observation"], example, question, ordered, schema=schema, probed_values=probed
                    ):
                        if r not in seen_norm and r not in seen_raw:
                            key_score = (prio, src_rank)
                            if r not in repair_scored or key_score < repair_scored[r]:
                                repair_scored[r] = key_score
            repair_ranked = sorted(repair_scored.items(), key=lambda kv: kv[1])
            repair_queue = [r for r, _ in repair_ranked]
            best_repair_prio = repair_ranked[0][1][0] if repair_ranked else 999

            # Try high-precision AST repair before LLM if within allowance, OR anytime an ultra-high-precision fix (prio <= 13, e.g., exact col perm / col drop / DISTINCT / LOWER) appears on a new check!
            if self.only_high_prio_ast_before_llm:
                allow_ast_now = (
                    not self.use_llm
                    or (best_repair_prio <= 13 and (self.ast_attempts < self.max_ast_before_llm or self.llm_calls > 0))
                )
            else:
                allow_ast_now = (
                    not self.use_llm
                    or self.ast_attempts < self.max_ast_before_llm
                    or (best_repair_prio <= 13 and self.llm_calls > 0)
                )
            if repair_queue and allow_ast_now:
                # Keep at least 1 call for LLM if LLM enabled and not yet tried
                if not self.use_llm or rem >= 2 or self.llm_calls > 0:
                    for cand in repair_queue:
                        act = {"tool": "check", "sql": cand}
                        if is_unused(act):
                            self.ast_attempts += 1
                            return act

            # 4d. Optional retrieve before first LLM call (only if >= 2 calls remain)
            if self.use_llm and self.use_retrieve and not retrieve_ev and rem >= 2:
                q_str = (question + " " + original)[:1900]
                act = {"tool": "retrieve", "query": q_str}
                if is_unused(act):
                    return act

            # 4e. Iterative LLM Repair (sees ALL prior checks & exact feedback; uses anti-anchor scratch mode on retry!)
            if self.use_llm and rem >= 1 and self.llm_calls < self.max_llm_calls:
                attempts = self._build_attempts_list(checks, original, votes)
                use_scratch_now = (
                    self.use_scratch_fallback
                    and self.llm_calls >= 1
                    and not self.scratch_done
                )
                if use_scratch_now:
                    self.scratch_done = True
                    prompt = build_repair_prompt(
                        question, ordered, example, schema, [],
                        probed_values=probed if probed else None,
                        table_samples=table_samples if table_samples else None,
                        retrieved=retrieved, mode="scratch",
                    )
                    llm_sql = self._generate_sql(task_id, prompt, mode="scratch", temperature=0.0)
                else:
                    prompt = build_repair_prompt(
                        question, ordered, example, schema, attempts,
                        probed_values=probed if probed else None,
                        table_samples=table_samples if table_samples else None,
                        retrieved=retrieved, mode="repair",
                    )
                    temps = [0.0, 0.45, 0.65, 0.80, 0.90] if self.use_beam_diversity else [0.0, 0.45, 0.6]
                    temp = temps[min(self.llm_calls, len(temps) - 1)]
                    llm_sql = self._generate_sql(task_id, prompt, mode="repair", temperature=temp)
                if (not llm_sql or llm_sql in seen_norm) and self.llm_calls < self.max_llm_calls:
                    # If repair duplicated a failed SQL, immediately try anti-anchor scratch prompt or diverse sample!
                    if self.use_scratch_fallback and not self.scratch_done:
                        self.scratch_done = True
                        s_prompt = build_repair_prompt(
                            question, ordered, example, schema, [],
                            probed_values=probed if probed else None,
                            table_samples=table_samples if table_samples else None,
                            retrieved=retrieved, mode="scratch",
                        )
                        llm_sql = self._generate_sql(task_id, s_prompt, mode="scratch_retry", temperature=0.0)
                    else:
                        retry_t = min(0.85, max(0.6, 0.45 + 0.15 * self.llm_calls))
                        llm_sql = self._generate_sql(task_id, prompt, mode="repair_retry", temperature=retry_t)
                if llm_sql and llm_sql not in seen_norm and llm_sql not in seen_raw:
                    self.llm_generated.append(llm_sql)
                    act = {"tool": "check", "sql": llm_sql}
                    if is_unused(act):
                        return act

            # 4f. Remaining hint #4 or lower-priority AST repairs if budget remains
            for hs in ordered_hints[3:]:
                if hs not in seen_norm and hs not in seen_raw and rem > 0:
                    act = {"tool": "check", "sql": hs}
                    if is_unused(act):
                        return act
            for cand in repair_queue:
                act = {"tool": "check", "sql": cand}
                if is_unused(act):
                    return act

        # Step 5: At least one candidate passed -> Check if suspicious / ambiguous for LLM Verification!
        if passed and self.use_llm and self.use_llm_verify and not self.verify_done and rem >= 1:
            draft_norm = normalize(original)
            max_pass_votes = max(votes.get(normalize(h["sql"]), 0) for h in passed)
            has_empty = any(h["observation"].get("row_count", 0) == 0 for h in passed)
            multi_pass = len(passed) >= 2
            low_consensus = max_pass_votes <= 1
            missing_order = ordered and not any(
                "order by" in (h["sql"] or "").lower() for h in passed
            )
            # Detect semantic red flags even on single strong-vote non-empty passes!
            q_low = question.lower()
            red_flag = False
            draft_agreed = any(normalize(h["sql"]) == draft_norm for h in passed)
            if self.verify_when_draft_disagrees and not draft_agreed:
                red_flag = True
            elif self.verify_catch_nonempty_redflags and not draft_agreed:
                # Draft failed or disagreed with hints -> check for classic false-pass patterns!
                for h in passed:
                    sl = (h["sql"] or "").lower()
                    if "distinct" in sl and not re.search(r"\b(distinct|unique|different)\b", q_low):
                        red_flag = True
                    if re.search(r"order\s+by\s+[a-z0-9_.]*_id\b", sl) and re.search(r"\b(alphabet|name|address|title|date|time|age)\b", q_low):
                        red_flag = True
                    if "count(distinct" in sl and not re.search(r"\b(distinct|unique|different)\b", q_low):
                        red_flag = True
                    if "join" in sl and ("avg(" in sl or "sum(" in sl):
                        red_flag = True

            strong_clean_pass = (
                self.verify_skip_strong_nonempty
                and not has_empty
                and not missing_order
                and not red_flag
                and max_pass_votes >= 3
                and len(passed) == 1
            )
            if self.verify_only_empty:
                is_risky = has_empty or low_consensus or missing_order or red_flag
            else:
                is_risky = (has_empty or multi_pass or low_consensus or missing_order or red_flag) and not strong_clean_pass

            if (not self.verify_only_risky) or is_risky:
                # Ensure schema is loaded before probe/verify if budget allows
                if self.use_schema and not schema_ev and rem >= 2:
                    act = {"tool": "schema"}
                    if is_unused(act):
                        return act
                # Empty-result probe: run SELECT * FROM tbl LIMIT 5 (if enabled) and/or DISTINCT string probe BEFORE verify!
                if self.use_table_sample_probe and has_empty and schema_ev and not table_samples and rem >= 2:
                    st = self._pick_sample_table([h["sql"] for h in passed], schema, table_samples)
                    if st:
                        act = {"tool": "execute", "sql": f'SELECT * FROM "{st}" LIMIT 5'}
                        if is_unused(act):
                            return act
                if self.probe_on_empty_pass and has_empty and self.use_probe and len(executes) < 2 and rem >= 2 and schema_ev:
                    for h in passed:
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
                # If empty-result probe revealed an exact case mismatch (e.g. 'morning' vs 'Morning'), check case-corrected query immediately!
                if has_empty and probed and rem >= 1:
                    for h in passed:
                        for r, prio in feedback_ast_repairs(
                            h["sql"], h["observation"], example, question, ordered, schema=schema, probed_values=probed
                        ):
                            if prio <= 9 and r not in seen_norm and r not in seen_raw:
                                act = {"tool": "check", "sql": r}
                                if is_unused(act):
                                    return act
                if schema_ev or not self.use_schema:
                    # Dual-view verification: run unpoisoned from-scratch SQL FIRST on risky/empty passes (cannot be anchored by false-passing hints!), then verify!
                    if self.dual_verify_scratch and not self.scratch_done and self.llm_calls < self.max_llm_calls:
                        self.scratch_done = True
                        s_prompt = build_repair_prompt(
                            question, ordered, example, schema, [],
                            probed_values=probed if probed else None,
                            table_samples=table_samples if table_samples else None,
                            retrieved=retrieved, mode="scratch",
                        )
                        s_sql = self._generate_sql(task_id, s_prompt, mode="verify_scratch", temperature=0.0)
                        if s_sql:
                            self.llm_scratch_sql = s_sql
                            if s_sql not in seen_norm and s_sql not in seen_raw and rem >= 1:
                                self.llm_generated.append(s_sql)
                                act = {"tool": "check", "sql": s_sql}
                                if is_unused(act):
                                    return act
                    self.verify_done = True
                    attempts = self._build_attempts_list(checks, original, votes)
                    prompt = build_repair_prompt(
                        question, ordered, example, schema, attempts,
                        probed_values=probed if probed else None,
                        table_samples=table_samples if table_samples else None,
                        retrieved=retrieved, mode="verify",
                    )
                    # Optional multi-sample self-consistency in verify mode (for empty / red_flag passes!)
                    n_sc = self.verify_sc_samples if (has_empty or red_flag) else 1
                    sc_temps = [0.0, 0.35, 0.55][: max(1, n_sc)]
                    for ti, tv in enumerate(sc_temps):
                        if self.llm_calls >= self.max_llm_calls:
                            break
                        cand_v = self._generate_sql(task_id, prompt, mode="verify" if ti == 0 else f"verify_sc{ti}", temperature=tv)
                        if cand_v:
                            self.llm_verify_votes[cand_v] += 1
                    if self.llm_verify_votes:
                        v_sql = self.llm_verify_votes.most_common(1)[0][0]
                        self.llm_verified_sql = v_sql
                        if v_sql not in seen_norm and v_sql not in seen_raw and rem >= 1:
                            self.llm_generated.append(v_sql)
                            act = {"tool": "check", "sql": v_sql}
                            if is_unused(act):
                                return act

        # Step 6: Final selection among passing candidates
        if passed:
            draft_norm = normalize(original)
            llm_set = set(self.llm_generated)

            # Optional unpoisoned log-prob discriminative reranking when >= 2 distinct passing candidates compete!
            lp_scores = {}
            if self.use_logprob_rerank and self.use_llm and len(passed) >= 2 and self.llm_calls < self.max_llm_calls:
                uniq_pass_sqls = []
                for h in passed:
                    ns = normalize(h["sql"]) or h["sql"]
                    if ns not in uniq_pass_sqls:
                        uniq_pass_sqls.append(ns)
                if len(uniq_pass_sqls) >= 2 and schema is not None:
                    avail = self.max_llm_calls - self.llm_calls
                    to_score = uniq_pass_sqls[: min(3, avail)]
                    s_prompt = build_repair_prompt(
                        question, ordered, example, schema, [],
                        probed_values=probed if probed else None,
                        table_samples=table_samples if table_samples else None,
                        retrieved=retrieved, mode="scratch",
                    )
                    lp_scores = self._score_candidates_logprob(task_id, s_prompt, to_score)

            def _count_joins_safe(s):
                try:
                    return len(list(sqlglot.parse_one(s, read="sqlite").find_all(exp.Join)))
                except Exception:
                    return 0

            pass_norms = [normalize(h["sql"]) or h["sql"] for h in passed]
            min_joins_pool = min(_count_joins_safe(s) for s in pass_norms)
            min_len_pool = min(len(s) for s in pass_norms)

            def rank_passing(h):
                ns = normalize(h["sql"]) or h["sql"]
                if self.reranker_weights is not None:
                    tot_sc = max(1, sum(self.llm_verify_votes.values())) if self.llm_verify_votes else 0
                    if tot_sc > 0:
                        v_frac = self.llm_verify_votes.get(ns, 0) / float(tot_sc)
                    elif self.llm_verified_sql and ns == self.llm_verified_sql:
                        v_frac = 1.0
                    else:
                        v_frac = 0.0
                    fv = extract_candidate_features(
                        ns, obs, votes, is_draft=(ns == draft_norm), fb=h["observation"],
                        schema=schema, probed_values=probed,
                        llm_verify_frac=v_frac, is_llm_gen=(ns in llm_set),
                        min_joins_in_pool=min_joins_pool, min_len_in_pool=min_len_pool,
                    )
                    ml_sc = score_with_weights(fv, self.reranker_weights)
                    if self.reranker_blend >= 0.999:
                        return ml_sc
                else:
                    ml_sc = 0.0

                sc = semantic_score(
                    ns, obs, votes, is_draft=(ns == draft_norm), fb=h["observation"], schema=schema, probed_values=probed
                )
                # Dampen static hint vote weight on empty results (where ~50% are shared false passes)
                if h["observation"].get("row_count", 0) == 0:
                    sc -= (3.0 - self.empty_vote_weight) * votes.get(ns, 0)
                if self.llm_verify_votes:
                    tot_sc = max(1, sum(self.llm_verify_votes.values()))
                    sc += self.llm_verify_bonus * (self.llm_verify_votes.get(ns, 0) / tot_sc)
                elif self.llm_verified_sql and ns == self.llm_verified_sql:
                    sc += self.llm_verify_bonus
                if self.llm_scratch_sql and ns == self.llm_scratch_sql:
                    sc += self.scratch_verify_bonus
                if ns in llm_set and ns != self.llm_verified_sql and ns != self.llm_scratch_sql:
                    sc += self.llm_repair_bonus
                if ns in lp_scores:
                    sc += self.logprob_weight * lp_scores[ns]
                if self.reranker_weights is not None:
                    return self.reranker_blend * ml_sc + (1.0 - self.reranker_blend) * (sc / 10.0)
                return sc

            best = max(passed, key=rank_passing)
            return {"tool": "submit", "sql": best["sql"]}

        # Step 7: Fallback if nothing passed public example
        executable = [h for h in checks if h["observation"].get("ok")]
        if executable:
            exp_cols = len(example.get("columns") or [])
            exp_rc = example.get("row_count", 0)
            llm_set = set(self.llm_generated)
            best = min(
                executable,
                key=lambda h: (
                    abs(len(h["observation"].get("columns") or []) - exp_cols),
                    0 if normalize(h["sql"]) in llm_set else 1,
                    -votes.get(normalize(h["sql"]), 0),
                    abs(h["observation"].get("row_count", 0) - exp_rc),
                ),
            )
            return {"tool": "submit", "sql": best["sql"]}
        return {"tool": "submit", "sql": original}


def create_agent(checkpoint=None):
    config = json.loads(Path(checkpoint).read_text(encoding="utf-8-sig")) if checkpoint else {}
    return HybridAgent(config)
