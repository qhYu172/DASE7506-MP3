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
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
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

        # Step 4: NO candidate passed yet -> Schema + Probe + High-Precision AST + Iterative LoRA LLM
        if not passed and rem > 0:
            # 4a. Load schema first (crucial for both AST and LLM)
            if self.use_schema and not schema_ev and rem >= 2:
                act = {"tool": "schema"}
                if is_unused(act):
                    return act

            # 4b. Value probing for string equality when empty/fewer rows (at most 1 execute)
            if self.use_probe and not executes and rem >= 3:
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

            # 4e. Iterative LLM Repair (sees ALL prior checks & exact feedback!)
            if self.use_llm and rem >= 1 and self.llm_calls < self.max_llm_calls:
                attempts = self._build_attempts_list(checks, original, votes)
                prompt = build_repair_prompt(
                    question, ordered, example, schema, attempts,
                    probed_values=probed if probed else None,
                    retrieved=retrieved, mode="repair",
                )
                # Greedy on first LLM call, progressive diversity on subsequent retries
                temps = [0.0, 0.35, 0.55, 0.75, 0.85] if self.use_beam_diversity else [0.0, 0.45, 0.6]
                temp = temps[min(self.llm_calls, len(temps) - 1)]
                llm_sql = self._generate_sql(task_id, prompt, mode="repair", temperature=temp)
                if (not llm_sql or llm_sql in seen_norm) and self.llm_calls < self.max_llm_calls:
                    retry_t = min(0.85, max(0.55, temp + 0.2))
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
            # Skip verify if a single non-empty candidate already has strong (>=3) 8B consensus!
            strong_clean_pass = (
                self.verify_skip_strong_nonempty
                and not has_empty
                and not missing_order
                and max_pass_votes >= 3
                and len(passed) == 1
            )
            is_risky = (has_empty or multi_pass or low_consensus or missing_order) and not strong_clean_pass

            if (not self.verify_only_risky) or is_risky:
                # Ensure schema is loaded before verify if budget allows
                if self.use_schema and not schema_ev and rem >= 2:
                    act = {"tool": "schema"}
                    if is_unused(act):
                        return act
                if schema_ev or not self.use_schema:
                    self.verify_done = True
                    attempts = self._build_attempts_list(checks, original, votes)
                    prompt = build_repair_prompt(
                        question, ordered, example, schema, attempts,
                        probed_values=probed if probed else None,
                        retrieved=retrieved, mode="verify",
                    )
                    v_sql = self._generate_sql(task_id, prompt, mode="verify", temperature=0.0)
                    if v_sql:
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

            def rank_passing(h):
                ns = normalize(h["sql"]) or h["sql"]
                sc = semantic_score(
                    ns, obs, votes, is_draft=(ns == draft_norm), fb=h["observation"], schema=schema
                )
                # Dampen static hint vote weight on empty results (where ~50% are shared false passes)
                if h["observation"].get("row_count", 0) == 0:
                    sc -= (3.0 - self.empty_vote_weight) * votes.get(ns, 0)
                if self.llm_verified_sql and ns == self.llm_verified_sql:
                    sc += self.llm_verify_bonus
                elif ns in llm_set:
                    sc += self.llm_repair_bonus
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
