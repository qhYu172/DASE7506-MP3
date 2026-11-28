"""Evaluate unpoisoned conditional log-probability reranking on validation."""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v2_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v2_r16_e2_ep2"

base_cfg = {
    "use_schema": True, "use_probe": True, "use_repairs": True, "use_retrieve": True,
    "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
    "verify_skip_strong_nonempty": True, "use_beam_diversity": True,
    "use_scratch_fallback": True, "probe_on_empty_pass": True,
    "max_llm_calls": 6, "max_new_tokens": 256, "max_ast_before_llm": 2,
    "empty_vote_weight": 1.0, "llm_verify_bonus": 5.0, "llm_repair_bonus": 1.5,
    "dual_verify_scratch": False, "use_logprob_rerank": True,
}

runs = [
    ("lp_v2_ep2_empty_w6", {**base_cfg, "verify_only_empty": True, "logprob_weight": 6.0}, ad_v2_ep2),
    ("lp_v2_ep2_all_w6", {**base_cfg, "verify_only_empty": False, "logprob_weight": 6.0}, ad_v2_ep2),
    ("lp_v2_ep2_empty_w12", {**base_cfg, "verify_only_empty": True, "logprob_weight": 12.0, "llm_verify_bonus": 3.5}, ad_v2_ep2),
]

res = []
for name, cfg, ad in runs:
    res.append(run_variant(name, cfg, split="validation", workers=1, base_model=base_model, adapter_dir=ad, device="cuda"))

(OUT / "summary_logprob_rerank.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("Done logprob rerank!")
