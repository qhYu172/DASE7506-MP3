"""Test v4 red-flag nonempty-false-pass catching + NO_PUB budget protection on validation."""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v1_ep3 = ROOT / "adapters" / "qwen3_06b_lora_r32_e3_ep3"
ad_v3_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v3_r32_e2_ep2"

cfg_v4 = {
    "use_schema": True, "use_probe": True, "use_repairs": True, "use_retrieve": False,
    "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
    "verify_only_empty": False, "verify_catch_nonempty_redflags": True,
    "verify_skip_strong_nonempty": True, "only_high_prio_ast_before_llm": True,
    "use_beam_diversity": True, "use_scratch_fallback": True,
    "probe_on_empty_pass": True, "dual_verify_scratch": False,
    "use_logprob_rerank": False, "max_llm_calls": 6, "max_new_tokens": 256,
    "max_ast_before_llm": 2, "empty_vote_weight": 0.8, "llm_verify_bonus": 6.5,
    "llm_repair_bonus": 1.5,
}

runs = [
    ("v4_lora_v1_ep3_redflag", {**cfg_v4, "use_scratch_fallback": False}, ad_v1_ep3),
    ("v4_lora_v3_ep2_redflag", cfg_v4, ad_v3_ep2),
    ("v4_lora_v3_ep2_redflag_lp", {**cfg_v4, "use_logprob_rerank": True, "logprob_weight": 6.0, "llm_verify_bonus": 5.0}, ad_v3_ep2),
    ("v4_lora_v3_ep2_redflag_hi_bonus", {**cfg_v4, "llm_verify_bonus": 13.0, "empty_vote_weight": 0.5}, ad_v3_ep2),
]

res = [run_variant(n, c, split="validation", workers=1, base_model=base_model, adapter_dir=ad, device="cuda") for n, c, ad in runs]
(OUT / "summary_v4_redflag.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("Done v4 redflag validation!")
