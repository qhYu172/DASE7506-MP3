"""Evaluate LoRA v3 (r=32, schema-shuffled 5-view + 2x hard recovery) on validation."""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v3_ep1 = ROOT / "adapters" / "qwen3_06b_lora_v3_r32_e2_ep1"
ad_v3_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v3_r32_e2_ep2"

cfg_lp = {
    "use_schema": True, "use_probe": True, "use_repairs": True, "use_retrieve": True,
    "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
    "verify_only_empty": True, "verify_skip_strong_nonempty": True,
    "use_beam_diversity": True, "use_scratch_fallback": True,
    "probe_on_empty_pass": True, "max_llm_calls": 6, "max_new_tokens": 256,
    "max_ast_before_llm": 2, "empty_vote_weight": 1.0, "llm_verify_bonus": 5.0,
    "llm_repair_bonus": 1.5, "dual_verify_scratch": False,
    "use_logprob_rerank": True, "logprob_weight": 6.0,
}

runs = [
    ("v3r32_ep1_lp_empty_w6", cfg_lp, ad_v3_ep1),
    ("v3r32_ep2_lp_empty_w6", cfg_lp, ad_v3_ep2),
    ("v3r32_ep2_lp_empty_w10", {**cfg_lp, "logprob_weight": 10.0, "llm_verify_bonus": 4.0}, ad_v3_ep2),
    ("v3r32_ep2_no_lp_empty", {**cfg_lp, "use_logprob_rerank": False, "llm_verify_bonus": 6.5}, ad_v3_ep2),
]

res = []
for name, cfg, ad in runs:
    if ad.exists():
        res.append(run_variant(name, cfg, split="validation", workers=1, base_model=base_model, adapter_dir=ad, device="cuda"))

(OUT / "summary_v3_r32_final.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("Done v3 r32 final validation!")
