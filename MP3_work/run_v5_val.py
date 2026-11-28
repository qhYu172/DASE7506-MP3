"""Evaluate HybridAgent v5 (table-row probing + SFT v4 vs SFT+DPO v4 + SC-3 + logprob) on validation."""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_sft4 = ROOT / "adapters" / "qwen3_06b_lora_v4_sft_r32_e2_ep2"
ad_dpo4 = ROOT / "adapters" / "qwen3_06b_lora_v4_dpo_r32"

cfg_v5 = {
    "use_schema": True, "use_probe": True, "use_table_sample_probe": True,
    "use_repairs": True, "use_retrieve": False,
    "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
    "verify_only_empty": False, "verify_catch_nonempty_redflags": True,
    "verify_skip_strong_nonempty": True, "only_high_prio_ast_before_llm": True,
    "use_beam_diversity": True, "use_scratch_fallback": True,
    "probe_on_empty_pass": True, "dual_verify_scratch": False,
    "use_logprob_rerank": False, "verify_sc_samples": 1,
    "max_llm_calls": 6, "max_new_tokens": 256, "max_ast_before_llm": 2,
    "empty_vote_weight": 0.8, "llm_verify_bonus": 6.5, "llm_repair_bonus": 1.5,
}

runs = [
    ("v5_sft4_ep2_redflag", cfg_v5, ad_sft4),
    ("v5_dpo4_redflag", cfg_v5, ad_dpo4),
    ("v5_dpo4_redflag_sc3", {**cfg_v5, "verify_sc_samples": 3, "llm_verify_bonus": 7.5}, ad_dpo4),
    ("v5_dpo4_redflag_lp", {**cfg_v5, "use_logprob_rerank": True, "logprob_weight": 6.0, "llm_verify_bonus": 5.5}, ad_dpo4),
]

res = []
for name, cfg, ad in runs:
    if ad.exists():
        res.append(run_variant(name, cfg, split="validation", workers=1, base_model=base_model, adapter_dir=ad, device="cuda"))

(OUT / "summary_v5_dpo.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("Done v5 DPO validation!")
