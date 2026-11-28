"""Collect on-policy train traces from Champion v4_lora_v3_ep2_redflag (for GroupKFold ML reranker training)
AND evaluate v4_lora_v3_ep2_redflag with SC-3 self-consistency on validation!
Strictly never touches test split.
"""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v3_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v3_r32_e2_ep2"

cfg_champ = {
    "use_schema": True, "use_probe": True, "use_table_sample_probe": False,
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

# 1. Test SC-3 self-consistency on our Champion v4 on validation (~6 min)
r_sc3 = run_variant(
    "v4_lora_v3_ep2_redflag_sc3",
    {**cfg_champ, "verify_sc_samples": 3, "llm_verify_bonus": 7.5},
    split="validation", workers=1, base_model=base_model, adapter_dir=ad_v3_ep2, device="cuda",
)

# 2. Collect on-policy train traces (480 tasks) for fitting our GroupKFold pairwise ML reranker (~12 min)
r_train = run_variant(
    "v4_lora_v3_ep2_redflag_train_pool",
    cfg_champ,
    split="train", workers=1, base_model=base_model, adapter_dir=ad_v3_ep2, device="cuda",
)

(OUT / "summary_reranker_prep.json").write_text(json.dumps([r_sc3, r_train], indent=2), encoding="utf-8")
print("Done reranker prep!", flush=True)
