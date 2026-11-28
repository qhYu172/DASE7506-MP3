"""Test Dual-View (unpoisoned scratch + verify) self-consistency on validation."""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v2_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v2_r16_e2_ep2"

base_cfg = {
    "use_schema": True, "use_probe": True, "use_repairs": True, "use_retrieve": True,
    "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
    "verify_skip_strong_nonempty": True, "use_beam_diversity": True,
    "use_scratch_fallback": True, "probe_on_empty_pass": True,
    "max_llm_calls": 5, "max_new_tokens": 256, "max_ast_before_llm": 2,
    "empty_vote_weight": 1.0, "llm_verify_bonus": 5.5, "scratch_verify_bonus": 4.5,
    "llm_repair_bonus": 1.5, "dual_verify_scratch": True,
}

runs = [
    ("dual_v2_ep2_empty_risky", {**base_cfg, "verify_only_empty": True}, ad_v2_ep2),
    ("dual_v2_ep2_all_risky", {**base_cfg, "verify_only_empty": False}, ad_v2_ep2),
]

res = []
for name, cfg, ad in runs:
    res.append(run_variant(name, cfg, split="validation", workers=1, base_model=base_model, adapter_dir=ad, device="cuda"))

(OUT / "summary_dual_verify.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("Done dual verify!")
