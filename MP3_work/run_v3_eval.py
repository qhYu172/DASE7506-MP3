"""Evaluate HybridAgent v3 (FK-sanity, SetOperation probing, empty-pass probing, anti-anchor scratch)
across CPU-only, LoRA v1 (ep2/ep3), and regularized 5-view LoRA v2 (ep1/ep2) on VALIDATION only.
"""
import json
from pathlib import Path
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v1_ep2 = ROOT / "adapters" / "qwen3_06b_lora_r32_e3_ep2"
ad_v1_ep3 = ROOT / "adapters" / "qwen3_06b_lora_r32_e3_ep3"
ad_v2_ep1 = ROOT / "adapters" / "qwen3_06b_lora_v2_r16_e2_ep1"
ad_v2_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v2_r16_e2_ep2"

v3_base_cfg = {
    "use_schema": True,
    "use_probe": True,
    "use_repairs": True,
    "use_retrieve": True,
    "use_llm": True,
    "use_llm_verify": True,
    "verify_only_risky": True,
    "verify_skip_strong_nonempty": True,
    "use_beam_diversity": True,
    "use_scratch_fallback": True,
    "probe_on_empty_pass": True,
    "max_llm_calls": 5,
    "max_new_tokens": 256,
    "max_ast_before_llm": 2,
    "empty_vote_weight": 1.0,
    "llm_verify_bonus": 6.5,
    "llm_repair_bonus": 1.5,
}

runs = [
    ("v3_cpu_only", {**v3_base_cfg, "use_llm": False, "use_llm_verify": False, "use_retrieve": False}, None, 4, "cpu"),
    ("v3_lora_v1_ep2", {**v3_base_cfg, "use_scratch_fallback": False}, ad_v1_ep2, 1, "cuda"),
    ("v3_lora_v1_ep3", {**v3_base_cfg, "use_scratch_fallback": False}, ad_v1_ep3, 1, "cuda"),
    ("v3_lora_v2_ep1", v3_base_cfg, ad_v2_ep1, 1, "cuda"),
    ("v3_lora_v2_ep2", v3_base_cfg, ad_v2_ep2, 1, "cuda"),
    ("v3_lora_v2_ep2_high_verify", {**v3_base_cfg, "empty_vote_weight": 0.7, "llm_verify_bonus": 7.5}, ad_v2_ep2, 1, "cuda"),
]

results = []
for name, cfg, ad, workers, dev in runs:
    if ad is not None and not ad.exists():
        print(f"Skipping {name}: missing {ad}")
        continue
    results.append(run_variant(name, cfg, split="validation", workers=workers, base_model=base_model if ad else None, adapter_dir=ad, device=dev))

out_path = OUT / "summary_v3_eval.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("Saved:", out_path)
