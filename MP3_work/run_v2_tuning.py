"""Controlled validation experiments for HybridAgent v2 features on Qwen3-0.6B LoRA ep3."""
import json
from pathlib import Path
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_ep3 = ROOT / "adapters" / "qwen3_06b_lora_r32_e3_ep3"

configs = [
    ("v2_ep3_repair_retrieve", {
        "use_llm": True, "use_llm_verify": False, "use_retrieve": True,
        "use_repairs": True, "use_probe": True, "max_llm_calls": 5, "max_ast_before_llm": 2,
    }),
    ("v2_ep3_smart_verify_noret", {
        "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
        "verify_skip_strong_nonempty": True, "use_retrieve": False,
        "use_repairs": True, "use_probe": True, "max_llm_calls": 5,
        "empty_vote_weight": 1.0, "llm_verify_bonus": 6.5,
    }),
    ("v2_ep3_smart_verify_retrieve", {
        "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
        "verify_skip_strong_nonempty": True, "use_retrieve": True,
        "use_repairs": True, "use_probe": True, "max_llm_calls": 5,
        "empty_vote_weight": 1.0, "llm_verify_bonus": 6.5,
    }),
    ("v2_ep3_strong_verify_allrisky", {
        "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
        "verify_skip_strong_nonempty": True, "use_retrieve": True,
        "use_repairs": True, "use_probe": True, "max_llm_calls": 6,
        "empty_vote_weight": 0.8, "llm_verify_bonus": 8.0, "max_ast_before_llm": 1,
    }),
]

results = []
for name, cfg in configs:
    results.append(run_variant(name, cfg, split="validation", workers=1, base_model=base_model, adapter_dir=ad_ep3, device="cuda"))

out_path = OUT / "summary_v2_tuning.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("Saved:", out_path)
