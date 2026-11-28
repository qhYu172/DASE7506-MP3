"""Quick probe of Qwen3-0.6B native thinking mode + v3 fixed FK guardrail on validation."""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v2_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v2_r16_e2_ep2"
ad_v1_ep3 = ROOT / "adapters" / "qwen3_06b_lora_r32_e3_ep3"

v3_cfg = {
    "use_schema": True, "use_probe": True, "use_repairs": True, "use_retrieve": True,
    "use_llm": True, "use_llm_verify": True, "verify_only_risky": True,
    "verify_skip_strong_nonempty": True, "use_beam_diversity": True,
    "use_scratch_fallback": True, "probe_on_empty_pass": True,
    "max_llm_calls": 5, "max_new_tokens": 256, "max_ast_before_llm": 2,
    "empty_vote_weight": 1.0, "llm_verify_bonus": 6.5, "llm_repair_bonus": 1.5,
}

runs = [
    ("probe_base_thinking_repair", {
        **v3_cfg, "use_llm_verify": False, "enable_thinking": True, "max_new_tokens": 1024, "max_llm_calls": 3,
    }, None),
    ("probe_v3fix_v2_ep2", v3_cfg, ad_v2_ep2),
    ("probe_v3fix_v2_ep2_empty_verify", {**v3_cfg, "verify_only_empty": True}, ad_v2_ep2),
    ("probe_v3fix_v1_ep3_empty_verify", {**v3_cfg, "use_scratch_fallback": False, "verify_only_empty": True}, ad_v1_ep3),
]

res = []
for name, cfg, ad in runs:
    res.append(run_variant(name, cfg, split="validation", workers=1, base_model=base_model, adapter_dir=ad, device="cuda"))

(OUT / "summary_v3_probes.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("Done v3 probes!")
