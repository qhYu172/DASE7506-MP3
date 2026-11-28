"""Evaluate v6 upgrades (negation-to-EXCEPT AST rewrite + always-verify-when-draft-disagrees + ML reranker) on validation."""
import json
from run_ablations import run_variant, ROOT, OUT

base_model = ROOT / "models" / "Qwen3-0.6B"
ad_v3_ep2 = ROOT / "adapters" / "qwen3_06b_lora_v3_r32_e2_ep2"

cfg_v5 = json.loads((ROOT / "submission" / "config.json").read_text(encoding="utf-8"))

runs = [
    ("v6_except_ml_reranker", cfg_v5, ad_v3_ep2),
    ("v6_except_verify_disagree_ml", {**cfg_v5, "verify_when_draft_disagrees": True}, ad_v3_ep2),
]

res = [run_variant(n, c, split="validation", workers=1, base_model=base_model, adapter_dir=ad, device="cuda") for n, c, ad in runs]
(OUT / "summary_v6_val.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("Done v6 validation!")
