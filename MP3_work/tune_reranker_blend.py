"""Inspect unbiased train-fitted reranker weights and calibrate small LLM-verify blend strictly on validation."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))

from train_reranker import build_candidate_pools, eval_weights
from reranker import FEATURE_NAMES

unb = json.loads((ROOT / "submission" / "reranker_unbiased.json").read_text(encoding="utf-8"))
w0 = unb["weights"]
print("Unbiased train-only weights:")
for n, v in zip(FEATURE_NAMES, w0):
    if abs(v) > 1e-4:
        print(f"  {n:32s}: {v:+.4f}")

abl = ROOT / "outputs" / "ablations"
val_v4 = build_candidate_pools("validation", abl / "v4_lora_v3_ep2_redflag_validation.json", abl / "v4_lora_v3_ep2_redflag_validation_llm.jsonl")
val_sc3 = build_candidate_pools("validation", abl / "v4_lora_v3_ep2_redflag_sc3_validation.json", abl / "v4_lora_v3_ep2_redflag_sc3_validation_llm.jsonl")

iv = FEATURE_NAMES.index("is_llm_verified_frac")
iev = FEATURE_NAMES.index("empty_x_is_llm_verified_frac")
ig = FEATURE_NAMES.index("is_llm_generated")

for label, pool in [("v4_redflag", val_v4), ("v4_redflag_sc3", val_sc3)]:
    print(f"\n=== HELD-OUT VALIDATION POOL ({label}) ===")
    best = (-1, None)
    for wv in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        for wev in (0.0, 0.15, 0.30, 0.50):
            tw = list(w0)
            tw[iv] = wv
            tw[iev] = wev
            tw[ig] = 0.2 * wv
            c, ac, at = eval_weights(pool, tw)
            if c > best[0]:
                best = (c, (wv, wev, ac, at, tw))
            if c >= 104:
                print(f"  wv={wv:.2f}, wev={wev:.2f} -> {c}/120 ({100*c/120:.2f}%, ambig {ac}/{at})")
    print(f"BEST {label}: {best[0]}/120 ({100*best[0]/120:.2f}%) at wv={best[1][0]}, wev={best[1][1]} (ambig {best[1][2]}/{best[1][3]})")
