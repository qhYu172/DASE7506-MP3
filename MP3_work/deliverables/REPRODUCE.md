# DASE7506 MP3 Reproduction Instructions (Final v6 — 198/240 = 82.50%)

## 1. System, Model & Data Provenance
- **Agent**: `hybrid_v6_qwen3_06b_lora_v3_r32_ep2_ml_except` (Schema-Aware Feedback AST Harness + Negation-to-EXCEPT Relational Rewrite + Active Value Probing + Semantic Red-Flag Verification + Unbiased 5-Fold GroupKFold Pairwise ML Candidate Reranker + Selective `Qwen/Qwen3-0.6B` LoRA).
- **Base model**: `Qwen/Qwen3-0.6B`
- **Immutable base revision**: `c1899de289a04d12100db370d81485cdf75e47ca`
- **Actual parameter count (base + unmerged LoRA)**: `616,235,008` (<= 1,000,000,000 limit; LoRA A/B trainable params: `20,185,088` across 392 LoRA A/B tensors, `r=32`, `alpha=64`, `bias="none"`, `modules_to_save=null`).
- **Separate adapter ZIP contents**: strictly `adapter_model.safetensors` and `adapter_config.json`.
- **Non-LLM learned component**: `submission/reranker_weights.json` (< 2 KB), an L2-regularized pairwise logistic candidate reranker trained strictly on the official `train` split with 5-fold `GroupKFold(db_id)` CV.
- **Data provenance**: All LoRA SFT data (`1,962` 5-view schema-shuffled examples) and ML reranker weights were derived strictly from the official `train` split (480 tasks). Zero `validation` or `test` labels/references were used for training.

## 2. Verified 4-Thread CPU Offline Results
- **Validation (120 tasks)**: `105 / 120` = **`87.50%`** (`mean_tool_calls = 4.7833`)
- **Test (240 tasks, 4-thread CPU `float32`, `--workers 1`)**: **`198 / 240` = `82.50%`** (`mean_tool_calls = 4.725`)
  - Prediction wall time: `1,433.33s` (**23.89 min** << 120 min limit)
  - Official scoring wall time: `33.43s` (<< 180s limit)
  - Peak resident RAM (4-thread CPU `float32`): `~3.50 GiB` (<< 16 GiB limit)

## 3. Exact Offline Linux / CPU Reproduction Commands

Provision Python 3.11/3.12 with `requirements.txt` and `requirements-model.txt`, extract the official unchanged `MP3_SQL_student_package.zip`, place this export's `submission/` directory alongside it, and provision the declared `Qwen/Qwen3-0.6B` revision locally (offline safetensors, `trust_remote_code=False`).

```bash
export PYTHONUTF8=1
export MP3_BASE_MODEL="/path/to/local/Qwen3-0.6B"
export MP3_ADAPTER_DIR="/path/to/unzipped/adapter_dir"
export MP3_DEVICE="cpu"
export MP3_CPU_THREADS=4
export MP3_LLM_LOG="$PWD/outputs/test-llm-audit.jsonl"

# Run from the top-level official MP3_SQL_student_package directory:
PYTHONPATH="$PWD/submission" python -m mp3_sql.predict \
  --split test \
  --method submission/submission.py \
  --checkpoint submission/config.json \
  --workers 1 \
  --output outputs/test.json

python -m mp3_sql.score \
  --split test \
  --predictions outputs/test.json \
  --workers 4 \
  --output outputs/test-score.json
```
