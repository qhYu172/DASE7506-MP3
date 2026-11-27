# DASE7506 MP3 Reproduction Instructions

## 1. Model & Adapter Provenance
- **Base model**: `Qwen/Qwen3-0.6B`
- **Immutable base revision**: `c1899de289a04d12100db370d81485cdf75e47ca`
- **Total parameters (base + unmerged LoRA)**: `616,235,008` (<= 1,000,000,000 limit; LoRA A/B trainable params: `20,185,088`, `bias="none"`, `modules_to_save=null`)
- **Adapter files** (separate adapter ZIP): `adapter_model.safetensors`, `adapter_config.json`
- **Training data provenance**: Strictly derived from the official `train` split (480 tasks, `train.jsonl`, `train_memory.jsonl`, `repair_hints.json`, and `train` public DB execution feedback). Zero `validation` or `test` labels/references were used for training.

## 2. Offline Linux / CPU Reproduction Commands

Provision Python 3.11/3.12 with `requirements.txt` and `requirements-model.txt`, extract the official unchanged `MP3_SQL_student_package.zip`, place this export's `submission/` directory alongside it, and provision the declared `Qwen/Qwen3-0.6B` base revision locally (offline safetensors, `trust_remote_code=False`).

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
