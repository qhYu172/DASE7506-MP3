"""Download exact approved Qwen/Qwen3-0.6B revision locally for offline training & inference."""
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
OUT_DIR = Path(__file__).resolve().parent / "models" / "Qwen3-0.6B"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Downloading {REPO_ID} @ {REVISION} -> {OUT_DIR}", flush=True)
local_path = snapshot_download(
    repo_id=REPO_ID,
    revision=REVISION,
    local_dir=str(OUT_DIR),
    local_dir_use_symlinks=False,
)
print(f"Downloaded successfully to: {local_path}", flush=True)
