"""Package clean, compliant immutable submission ZIP(s) and verify MP3 rules.
Checks:
- Source ZIP <= 16 MiB, contains ONLY code, config, requirements, outputs/test.json, outputs/test-score.json, NOTICE, and reproduction README (no datasets, no base weights, no .venv, no credentials).
- Optional Adapter ZIP <= 512 MiB, contains EXACTLY adapter_model.safetensors and adapter_config.json.
- Verifies adapter_config.json has bias='none' and no modules_to_save, and safetensors has ONLY lora_A/lora_B tensors.
"""
import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUBMISSION = ROOT / "submission"
OFFICIAL = ROOT / "official" / "MP3_SQL_student_package"
DELIVER = ROOT / "deliverables"
DELIVER.mkdir(parents=True, exist_ok=True)


def verify_adapter_dir(adapter_dir: Path):
    files = sorted(p.name for p in adapter_dir.iterdir() if p.is_file())
    assert files == ["adapter_config.json", "adapter_model.safetensors"], (
        f"Adapter directory must contain ONLY adapter_config.json and adapter_model.safetensors, got: {files}"
    )
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg.get("bias", "none") == "none", f"Non-compliant bias: {cfg.get('bias')}"
    assert not cfg.get("modules_to_save"), f"Non-compliant modules_to_save: {cfg.get('modules_to_save')}"

    # Verify tensor keys inside safetensors
    from safetensors import safe_open
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        total_adapter_params = sum(f.get_tensor(k).numel() for k in keys)
    bad_keys = [k for k in keys if ("lora_A" not in k and "lora_B" not in k)]
    assert not bad_keys, f"Non-LoRA tensors found in adapter: {bad_keys[:5]}"
    print(f"[OK] Adapter verified: {len(keys)} LoRA A/B tensors, {total_adapter_params:,} params")
    return total_adapter_params


def build_packages(config_path: Path, pred_path: Path, score_path: Path, adapter_dir: Path | None, tag: str):
    score = json.loads(score_path.read_text(encoding="utf-8"))
    assert score.get("split") == "test" and score.get("n") == 240, "Must package official 240-task test score!"

    src_zip = DELIVER / f"DASE7506_MP3_{tag}_source.zip"
    include_files = [
        (SUBMISSION / "submission.py", "submission/submission.py"),
        (SUBMISSION / "cpu_harness_v2.py", "submission/cpu_harness_v2.py"),
        (SUBMISSION / "hybrid_agent.py", "submission/hybrid_agent.py"),
        (SUBMISSION / "prompt_utils.py", "submission/prompt_utils.py"),
        (SUBMISSION / "reranker.py", "submission/reranker.py"),
        (config_path, "submission/config.json"),
        (OFFICIAL / "NOTICE", "NOTICE"),
        (OFFICIAL / "requirements.txt", "requirements.txt"),
        (OFFICIAL / "requirements-model.txt", "requirements-model.txt"),
        (pred_path, "outputs/test.json"),
        (score_path, "outputs/test-score.json"),
    ]
    # Also include training log & ablation summaries if present
    ablation_dir = ROOT / "outputs" / "ablations"
    for p in sorted(ablation_dir.glob("summary_*.json")):
        include_files.append((p, f"records/{p.name}"))
    for p in sorted((ROOT / "outputs").glob("train_log_*.json")):
        include_files.append((p, f"records/{p.name}"))
    repro_md = DELIVER / "REPRODUCE.md"
    if repro_md.exists():
        include_files.append((repro_md, "REPRODUCE.md"))
    llm_audit = ROOT / "outputs" / "test-llm-audit.jsonl"
    if llm_audit.exists():
        include_files.append((llm_audit, "records/test-llm-audit.jsonl"))
    rr_w = SUBMISSION / "reranker_weights.json"
    if rr_w.exists():
        include_files.append((rr_w, "submission/reranker_weights.json"))
    report_pdf = SUBMISSION / "report.pdf"
    if report_pdf.exists():
        include_files.append((report_pdf, "submission/report.pdf"))
    report_tex = ROOT / "REPORT.tex"
    if report_tex.exists():
        include_files.append((report_tex, "REPORT.tex"))

    with zipfile.ZipFile(src_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in include_files:
            assert src.is_file(), f"Missing required file: {src}"
            zf.write(src, arcname=arc)

    src_mb = src_zip.stat().st_size / (1024 * 1024)
    assert src_mb <= 16.0, f"Source ZIP exceeds 16 MiB limit: {src_mb:.2f} MiB"
    print(f"[OK] Built source ZIP: {src_zip} ({src_mb:.2f} MiB <= 16 MiB)")

    if adapter_dir is not None:
        verify_adapter_dir(adapter_dir)
        ad_zip = DELIVER / f"DASE7506_MP3_{tag}_adapter.zip"
        with zipfile.ZipFile(ad_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(adapter_dir / "adapter_config.json", arcname="adapter_config.json")
            zf.write(adapter_dir / "adapter_model.safetensors", arcname="adapter_model.safetensors")
        ad_mb = ad_zip.stat().st_size / (1024 * 1024)
        assert ad_mb <= 512.0, f"Adapter ZIP exceeds 512 MiB limit: {ad_mb:.2f} MiB"
        print(f"[OK] Built adapter ZIP: {ad_zip} ({ad_mb:.2f} MiB <= 512 MiB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--tag", type=str, default="final")
    args = parser.parse_args()
    build_packages(args.config, args.predictions, args.score, args.adapter_dir, args.tag)


if __name__ == "__main__":
    main()
