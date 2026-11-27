"""Run controlled validation ablations cleanly using the UNCHANGED official predictor and scorer."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "official" / "MP3_SQL_student_package"
SUBMISSION = ROOT / "submission"
OUT = ROOT / "outputs" / "ablations"
OUT.mkdir(parents=True, exist_ok=True)


def run_variant(name, config, split="validation", workers=1, base_model=None, adapter_dir=None, device="auto"):
    cfg_path = OUT / f"{name}_cfg.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    pred_path = OUT / f"{name}_{split}.json"
    score_path = OUT / f"{name}_{split}_score.json"
    llm_log = OUT / f"{name}_{split}_llm.jsonl"
    if llm_log.exists():
        llm_log.unlink()

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(SUBMISSION)
    if base_model:
        env["MP3_BASE_MODEL"] = str(base_model)
    else:
        env.pop("MP3_BASE_MODEL", None)
    if adapter_dir:
        env["MP3_ADAPTER_DIR"] = str(adapter_dir)
    else:
        env.pop("MP3_ADAPTER_DIR", None)
    env["MP3_DEVICE"] = device
    env["MP3_LLM_LOG"] = str(llm_log)

    t0 = time.perf_counter()
    cmd_pred = [
        sys.executable, "-m", "mp3_sql.predict",
        "--split", split,
        "--method", str(SUBMISSION / "hybrid_agent.py"),
        "--checkpoint", str(cfg_path),
        "--workers", str(workers),
        "--output", str(pred_path),
    ]
    r1 = subprocess.run(cmd_pred, cwd=OFFICIAL, env=env, capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"Predict failed for {name}:\nSTDOUT:{r1.stdout}\nSTDERR:{r1.stderr}")

    cmd_score = [
        sys.executable, "-m", "mp3_sql.score",
        "--split", split,
        "--predictions", str(pred_path),
        "--workers", "4",
        "--output", str(score_path),
    ]
    r2 = subprocess.run(cmd_score, cwd=OFFICIAL, env=env, capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError(f"Score failed for {name}:\nSTDOUT:{r2.stdout}\nSTDERR:{r2.stderr}")

    sc = json.loads(score_path.read_text(encoding="utf-8"))
    n_llm_calls = sum(1 for _ in llm_log.open(encoding="utf-8")) if llm_log.exists() else 0
    rec = {
        "name": name,
        "split": split,
        "correct": sc["correct"],
        "n": sc["n"],
        "accuracy": round(sc["accuracy"], 4),
        "mean_tool_calls": round(sc["mean_tool_calls"], 4),
        "llm_calls": n_llm_calls,
        "pred_score_wall_sec": round(time.perf_counter() - t0, 2),
        "scoring_sec": round(sc["scoring_seconds"], 2),
    }
    print(json.dumps(rec), flush=True)
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu_only", "lora_eval", "all"), default="lora_eval")
    parser.add_argument("--adapter-prefix", default="qwen3_06b_lora_r32_e3")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    base_model = ROOT / "models" / "Qwen3-0.6B"
    results = []

    if args.mode in ("cpu_only", "all"):
        results.append(run_variant(
            "ablation_no_repair_cpu",
            {"use_llm": False, "use_repairs": False, "use_probe": False, "use_schema": False},
            workers=4,
        ))
        results.append(run_variant(
            "ablation_cpu_v2_full",
            {"use_llm": False, "use_repairs": True, "use_probe": True, "use_schema": True},
            workers=4,
        ))

    if args.mode in ("lora_eval", "all"):
        results.append(run_variant(
            "ablation_base_0shot_repair",
            {"use_llm": True, "use_llm_verify": False, "use_repairs": True, "use_probe": True},
            workers=1, base_model=base_model, adapter_dir=None, device=args.device,
        ))
        for ep in (1, 2, 3):
            ad = ROOT / "adapters" / f"{args.adapter_prefix}_ep{ep}"
            if ad.exists():
                results.append(run_variant(
                    f"{args.adapter_prefix}_ep{ep}_repair_only",
                    {"use_llm": True, "use_llm_verify": False, "use_repairs": True, "use_probe": True},
                    workers=1, base_model=base_model, adapter_dir=ad, device=args.device,
                ))
                results.append(run_variant(
                    f"{args.adapter_prefix}_ep{ep}_repair_verify",
                    {"use_llm": True, "use_llm_verify": True, "verify_only_risky": True, "use_repairs": True, "use_probe": True},
                    workers=1, base_model=base_model, adapter_dir=ad, device=args.device,
                ))

    summary_path = OUT / f"summary_{args.mode}.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
