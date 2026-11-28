"""Evaluate SLM-SQL-0.5B Hybrid Agent on validation split (unchanged official predictor & scorer)."""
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
SLM_DIR = ROOT / "models" / "SLM-SQL-0.5B"


def run_slm_variant(name, config, split="validation", device="cuda"):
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
    env["MP3_BASE_MODEL"] = str(SLM_DIR)
    env["MP3_DEVICE"] = device
    env["MP3_LLM_LOG"] = str(llm_log)

    t0 = time.perf_counter()
    r1 = subprocess.run([
        sys.executable, "-m", "mp3_sql.predict",
        "--split", split,
        "--method", str(SUBMISSION / "slm_sql_agent.py"),
        "--checkpoint", str(cfg_path),
        "--workers", "1",
        "--output", str(pred_path),
    ], cwd=OFFICIAL, env=env, capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"Predict failed {name}:\n{r1.stdout}\n{r1.stderr}")

    r2 = subprocess.run([
        sys.executable, "-m", "mp3_sql.score",
        "--split", split,
        "--predictions", str(pred_path),
        "--workers", "4",
        "--output", str(score_path),
    ], cwd=OFFICIAL, env=env, capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError(f"Score failed {name}:\n{r2.stdout}\n{r2.stderr}")

    sc = json.loads(score_path.read_text(encoding="utf-8"))
    n_llm = sum(1 for _ in llm_log.open(encoding="utf-8")) if llm_log.exists() else 0
    rec = {
        "name": name, "split": split, "correct": sc["correct"], "n": sc["n"],
        "accuracy": round(sc["accuracy"], 4), "mean_tool_calls": round(sc["mean_tool_calls"], 4),
        "llm_calls": n_llm, "wall_sec": round(time.perf_counter() - t0, 2),
        "scoring_sec": round(sc["scoring_seconds"], 2),
    }
    print(json.dumps(rec), flush=True)
    return rec


def main():
    runs = [
        ("slm05b_repair_only", {
            "use_llm": True, "use_llm_verify": False, "max_new_tokens": 768, "max_llm_calls": 4,
        }),
        ("slm05b_empty_verify_gen", {
            "use_llm": True, "use_llm_verify": True, "verify_only_empty": True,
            "verify_mode": "generate", "max_new_tokens": 768, "max_llm_calls": 4,
            "empty_vote_weight": 0.8, "slm_verify_bonus": 6.5,
        }),
        ("slm05b_allrisky_verify_gen", {
            "use_llm": True, "use_llm_verify": True, "verify_only_empty": False,
            "verify_mode": "generate", "max_new_tokens": 768, "max_llm_calls": 4,
            "empty_vote_weight": 0.8, "slm_verify_bonus": 6.5,
        }),
    ]
    res = [run_slm_variant(n, c) for n, c in runs]
    (OUT / "summary_slm05b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Done SLM-SQL-0.5B validation!")


if __name__ == "__main__":
    main()
