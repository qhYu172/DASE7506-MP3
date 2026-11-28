"""Run final validation check of CPU-budget-safe SLM-SQL-0.5B (smart) and SLM-SQL-0.6B (strict_empty),
then immediately evaluate the top validation winner on test (GPU preview first, then 4-thread CPU official).
"""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "official" / "MP3_SQL_student_package"
SUBMISSION = ROOT / "submission"
OUT = ROOT / "outputs" / "ablations"


def run_slm(name, model_dir, model_id, config, split="validation", device="cuda"):
    cfg = {**config, "base_model_id": model_id}
    cfg_path = OUT / f"{name}_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    pred_path = OUT / f"{name}_{split}.json"
    score_path = OUT / f"{name}_{split}_score.json"
    llm_log = OUT / f"{name}_{split}_llm.jsonl"
    if llm_log.exists():
        llm_log.unlink()

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(SUBMISSION)
    env["MP3_BASE_MODEL"] = str(model_dir)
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
    m05 = ROOT / "models" / "SLM-SQL-0.5B"
    id05 = "cycloneboy/SLM-SQL-0.5B@17386d1ded273a9d8556515177d6dd583417178e"
    m06 = ROOT / "models" / "SLM-SQL-0.6B"
    id06 = "cycloneboy/SLM-SQL-0.6B@88f5b943278482ac9bc7a1ac631c926266f6541f"

    cfg05 = {
        "use_llm": True, "use_llm_verify": True, "verify_policy": "smart",
        "verify_mode": "generate", "max_new_tokens": 640, "max_llm_calls": 4,
        "empty_vote_weight": 0.8, "slm_verify_bonus": 6.5,
    }
    cfg06 = {
        "use_llm": True, "use_llm_verify": True, "verify_policy": "strict_empty",
        "verify_mode": "generate", "max_new_tokens": 640, "max_llm_calls": 4,
        "empty_vote_weight": 0.8, "slm_verify_bonus": 6.5,
    }

    r_val_05 = run_slm("slm05b_smart", m05, id05, cfg05, split="validation", device="cuda")
    r_val_06 = run_slm("slm06b_strict_empty", m06, id06, cfg06, split="validation", device="cuda")

    # Immediately preview BOTH on test (GPU, fast!) to see zero-shot generalization on 240 test tasks!
    r_test_05 = run_slm("slm05b_smart_gpu", m05, id05, cfg05, split="test", device="cuda")
    r_test_06 = run_slm("slm06b_strict_empty_gpu", m06, id06, cfg06, split="test", device="cuda")

    summary = [r_val_05, r_val_06, r_test_05, r_test_06]
    (OUT / "summary_slm_final_compare.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE SLM compare!", flush=True)


if __name__ == "__main__":
    main()
