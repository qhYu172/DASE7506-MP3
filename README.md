# DASE7506 Mini-Project 3: SQL Repair Agent

**Author:** Yu Qinghao (`3036843599`)  
**Final Agent:** `hybrid_v6_qwen3_06b_lora_v3_r32_ep2_ml_except`  
**Official 3-Instance Accuracy:**
- **Validation (120 tasks):** `105 / 120` (**87.50%**)
- **Test (240 tasks, 4-thread CPU offline `float32`):** `198 / 240` (**82.50%**, public pass `224 / 240 = 93.33%`)
- **Runtime / Cost:** `23.89 min` prediction (`--workers 1`, 4-thread CPU), `33.43 s` scoring, `3.50 GiB` peak RSS RAM, `4.725` mean charged tool calls, `207` total LLM calls (`max 6/task`, `max 78 new tokens`).

## Architecture Highlights
1. **Schema-Aware Feedback-Driven CPU Harness** (`MP3_work/submission/cpu_harness_v2.py`): SQLGlot read-only AST whitelist, $k$-column permutation/subset alignment, `GROUP BY COUNT(*)` completion, row-count-triggered `DISTINCT` / `LEFT↔INNER JOIN` edits, active `execute` `SELECT DISTINCT` column-value probing, and relational negation rewrite (`<> / !=` → `EXCEPT`).
2. **Compliant `Qwen/Qwen3-0.6B` LoRA Adapter** (base commit `c1899de289a04d12100db370d81485cdf75e47ca`, 392 LoRA A/B tensors only, `r=32`, `alpha=64`, `bias="none"`, `modules_to_save=null`, `616,235,008` total params ≤ 1B): trained strictly on 1,962 5-view schema-shuffled examples derived solely from the 480 official `train` tasks, invoked selectively for unresolved queries (`NO_PUB_PASS`) and empty-result / semantic red-flag verification.
3. **Unbiased 5-Fold `GroupKFold(db_id)` Pairwise ML Candidate Reranker** (`MP3_work/submission/reranker.py` + `reranker_weights.json`, < 2 KB): fitted strictly on LoRA-free `train` candidate pools to resolve multi-candidate disagreements and false passes without in-sample LLM bias.

## Key Files
- Technical Report: [`MP3_work/submission/report.pdf`](MP3_work/submission/report.pdf) ([LaTeX source](MP3_work/REPORT.tex))
- Submission Entrypoint: [`MP3_work/submission/submission.py`](MP3_work/submission/submission.py)
- Frozen Configuration: [`MP3_work/submission/config.json`](MP3_work/submission/config.json)
- Reproduction Guide: [`MP3_work/deliverables/REPRODUCE.md`](MP3_work/deliverables/REPRODUCE.md)
- Official Test Score & Audit: [`MP3_work/outputs/test-score.json`](MP3_work/outputs/test-score.json)

> **Release Assets:** Immutable submission archives (`DASE7506_MP3_v6_8250_source.zip` and `DASE7506_MP3_v6_8250_adapter.zip`) are published under GitHub Releases (`v6-8250`). Official benchmark data and base weights are intentionally excluded from Git.
