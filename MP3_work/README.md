# MP3 experiment workspace

Approved by user on 2026-11-16. CPU-only implementation; no model training or external model calls at runtime.

Official archive SHA-256: 406d69507ccf955a53b35db1c1368bd7452565ebd928b47d0f6161fe35b99a61.
Official package remains unchanged under official/MP3_SQL_student_package.
The agent reads only tool observations and its configuration, not benchmark files.

## Reproduce on Windows

Use Python 3.12 and sqlglot==27.29.0. Set PYTHONUTF8=1 before invoking Python: the official scorer uses default-encoding reads, which otherwise corrupt Unicode traces on this machine.

    $env:PYTHONUTF8='1'
    .venv/Scripts/python run_experiments.py

Commands and stdout/stderr are recorded in outputs/*.log. The initial B1 log includes a failed pre-UTF-8 scoring attempt; the regenerated JSON is the successful UTF-8 run. Do not edit predictions or tool traces.

## Status and limits

This is an experimental version, not a submission-ready export. The first implementation checks the original draft, reads hints on failure, deduplicates candidates and uses restricted SQLGlot AST edits. It returns on the first public-example match. Multi-candidate semantic selection and schema-aware repairs remain unimplemented; public-example agreement is not proof of semantic correctness.

A1 disables edits; A2 disables feedback-dependent source ordering. B1 and A1 have identical behavior by design because adaptive ordering applies only to edits. Report null ablation effects honestly.

Linux offline reproduction is outstanding: installed WSL Ubuntu fails with HCS_E_HYPERV_NOT_INSTALLED. Windows timings do not prove Linux virtual-address-space or resource compliance. No scores have been published or submitted.

External assistance: OpenAI Codex assisted code, experiment orchestration and documentation. No task-specific material generated from test labels or scoring fingerprints; only official scorer accesses evaluation references. No added model weights or training assets.
