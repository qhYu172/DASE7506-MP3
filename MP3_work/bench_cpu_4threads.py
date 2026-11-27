"""Benchmark 4-thread CPU inference speed and peak RSS RAM for Qwen3-0.6B + LoRA."""
import json
import os
import time
from pathlib import Path
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "models" / "Qwen3-0.6B"
ADAPTER = ROOT / "adapters" / "qwen3_06b_lora_r32_e3_ep3"
LLM_LOG = ROOT / "outputs" / "ablations" / "v2_ep3_smart_verify_retrieve_validation_llm.jsonl"

torch.set_num_threads(4)
proc = psutil.Process(os.getpid())

# Load 5 representative prompts from validation LLM log
prompts = [json.loads(l)["prompt"] for l in LLM_LOG.read_text(encoding="utf-8").splitlines()[:5]]

for dtype_name, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16)]:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        str(BASE), local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=dtype
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False)
    model.eval()
    t_load = time.perf_counter() - t0

    latencies = []
    out_lens = []
    for p in prompts:
        msgs = [{"role": "system", "content": "You are a precise SQLite repair agent."}, {"role": "user", "content": p}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(txt, return_tensors="pt", truncation=True, max_length=1536)
        in_len = inp["input_ids"].shape[1]
        ts = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        lat = time.perf_counter() - ts
        latencies.append(lat)
        out_lens.append(int(out[0].shape[0] - in_len))
    rss_gb = proc.memory_info().rss / (1024**3)
    avg_lat = sum(latencies) / len(latencies)
    print(f"CPU 4-thread [{dtype_name}]: load={t_load:.2f}s | avg_call={avg_lat:.2f}s (out_toks={out_lens}) | est_200_calls={avg_lat*200/60:.1f} min | rss={rss_gb:.2f} GiB", flush=True)
    del model, base
