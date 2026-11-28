"""Benchmark 4-thread CPU speed and RSS RAM for SLM-SQL-0.5B and SLM-SQL-0.6B."""
import json, os, time
from pathlib import Path
import psutil, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LLM_LOG = ROOT / "outputs" / "ablations" / "slm05b_empty_verify_gen_validation_llm.jsonl"
prompts = [json.loads(l)["prompt"] for l in LLM_LOG.read_text(encoding="utf-8").splitlines()[:3]]

torch.set_num_threads(4)
proc = psutil.Process(os.getpid())

for name in ("SLM-SQL-0.5B", "SLM-SQL-0.6B"):
    mdir = ROOT / "models" / name
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(mdir), local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32
    )
    model.config.use_cache = True
    model.eval()
    t_load = time.perf_counter() - t0
    lats, outs = [], []
    for p in prompts:
        txt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt", truncation=True, max_length=2560)
        in_len = inp["input_ids"].shape[1]
        ts = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=640, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        lats.append(time.perf_counter() - ts)
        outs.append(int(out[0].shape[0] - in_len))
    avg_l = sum(lats) / len(lats)
    rss = proc.memory_info().rss / (1024**3)
    print(f"{name} [CPU 4-thread float32]: load={t_load:.2f}s | avg={avg_l:.2f}s (outs={outs}) | est_160_calls={avg_l*160/60:.1f}min | rss={rss:.2f}GiB", flush=True)
    del model
