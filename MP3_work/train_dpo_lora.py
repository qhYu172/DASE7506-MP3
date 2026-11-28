"""Compliant DPO (Direct Preference Optimization) fine-tuning on top of our SFT Qwen/Qwen3-0.6B LoRA.
Strictly follows DASE7506 MP3 rules:
- Base: Qwen/Qwen3-0.6B @ c1899de289a04d12100db370d81485cdf75e47ca (offline safetensors, trust_remote_code=False).
- Trains ONLY LoRA A/B matrices (no embeddings, no lm_head, no bias, no modules_to_save).
- Reference log-probs computed by disabling adapter or using frozen initial SFT adapter log-probs precomputed once!
- Trained strictly on train-only preference pairs (outputs/dpo_train_v4.jsonl).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import PeftModel

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "models" / "Qwen3-0.6B"
ADAPTER_ROOT = ROOT / "adapters"


def seq_logprob(model, full_ids, prompt_len, device):
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=inp).logits[0]  # [L, V]
    shift_logits = logits[prompt_len - 1 : len(full_ids) - 1].float()
    shift_labels = inp[0, prompt_len : len(full_ids)]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_probs.gather(1, shift_labels.unsqueeze(1)).squeeze(1)
    return tok_lp.sum(), tok_lp.mean()


def tokenize_pair(row, tokenizer, max_len=1536):
    p_msgs = [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["user"]},
    ]
    p_str = tokenizer.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
    c_str = tokenizer.apply_chat_template(p_msgs + [{"role": "assistant", "content": row["chosen"]}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    r_str = tokenizer.apply_chat_template(p_msgs + [{"role": "assistant", "content": row["rejected"]}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    c_ids = tokenizer(c_str, add_special_tokens=False)["input_ids"]
    r_ids = tokenizer(r_str, add_special_tokens=False)["input_ids"]
    p_len = len(p_ids)
    if len(c_ids) > max_len or len(r_ids) > max_len or p_len >= len(c_ids) or p_len >= len(r_ids):
        return None
    return (p_len, c_ids, r_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--dpo-data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--sft-weight", type=float, default=0.15, help="RPO/NLL anchor weight on chosen to prevent drift")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7506)
    parser.add_argument("--out-name", type=str, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = [json.loads(l) for l in args.dpo_data.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = []
    for r in raw:
        tok_p = tokenize_pair(r, tokenizer)
        if tok_p is not None:
            pairs.append(tok_p)
    print(f"Loaded {len(pairs)}/{len(raw)} DPO pairs", flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        str(BASE_DIR), local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=dtype
    )
    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    model.to(device)

    # Precompute exact reference log-probs from initial SFT adapter (saves 50% VRAM — no 2nd model copy needed!)
    model.eval()
    ref_lps = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for p_len, c_ids, r_ids in pairs:
            c_sum, _ = seq_logprob(model, c_ids, p_len, device)
            r_sum, _ = seq_logprob(model, r_ids, p_len, device)
            ref_lps.append((float(c_sum.item()), float(r_sum.item())))
    print(f"Precomputed {len(ref_lps)} reference log-prob pairs in {time.perf_counter()-t0:.1f}s", flush=True)

    # Verify strict LoRA A/B only trainability
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert ("lora_A" in name or "lora_B" in name), f"Non-LoRA trainable param: {name}"

    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.02)
    total_steps = math.ceil(len(pairs) / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(5, int(0.1 * total_steps)), total_steps)

    indices = list(range(len(pairs)))
    step = 0
    t_start = time.perf_counter()
    model.train()

    for epoch in range(1, args.epochs + 1):
        random.shuffle(indices)
        ep_loss, ep_acc, ep_n = 0.0, 0, 0
        optimizer.zero_grad()
        for i, idx in enumerate(indices, 1):
            p_len, c_ids, r_ids = pairs[idx]
            ref_c, ref_r = ref_lps[idx]

            pol_c_sum, pol_c_mean = seq_logprob(model, c_ids, p_len, device)
            pol_r_sum, _ = seq_logprob(model, r_ids, p_len, device)

            # DPO margin + small NLL anchor on chosen (RPO) for stability
            margin = args.beta * ((pol_c_sum - ref_c) - (pol_r_sum - ref_r))
            dpo_loss = -F.logsigmoid(margin)
            loss = (dpo_loss - args.sft_weight * pol_c_mean) / args.grad_accum
            loss.backward()

            ep_loss += float(dpo_loss.item())
            ep_acc += int(margin.item() > 0)
            ep_n += 1

            if i % args.grad_accum == 0 or i == len(indices):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 15 == 0 or i == len(indices):
                    print(
                        f"DPO Ep {epoch}/{args.epochs} | step {step}/{total_steps} | "
                        f"dpo_loss={ep_loss/ep_n:.4f} | pref_acc={100*ep_acc/ep_n:.1f}% | "
                        f"elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )

        ep_dir = ADAPTER_ROOT / f"{args.out_name}_ep{epoch}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ep_dir), safe_serialization=True)
        for f in ep_dir.iterdir():
            if f.name not in ("adapter_model.safetensors", "adapter_config.json"):
                f.unlink()

    out_dir = ADAPTER_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    for f in out_dir.iterdir():
        if f.name not in ("adapter_model.safetensors", "adapter_config.json"):
            f.unlink()
    print(f"DONE DPO! Saved adapter to {out_dir} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
