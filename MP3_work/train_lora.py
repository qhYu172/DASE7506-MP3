"""Compliant LoRA fine-tuning of Qwen/Qwen3-0.6B (revision c1899de289a04d12100db370d81485cdf75e47ca).
Strictly follows DASE7506 MP3 rules:
- Trains ONLY LoRA A/B matrices (no embeddings, no lm_head, no bias, no modules_to_save).
- Trained strictly on train split (outputs/sft_train.jsonl); never sees validation or test labels.
- Saves ONLY adapter_model.safetensors and adapter_config.json + training record JSON.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "models" / "Qwen3-0.6B"
DATA_PATH = ROOT / "outputs" / "sft_train.jsonl"
ADAPTER_ROOT = ROOT / "adapters"


class SqlRepairDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=1536):
        self.samples = []
        raw = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        skipped = 0
        for row in raw:
            prompt_msgs = [
                {"role": "system", "content": row["system"]},
                {"role": "user", "content": row["user"]},
            ]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": row["assistant"]}]
            prompt_str = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_str = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
            if len(full_ids) > max_len:
                # Keep prompt truncated from middle? Better: keep prefix+suffix or skip extreme outliers
                if len(prompt_ids) >= max_len - 160:
                    # Truncate user prompt slightly from the end of prompt_ids to preserve target
                    keep_p = max_len - len(full_ids) + len(prompt_ids)
                    if keep_p < 256:
                        skipped += 1
                        continue
                    target_ids = full_ids[len(prompt_ids):]
                    prompt_ids = prompt_ids[:keep_p]
                    full_ids = prompt_ids + target_ids
                else:
                    full_ids = full_ids[:max_len]
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            if all(l == -100 for l in labels):
                skipped += 1
                continue
            self.samples.append((full_ids, labels))
        print(f"Loaded {len(self.samples)} tokenized samples (skipped={skipped}, max_len={max_len})", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, pad_id):
    max_l = max(len(x[0]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for ids, labs in batch:
        pad_n = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(labs + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=7506)
    parser.add_argument("--out-name", type=str, default="qwen3_06b_lora_v2_r16_e2")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    assert torch.cuda.is_available(), "CUDA GPU required for fast training!"
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Training on {torch.cuda.get_device_name(0)} with dtype={dtype}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        str(BASE_DIR), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_DIR),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=dtype,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()

    # Strictly LoRA A/B matrices only (no embeddings, no lm_head, no bias, no modules_to_save)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=None,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    # Double-check compliance: ONLY lora_A / lora_B parameters are trainable
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert ("lora_A" in name or "lora_B" in name), f"Non-LoRA trainable param detected: {name}"
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 1_000_000_000, f"Exceeded 1B param limit: {total_params}"

    dataset = SqlRepairDataset(args.data_path, tokenizer, max_len=args.max_len)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    warmup_steps = max(10, int(0.06 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    out_dir = ADAPTER_ROOT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    step = 0
    history = []

    model.train()
    for epoch in range(1, args.epochs + 1):
        ep_loss = 0.0
        ep_steps = 0
        optimizer.zero_grad()
        t_ep = time.perf_counter()
        for idx, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            ep_loss += out.loss.item()
            ep_steps += 1
            if idx % args.grad_accum == 0 or idx == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 25 == 0 or idx == len(loader):
                    print(
                        f"Epoch {epoch}/{args.epochs} | opt_step {step}/{total_steps} | "
                        f"avg_loss={ep_loss/ep_steps:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )
        ep_avg = ep_loss / max(1, ep_steps)
        history.append({"epoch": epoch, "avg_loss": round(ep_avg, 5), "seconds": round(time.perf_counter() - t_ep, 2)})

        # Save each epoch checkpoint (strictly adapter_model.safetensors + adapter_config.json)
        ep_dir = ADAPTER_ROOT / f"{args.out_name}_ep{epoch}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ep_dir), safe_serialization=True)
        # Keep only the two required files inside the adapter folder
        for f in ep_dir.iterdir():
            if f.name not in ("adapter_model.safetensors", "adapter_config.json"):
                f.unlink()

    # Copy final epoch into out_dir
    model.save_pretrained(str(out_dir), safe_serialization=True)
    for f in out_dir.iterdir():
        if f.name not in ("adapter_model.safetensors", "adapter_config.json"):
            f.unlink()

    meta = {
        "base_repo": "Qwen/Qwen3-0.6B",
        "base_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "total_params": total_params,
        "trainable_params": trainable_params,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "n_samples": len(dataset),
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
    (ROOT / "outputs" / f"train_log_{args.out_name}.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"DONE! Saved adapter to {out_dir}. Total time: {meta['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
