#!/usr/bin/env python3
"""
QLoRA fine-tuning script for ljack's Japanese naturalization adapter (Qwen3-4B-Instruct-2507).

Loads the pre-quantized 4-bit NF4 base model directly onto CUDA (~5.5 GB peak VRAM,
~1.5 GB host RAM), computes cross-entropy loss only on assistant response tokens,
and saves a standard PEFT LoRA adapter ready for conversion to GGUF via llama.cpp's
convert_lora_to_gguf.py.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

# Avoid read-only ~/.triton errors in restricted environments
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

DEFAULT_BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "output"


class ChatRewriteDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int):
        self.samples = []
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                msgs = rec["messages"]
                # Construct plain ChatML directly so Qwen3 does not inject <think> tags
                prompt_text = (
                    f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
                    f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                full_text = f"{prompt_text}{msgs[2]['content']}<|im_end|>\n"
                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                full_ids = tokenizer(
                    full_text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_len,
                )["input_ids"]
                if len(full_ids) <= len(prompt_ids):
                    continue
                labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
                self.samples.append((full_ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate(pad_id: int):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for ids, labs in batch:
            pad_n = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attn_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(labs + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, steps = 0.0, 0
    for batch in loader:
        batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        total_loss += out.loss.item()
        steps += 1
    model.train()
    return total_loss / max(steps, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a custom QLoRA adapter for ljack.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face 4-bit base model ID")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "data", help="Directory with train.jsonl and val.jsonl")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "peft", help="Output directory for PEFT LoRA adapter")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    t0 = time.time()

    print(f"[train] Loading tokenizer & 4-bit base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = ChatRewriteDataset(args.data_dir / "train.jsonl", tokenizer, args.max_len)
    val_ds = ChatRewriteDataset(args.data_dir / "val.jsonl", tokenizer, args.max_len)
    print(f"[train] Loaded datasets: train={len(train_ds)}, val={len(val_ds)}")

    collate_fn = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_opt_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = max(1, int(total_opt_steps * 0.06))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    print(
        f"[train] Starting QLoRA training: epochs={args.epochs}, opt_steps={total_opt_steps}, "
        f"vram={torch.cuda.memory_allocated()/1e9:.2f}GB"
    )
    init_val = evaluate(model, val_loader)
    print(f"[train] Initial val_loss={init_val:.4f}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    running_loss = 0.0

    for epoch in range(1, args.epochs + 1):
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running_loss += loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 25 == 0 or global_step == total_opt_steps:
                    elapsed = time.time() - t0
                    avg_l = running_loss / (25 if global_step % 25 == 0 else (global_step % 25))
                    running_loss = 0.0
                    print(
                        f"[train] epoch={epoch}/{args.epochs} step={global_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"vram_peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB elapsed={elapsed:.0f}s",
                        flush=True,
                    )

        val_loss = evaluate(model, val_loader)
        print(f"[train] End of epoch {epoch}: val_loss={val_loss:.4f}", flush=True)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out_dir)
        tokenizer.save_pretrained(args.out_dir)

    print(f"[train] Saved PEFT LoRA adapter to {args.out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
