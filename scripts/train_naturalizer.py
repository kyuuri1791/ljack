#!/usr/bin/env python3
"""
Fine-tune `retrieva-jp/t5-small-long` on the diverse Japanese denoising + identity dataset
with gentle hyperparameters to avoid catastrophic forgetting, while tracking:
  - Validation loss
  - Unseen identity exact-match preservation rate
  - Translationese rewrite probes (including real Claude Code failure cases)
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup


PROBE_SENTENCES = [
    # Must preserve verbatim (unseen natural Japanese + legitimate 版 / 静か / 生 / 挨拶)
    "特定の書き方やプロパティについて知りたいことがあれば聞いてください。",
    "日本語版のドキュメントを参照してください。",
    "ベータ版の機能なので仕様が変わる場合があります。",
    "夜のオフィスはとても静かです。",
    "お待たせしました。",
    "データが消えるので、2.7 以前より悪化しています。",
    # Must rewrite cleft-sentence ("The reason A is because B") & inanimate subject on completely UNSEEN input!
    "なお、true/false の定義でも 2.6.1 と 2.7.0 で正常に動いたのは、試した環境が SQLite だったからです。",
    "D[f](a) という書き方は、Ruby の文法がそもそも受け付けません。",
    "本番でタイムアウトが発生したのは、クエリにインデックスがなかったからです。",
    "設定が反映されないのは、キャッシュが古いからです。",
    # Must keep all v3 Claude-ism rewrites working
    "最新の版にアップデートしてください。",
    "このプロパティには生の値が入ります。",
    "例外を握りつぶすと処理が静かに壊れることがあります。",
    "バッチ処理で過去データをバックフィルします。",
    "この処理は高価な操作なのでキャッシュすべきです。",
    "既存のワークフローとシームレスに連携できます。",
    "文字サイズは32pxに設定することができます。",
]


class PairDataset(Dataset):
    def __init__(self, path: Path):
        self.items = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def make_collate_fn(tokenizer, max_len: int):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def collate(batch):
        inputs = [b["input"] for b in batch]
        targets = [b["target"] for b in batch]

        enc = tokenizer(
            inputs,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        dec = tokenizer(
            text_target=targets,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        labels = dec["input_ids"]
        labels[labels == pad_id] = -100

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }

    return collate


@torch.no_grad()
def evaluate(model, val_loader, use_bf16: bool):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for batch in val_loader:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
        total_loss += out.loss.item()
        total_batches += 1
    return total_loss / max(1, total_batches)


@torch.no_grad()
def eval_identity_exact_match(model, tokenizer, val_items, use_bf16: bool, sample_n: int = 40):
    model.eval()
    id_items = [b for b in val_items if b["input"] == b["target"]][:sample_n]
    if not id_items:
        return 0.0
    exact = 0
    for item in id_items:
        enc = tokenizer(item["input"], return_tensors="pt")
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            out_ids = model.generate(**enc, max_new_tokens=96, do_sample=False, num_beams=1)
        pred = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        # Normalize fullwidth/halfwidth ASCII punctuation normalized by SentencePiece
        if pred == item["target"] or pred == tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True):
            exact += 1
    return exact / len(id_items)


@torch.no_grad()
def run_probes(model, tokenizer, use_bf16: bool):
    model.eval()
    print("[probes]", flush=True)
    for text in PROBE_SENTENCES:
        enc = tokenizer(text, return_tensors="pt")
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            out_ids = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                num_beams=1,
            )
        pred = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        tag = "SAME" if pred == text else "EDIT"
        print(f"  [{tag}] {text}\n       => {pred}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Japanese T5 naturalizer (v2)")
    parser.add_argument("--base-model", default="retrieva-jp/t5-small-long")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--val", default="data/val.jsonl")
    parser.add_argument("--output", default="models/ljack-t5-small-pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing to cut RAM usage")
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)

    use_bf16 = not args.no_bf16
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] Base model: {args.base_model} | bf16={use_bf16} | threads={args.threads} | lr={args.lr} | grad_ckpt={args.grad_checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)
    if args.grad_checkpoint:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    param_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[train] Model params: {param_m:.1f}M", flush=True)

    train_ds = PairDataset(Path(args.train))
    val_ds = PairDataset(Path(args.val))
    collate_fn = make_collate_fn(tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(20, int(total_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_loss = float("inf")
    t_start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        t_ep = time.monotonic()

        for step, batch in enumerate(train_loader, start=1):
            with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = out.loss / args.grad_accum

            loss.backward()
            running_loss += out.loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 100 == 0 or step == len(train_loader):
                avg = running_loss / step
                elapsed = time.monotonic() - t_ep
                print(
                    f"[epoch {epoch}/{args.epochs}] step {step}/{len(train_loader)} "
                    f"train_loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e} ({elapsed:.1f}s)",
                    flush=True,
                )

        val_loss = evaluate(model, val_loader, use_bf16)
        id_acc = eval_identity_exact_match(model, tokenizer, val_ds.items, use_bf16, sample_n=40)
        ep_time = time.monotonic() - t_ep
        print(
            f"[epoch {epoch}/{args.epochs}] val_loss={val_loss:.4f} "
            f"unseen_identity_exact={id_acc:.1%} ({ep_time:.1f}s)",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            prev_use_cache = model.config.use_cache
            model.config.use_cache = True
            model.save_pretrained(out_dir)
            model.config.use_cache = prev_use_cache
            tokenizer.save_pretrained(out_dir)
            print(f"[train] Saved new best checkpoint (val_loss={val_loss:.4f}) -> {out_dir}", flush=True)

        run_probes(model, tokenizer, use_bf16)

    total_time = time.monotonic() - t_start
    print(f"[train] Finished in {total_time:.1f}s | best_val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
