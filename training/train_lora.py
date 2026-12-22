#!/usr/bin/env python3
"""
Two-stage QLoRA fine-tuning script for ljack's Japanese naturalization adapter
(Qwen3-4B-Instruct-2507):

  Stage 1 — Diff-Weighted SFT:
    Computes token-level cross-entropy only on assistant response tokens, assigning
    a higher loss weight (--diff-weight, default 4.0) to tokens inserted/replaced
    relative to the user input (plus post-deletion boundary tokens). This prevents
    the 90%+ copy tokens from drowning out subtle phrasing edits.

  Stage 2 — Memory-Efficient NLL-Anchored DPO:
    Pre-caches reference log-probabilities from the post-SFT model (zero extra VRAM;
    fits easily within 8 GB GPUs at ~5.5 GB peak VRAM) and optimizes preference pairs
    (chosen = naturalized rewrite, rejected = passthrough source or bad over-edit)
    with an NLL anchor on chosen responses so greedy decoding overcomes copy bias
    without degrading fluency.

Saves a standard PEFT LoRA adapter ready for conversion to GGUF via llama.cpp's
convert_lora_to_gguf.py.
"""

import argparse
import difflib
import json
import math
import os
import random
import re
import time
from pathlib import Path

# Avoid read-only ~/.triton errors in restricted environments
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

DEFAULT_BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "output"


TARGET_TAG_RE = re.compile(r"<target>\n(.*?)\n</target>", re.DOTALL)


def extract_target_text(user_text: str) -> str:
    m = TARGET_TAG_RE.search(user_text)
    return m.group(1) if m else user_text


def build_chatml_prompt(system_text: str, user_text: str) -> str:
    # Plain ChatML without <think> injection
    return (
        f"<|im_start|>system\n{system_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def compute_response_weights(src_ids: list[int], resp_ids: list[int], suffix_len: int, diff_weight: float) -> list[float]:
    """
    Assigns `diff_weight` to edited/inserted tokens in `resp_ids` (excluding trailing
    `<|im_end|>\\n` suffix of length `suffix_len`) and to boundary tokens right after
    a deletion, while unchanged copied tokens receive weight 1.0.
    """
    if diff_weight <= 1.0 or src_ids == resp_ids[: max(0, len(resp_ids) - suffix_len)]:
        return [1.0] * len(resp_ids)

    body_len = max(0, len(resp_ids) - suffix_len)
    dst_body = resp_ids[:body_len]
    weights = [1.0] * len(resp_ids)

    matcher = difflib.SequenceMatcher(a=src_ids, b=dst_body, autojunk=False)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            for j in range(j1, j2):
                weights[j] = diff_weight
            # Also emphasize the immediate continuation token so transitions stick
            if j2 < len(weights):
                weights[j2] = max(weights[j2], min(diff_weight, 2.5))
        elif tag == "delete":
            # Deletion has no destination span; boost boundary token where text resumes
            if j1 < len(weights):
                weights[j1] = diff_weight

    return weights


class ChatRewriteDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int, diff_weight: float = 4.0):
        self.samples = []
        suffix_ids = tokenizer("<|im_end|>\n", add_special_tokens=False)["input_ids"]
        suffix_len = len(suffix_ids)

        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                msgs = rec["messages"]
                prompt_text = build_chatml_prompt(msgs[0]["content"], msgs[1]["content"])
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

                resp_ids = full_ids[len(prompt_ids) :]
                raw_target_src = extract_target_text(msgs[1]["content"])
                src_ids = tokenizer(raw_target_src, add_special_tokens=False)["input_ids"]
                resp_weights = compute_response_weights(src_ids, resp_ids, suffix_len, diff_weight)

                labels = [-100] * len(prompt_ids) + resp_ids
                weights = [0.0] * len(prompt_ids) + resp_weights
                self.samples.append((full_ids, labels, weights))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate(pad_id: int):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids, attn_mask, labels, weights = [], [], [], []
        for ids, labs, wts in batch:
            pad_n = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attn_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(labs + [-100] * pad_n)
            weights.append(wts + [0.0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float32),
        }

    return collate


def compute_weighted_ce_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous()

    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    )
    active_weights = shift_weights.view(-1) * (shift_labels.view(-1) != -100).float()
    return (per_tok * active_weights).sum() / active_weights.sum().clamp_min(1.0)


def sequence_logprob_and_nll(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
    """
    Returns per-example summed log-probability over response tokens (shape [B])
    and mean NLL loss per token (shape [B]) without allocating full-vocab fp32 tensors.
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    shift_logits = out.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    bsz, seqlen, vocab = shift_logits.shape

    per_tok_nll = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seqlen)

    mask = (shift_labels != -100).float()
    seq_logp = -(per_tok_nll * mask).sum(dim=-1)
    tok_counts = mask.sum(dim=-1).clamp_min(1.0)
    mean_nll = -seq_logp / tok_counts
    return seq_logp, mean_nll


def load_dpo_pairs(dpo_jsonl: Path, train_jsonl: Path, tokenizer, max_len: int, seed: int):
    """
    Loads explicit preference triples from `dpo.jsonl` if present
    ({"system": ..., "prompt": ..., "chosen": ..., "rejected": ...}),
    or derives (chosen=dst, rejected=src) pairs from rewrite examples in `train.jsonl`.
    """
    raw_records = []
    if dpo_jsonl.is_file():
        with dpo_jsonl.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_records.append(json.loads(line))
    else:
        with train_jsonl.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                msgs = json.loads(line)["messages"]
                if msgs[1]["content"] != msgs[2]["content"]:
                    raw_records.append(
                        {
                            "system": msgs[0]["content"],
                            "prompt": msgs[1]["content"],
                            "chosen": msgs[2]["content"],
                            "rejected": msgs[1]["content"],
                        }
                    )

    rng = random.Random(seed)
    rng.shuffle(raw_records)

    encoded = []
    for rec in raw_records:
        if rec["chosen"] == rec["rejected"]:
            continue
        prompt_text = build_chatml_prompt(rec["system"], rec["prompt"])
        chosen_text = f"{prompt_text}{rec['chosen']}<|im_end|>\n"
        rejected_text = f"{prompt_text}{rec['rejected']}<|im_end|>\n"

        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(chosen_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        r_ids = tokenizer(rejected_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        if len(c_ids) <= len(p_ids) or len(r_ids) <= len(p_ids):
            continue

        c_labs = [-100] * len(p_ids) + c_ids[len(p_ids) :]
        r_labs = [-100] * len(p_ids) + r_ids[len(p_ids) :]
        encoded.append((c_ids, c_labs, r_ids, r_labs))

    return encoded


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_plain, total_weighted, steps = 0.0, 0.0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to("cuda", non_blocking=True)
        attention_mask = batch["attention_mask"].to("cuda", non_blocking=True)
        labels = batch["labels"].to("cuda", non_blocking=True)
        weights = batch["weights"].to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            w_loss = compute_weighted_ce_loss(out.logits, labels, weights)
            ones = (labels != -100).float()
            p_loss = compute_weighted_ce_loss(out.logits, labels, ones)
        total_weighted += w_loss.item()
        total_plain += p_loss.item()
        steps += 1
    model.train()
    denom = max(steps, 1)
    return total_plain / denom, total_weighted / denom


@torch.no_grad()
def precompute_ref_logprobs(model, dpo_items, pad_id: int, batch_size: int = 4):
    model.eval()
    ref_logps = []
    for start in range(0, len(dpo_items), batch_size):
        chunk = dpo_items[start : start + batch_size]
        # Stack chosen and rejected together for efficient single forward pass
        seqs, labs = [], []
        for c_ids, c_labs, r_ids, r_labs in chunk:
            seqs.append(c_ids)
            labs.append(c_labs)
            seqs.append(r_ids)
            labs.append(r_labs)
        max_l = max(len(s) for s in seqs)
        in_ids = torch.tensor([s + [pad_id] * (max_l - len(s)) for s in seqs], dtype=torch.long, device="cuda")
        att_m = torch.tensor([[1] * len(s) + [0] * (max_l - len(s)) for s in seqs], dtype=torch.long, device="cuda")
        lab_t = torch.tensor([l + [-100] * (max_l - len(l)) for l in labs], dtype=torch.long, device="cuda")

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            seq_lp, _ = sequence_logprob_and_nll(model, in_ids, att_m, lab_t)
        seq_lp_list = seq_lp.cpu().tolist()
        for i in range(0, len(seq_lp_list), 2):
            ref_logps.append((seq_lp_list[i], seq_lp_list[i + 1]))
    model.train()
    return ref_logps


def run_dpo_stage(model, dpo_items, args, pad_id: int, t0: float):
    if not dpo_items or args.dpo_epochs <= 0:
        return

    print(f"[dpo] Pre-caching post-SFT reference logprobs for {len(dpo_items)} preference pairs...")
    ref_logps = precompute_ref_logprobs(model, dpo_items, pad_id=pad_id, batch_size=1)

    paired_data = list(zip(dpo_items, ref_logps))
    dpo_bs = max(1, args.dpo_batch_size)
    steps_per_epoch = math.ceil(len(paired_data) / dpo_bs)
    total_opt_steps = math.ceil(steps_per_epoch / args.grad_accum) * args.dpo_epochs
    warmup_steps = max(1, int(total_opt_steps * 0.1))

    optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.dpo_lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    print(
        f"[dpo] Starting NLL-anchored DPO: pairs={len(paired_data)}, epochs={args.dpo_epochs}, "
        f"opt_steps={total_opt_steps}, beta={args.dpo_beta}, nll_weight={args.dpo_nll_weight}, lr={args.dpo_lr}"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    rng = random.Random(args.seed + 99)
    global_step = 0
    acc_loss, acc_margin, acc_win, micro_count = 0.0, 0.0, 0.0, 0

    for epoch in range(1, args.dpo_epochs + 1):
        rng.shuffle(paired_data)
        for b_idx, start in enumerate(range(0, len(paired_data), dpo_bs), 1):
            chunk = paired_data[start : start + dpo_bs]
            seqs, labs, ref_c, ref_r = [], [], [], []
            for (c_ids, c_labs, r_ids, r_labs), (rc, rr) in chunk:
                seqs.extend([c_ids, r_ids])
                labs.extend([c_labs, r_labs])
                ref_c.append(rc)
                ref_r.append(rr)

            max_l = max(len(s) for s in seqs)
            in_ids = torch.tensor([s + [pad_id] * (max_l - len(s)) for s in seqs], dtype=torch.long, device="cuda")
            att_m = torch.tensor([[1] * len(s) + [0] * (max_l - len(s)) for s in seqs], dtype=torch.long, device="cuda")
            lab_t = torch.tensor([l + [-100] * (max_l - len(l)) for l in labs], dtype=torch.long, device="cuda")
            ref_c_t = torch.tensor(ref_c, dtype=torch.float32, device="cuda")
            ref_r_t = torch.tensor(ref_r, dtype=torch.float32, device="cuda")

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pol_lp, pol_nll = sequence_logprob_and_nll(model, in_ids, att_m, lab_t)
                pol_c = pol_lp[0::2]
                pol_r = pol_lp[1::2]
                chosen_nll = pol_nll[0::2].mean()

                logits_diff = (pol_c - ref_c_t) - (pol_r - ref_r_t)
                dpo_loss = -F.logsigmoid(args.dpo_beta * logits_diff).mean()
                loss = (dpo_loss + args.dpo_nll_weight * chosen_nll) / args.grad_accum

            loss.backward()
            with torch.no_grad():
                acc_loss += (dpo_loss.item() + args.dpo_nll_weight * chosen_nll.item())
                acc_margin += (args.dpo_beta * logits_diff).mean().item()
                acc_win += (logits_diff > 0).float().mean().item()
                micro_count += 1

            if b_idx % args.grad_accum == 0 or b_idx == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 15 == 0 or global_step == total_opt_steps:
                    denom = max(micro_count, 1)
                    print(
                        f"[dpo] epoch={epoch}/{args.dpo_epochs} step={global_step}/{total_opt_steps} "
                        f"loss={acc_loss/denom:.4f} margin={acc_margin/denom:+.3f} win={acc_win/denom:.1%} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} vram_peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                        f"elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )
                    acc_loss, acc_margin, acc_win, micro_count = 0.0, 0.0, 0.0, 0


def parse_args():
    parser = argparse.ArgumentParser(description="Train a custom QLoRA adapter for ljack (Diff-SFT + DPO).")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face 4-bit base model ID")
    parser.add_argument("--init-adapter", type=Path, default=None, help="Optional existing PEFT adapter directory to resume from")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "data", help="Directory with train.jsonl, val.jsonl, and optional dpo.jsonl")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "peft", help="Output directory for PEFT LoRA adapter")
    parser.add_argument("--epochs", type=int, default=2, help="SFT epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="SFT micro-batch size (1 keeps VRAM ~4.6GB on 8GB WSL GPUs)")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="SFT peak learning rate")
    parser.add_argument("--diff-weight", type=float, default=4.0, help="Loss weight multiplier on edited/inserted tokens during SFT")
    parser.add_argument("--dpo-epochs", type=int, default=0, help="Optional DPO epochs after SFT (0 by default to avoid forced-edit overcorrection)")
    parser.add_argument("--dpo-batch-size", type=int, default=1, help="DPO pairs per micro-batch (each pair = 2 sequences)")
    parser.add_argument("--dpo-lr", type=float, default=8e-6, help="DPO peak learning rate")
    parser.add_argument("--dpo-beta", type=float, default=0.2, help="DPO inverse temperature beta")
    parser.add_argument("--dpo-nll-weight", type=float, default=0.5, help="Auxiliary NLL anchor weight on chosen response during DPO")
    parser.add_argument("--dpo-blend", type=float, default=0.35, help="Interpolation weight for DPO delta over post-SFT weights (0..1)")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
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

    if args.init_adapter:
        print(f"[train] Resuming trainable PEFT adapter from {args.init_adapter}")
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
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

    train_ds = ChatRewriteDataset(args.data_dir / "train.jsonl", tokenizer, args.max_len, diff_weight=args.diff_weight)
    val_ds = ChatRewriteDataset(args.data_dir / "val.jsonl", tokenizer, args.max_len, diff_weight=args.diff_weight)
    print(f"[train] Loaded SFT datasets: train={len(train_ds)}, val={len(val_ds)} (diff_weight={args.diff_weight})")

    collate_fn = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    if args.epochs > 0:
        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)

        total_opt_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
        warmup_steps = max(1, int(total_opt_steps * 0.06))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

        print(
            f"[train] Starting Stage 1 (Diff-Weighted SFT): epochs={args.epochs}, opt_steps={total_opt_steps}, "
            f"vram={torch.cuda.memory_allocated()/1e9:.2f}GB"
        )
        init_plain, init_weighted = evaluate(model, val_loader)
        print(f"[train] Initial val_plain_ce={init_plain:.4f}, val_diff_ce={init_weighted:.4f}")

        model.train()
        optimizer.zero_grad(set_to_none=True)
        global_step = 0
        running_loss = 0.0
        micro_accum = 0

        for epoch in range(1, args.epochs + 1):
            for step, batch in enumerate(train_loader, 1):
                input_ids = batch["input_ids"].to("cuda", non_blocking=True)
                attention_mask = batch["attention_mask"].to("cuda", non_blocking=True)
                labels = batch["labels"].to("cuda", non_blocking=True)
                weights = batch["weights"].to("cuda", non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    raw_loss = compute_weighted_ce_loss(out.logits, labels, weights)
                    loss = raw_loss / args.grad_accum
                loss.backward()
                running_loss += raw_loss.item()
                micro_accum += 1

                if step % args.grad_accum == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if global_step % 25 == 0 or global_step == total_opt_steps:
                        elapsed = time.time() - t0
                        avg_l = running_loss / max(micro_accum, 1)
                        running_loss = 0.0
                        micro_accum = 0
                        print(
                            f"[sft] epoch={epoch}/{args.epochs} step={global_step}/{total_opt_steps} "
                            f"diff_loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                            f"vram_peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB elapsed={elapsed:.0f}s",
                            flush=True,
                        )

            val_plain, val_weighted = evaluate(model, val_loader)
            print(f"[sft] End of epoch {epoch}: val_plain_ce={val_plain:.4f}, val_diff_ce={val_weighted:.4f}", flush=True)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            torch.cuda.empty_cache()

        # Free SFT optimizer states before DPO to keep VRAM low
        del optimizer, scheduler
        torch.cuda.empty_cache()

    if args.dpo_epochs > 0:
        sft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
        if args.epochs > 0:
            sft_dir = args.out_dir.parent / f"{args.out_dir.name}_sft"
            sft_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(sft_dir)
            tokenizer.save_pretrained(sft_dir)
            print(f"[sft] Saved intermediate post-SFT adapter to {sft_dir}", flush=True)

        dpo_items = load_dpo_pairs(
            args.data_dir / "dpo.jsonl",
            args.data_dir / "train.jsonl",
            tokenizer,
            args.max_len,
            args.seed,
        )
        run_dpo_stage(model, dpo_items, args, pad_id=tokenizer.pad_token_id, t0=t0)

        if 0.0 < args.dpo_blend < 1.0:
            alpha = args.dpo_blend
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in sft_state:
                        sft_w = sft_state[name].to(device=param.device, dtype=param.dtype)
                        param.copy_((1.0 - alpha) * sft_w + alpha * param)
            print(f"[dpo] Blended LoRA weights: {1.0 - alpha:.0%} Diff-SFT + {alpha:.0%} DPO", flush=True)

        val_plain, val_weighted = evaluate(model, val_loader)
        print(f"[post-dpo] Final val_plain_ce={val_plain:.4f}, val_diff_ce={val_weighted:.4f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"[train] Saved PEFT LoRA adapter to {args.out_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
