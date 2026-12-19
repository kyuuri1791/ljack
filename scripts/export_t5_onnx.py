#!/usr/bin/env python3
"""
Export a Hugging Face T5 Seq2Seq model directly to ONNX (split KV-cache format)
for `ljack` using `torch.onnx.export` + `onnxruntime.quantization`.

Outputs:
  - encoder_model.onnx (or encoder_model_quantized.onnx)
  - decoder_model.onnx (or decoder_model_quantized.onnx)
  - decoder_with_past_model.onnx (or decoder_with_past_model_quantized.onnx)
  - tokenizer.json, config.json, generation_config.json
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutput


class T5EncoderWrapper(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return out.last_hidden_state


class T5DecoderInitWrapper(nn.Module):
    """Step-0 decoder: computes logits and initial decoder+encoder KV caches."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, encoder_hidden_states, encoder_attention_mask):
        enc_out = BaseModelOutput(last_hidden_state=encoder_hidden_states)
        out = self.model(
            decoder_input_ids=input_ids,
            encoder_outputs=enc_out,
            attention_mask=encoder_attention_mask,
            use_cache=True,
            return_dict=True,
        )
        presents = []
        pkv = out.past_key_values
        if isinstance(pkv, EncoderDecoderCache):
            num_layers = len(pkv.self_attention_cache.layers)
            for i in range(num_layers):
                s_layer = pkv.self_attention_cache.layers[i]
                c_layer = pkv.cross_attention_cache.layers[i]
                presents.extend([s_layer.keys, s_layer.values, c_layer.keys, c_layer.values])
        else:
            for layer_kv in pkv:
                presents.extend(layer_kv)
        return (out.logits, *presents)


class T5DecoderWithPastWrapper(nn.Module):
    """Step-1..N decoder: reuses past decoder+encoder KV caches and returns updated decoder KV caches."""

    def __init__(self, model, num_layers):
        super().__init__()
        self.model = model
        self.num_layers = num_layers

    def forward(self, input_ids, encoder_attention_mask, *past_flat):
        self_cache = DynamicCache()
        cross_cache = DynamicCache()
        for i in range(self.num_layers):
            dk, dv, ek, ev = past_flat[4 * i : 4 * (i + 1)]
            self_cache.update(dk, dv, i)
            cross_cache.update(ek, ev, i)
        pkv = EncoderDecoderCache(self_cache, cross_cache)

        # Dummy encoder_outputs placeholder (cross-attention uses cached keys/values)
        dummy_hidden = torch.zeros(
            (input_ids.shape[0], encoder_attention_mask.shape[1], self.model.config.d_model),
            dtype=past_flat[0].dtype,
            device=input_ids.device,
        )
        out = self.model(
            decoder_input_ids=input_ids,
            encoder_outputs=BaseModelOutput(last_hidden_state=dummy_hidden),
            attention_mask=encoder_attention_mask,
            past_key_values=pkv,
            use_cache=True,
            return_dict=True,
        )
        presents = []
        out_pkv = out.past_key_values
        if isinstance(out_pkv, EncoderDecoderCache):
            for i in range(self.num_layers):
                s_layer = out_pkv.self_attention_cache.layers[i]
                presents.extend([s_layer.keys, s_layer.values])
        else:
            for layer_kv in out_pkv:
                presents.extend(layer_kv[:2])
        return (out.logits, *presents)


def export_onnx(module, args, path, input_names, output_names, dynamic_axes):
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HF T5 Seq2Seq model to ONNX for ljack")
    parser.add_argument("--model", default="KTaskn/t5-base-japanese-snow-extended")
    parser.add_argument("--output", default="./models/t5-ja-onnx")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--keep-fp32", action="store_true", help="Keep fp32 .onnx alongside quantized .onnx")
    args = parser.parse_args()

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export] Loading model {args.model}...")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    model.eval()
    cfg = model.config
    num_layers = cfg.num_decoder_layers
    num_heads = cfg.num_heads
    head_dim = cfg.d_kv

    # Save configs & fast tokenizer.json
    cfg.save_pretrained(out_dir)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(out_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.save_pretrained(out_dir)

    # Enable Unigram byte_fallback in tokenizer.json when SentencePiece <0xNN> tokens exist
    tok_json_path = out_dir / "tokenizer.json"
    if tok_json_path.exists():
        tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
        model_cfg = tj.get("model", {})
        if model_cfg.get("type") == "Unigram" and not model_cfg.get("byte_fallback", False):
            vocab_tokens = {entry[0] for entry in model_cfg.get("vocab", []) if isinstance(entry, list) and entry}
            if "<0x53>" in vocab_tokens and "<0x00>" in vocab_tokens:
                model_cfg["byte_fallback"] = True
                dec = tj.get("decoder")
                if isinstance(dec, dict) and dec.get("type") == "Metaspace":
                    tj["decoder"] = {
                        "type": "Sequence",
                        "decoders": [
                            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                            {"type": "ByteFallback"},
                            {"type": "Fuse"},
                            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
                        ],
                    }
                tok_json_path.write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
                print("[export] Patched tokenizer.json with Unigram byte_fallback=true")

    if args.prefix:
        cfg_path = out_dir / "config.json"
        cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_json["ljack_prefix"] = args.prefix
        cfg_path.write_text(json.dumps(cfg_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # Quick PyTorch reference check
    sample = "重要な点として、この機能を使用することができます。"
    ref_in = tokenizer(sample, return_tensors="pt")
    with torch.no_grad():
        ref_out = model.generate(**ref_in, max_new_tokens=64, do_sample=False, num_beams=1)
    print(f"[export] PyTorch greedy reference:\n  IN : {sample}\n  OUT: {tokenizer.decode(ref_out[0], skip_special_tokens=True)}")

    # Dummy tensors for tracing
    batch, enc_len, dec_len, past_len = 1, 16, 1, 4
    dummy_input_ids = torch.ones((batch, enc_len), dtype=torch.long)
    dummy_attn_mask = torch.ones((batch, enc_len), dtype=torch.long)
    dummy_dec_ids = torch.zeros((batch, dec_len), dtype=torch.long)

    enc_path = out_dir / "encoder_model.onnx"
    dec_path = out_dir / "decoder_model.onnx"
    dec_past_path = out_dir / "decoder_with_past_model.onnx"

    print("[export] Exporting encoder_model.onnx...")
    enc_wrapper = T5EncoderWrapper(model.get_encoder())
    with torch.no_grad():
        dummy_enc_hidden = enc_wrapper(dummy_input_ids, dummy_attn_mask)
        export_onnx(
            enc_wrapper,
            (dummy_input_ids, dummy_attn_mask),
            enc_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "enc_seq"},
                "attention_mask": {0: "batch", 1: "enc_seq"},
                "last_hidden_state": {0: "batch", 1: "enc_seq"},
            },
        )

    print("[export] Exporting decoder_model.onnx (step 0 + initial KV cache)...")
    dec_output_names = ["logits"]
    dec_dynamic = {
        "input_ids": {0: "batch", 1: "dec_seq"},
        "encoder_hidden_states": {0: "batch", 1: "enc_seq"},
        "encoder_attention_mask": {0: "batch", 1: "enc_seq"},
        "logits": {0: "batch", 1: "dec_seq"},
    }
    for i in range(num_layers):
        for suffix in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
            name = f"present.{i}.{suffix}"
            dec_output_names.append(name)
            seq_dim = "dec_seq" if "decoder" in suffix else "enc_seq"
            dec_dynamic[name] = {0: "batch", 2: seq_dim}

    dec_wrapper = T5DecoderInitWrapper(model)
    with torch.no_grad():
        export_onnx(
            dec_wrapper,
            (dummy_dec_ids, dummy_enc_hidden, dummy_attn_mask),
            dec_path,
            input_names=["input_ids", "encoder_hidden_states", "encoder_attention_mask"],
            output_names=dec_output_names,
            dynamic_axes=dec_dynamic,
        )

    print("[export] Exporting decoder_with_past_model.onnx (step 1..N KV cache)...")
    past_input_names = ["input_ids", "encoder_attention_mask"]
    past_output_names = ["logits"]
    past_dynamic = {
        "input_ids": {0: "batch", 1: "dec_seq"},
        "encoder_attention_mask": {0: "batch", 1: "enc_seq"},
        "logits": {0: "batch", 1: "dec_seq"},
    }
    dummy_past = []
    for i in range(num_layers):
        dk = torch.zeros((batch, num_heads, past_len, head_dim), dtype=torch.float32)
        dv = torch.zeros((batch, num_heads, past_len, head_dim), dtype=torch.float32)
        ek = torch.zeros((batch, num_heads, enc_len, head_dim), dtype=torch.float32)
        ev = torch.zeros((batch, num_heads, enc_len, head_dim), dtype=torch.float32)
        dummy_past.extend([dk, dv, ek, ev])

        for suffix, seq_dim in [
            ("decoder.key", "past_dec_seq"),
            ("decoder.value", "past_dec_seq"),
            ("encoder.key", "enc_seq"),
            ("encoder.value", "enc_seq"),
        ]:
            in_name = f"past_key_values.{i}.{suffix}"
            past_input_names.append(in_name)
            past_dynamic[in_name] = {0: "batch", 2: seq_dim}

        for suffix in ("decoder.key", "decoder.value"):
            out_name = f"present.{i}.{suffix}"
            past_output_names.append(out_name)
            past_dynamic[out_name] = {0: "batch", 2: "total_dec_seq"}

    dec_past_wrapper = T5DecoderWithPastWrapper(model, num_layers)
    with torch.no_grad():
        export_onnx(
            dec_past_wrapper,
            (dummy_dec_ids, dummy_attn_mask, *dummy_past),
            dec_past_path,
            input_names=past_input_names,
            output_names=past_output_names,
            dynamic_axes=past_dynamic,
        )

    if args.quantize:
        print("[export] Quantizing ONNX models to INT8 (dynamic)...")
        for src in (enc_path, dec_path, dec_past_path):
            dst = src.with_name(src.stem + "_quantized.onnx")
            quantize_dynamic(
                model_input=str(src),
                model_output=str(dst),
                weight_type=QuantType.QUInt8,
            )
            if not args.keep_fp32:
                src.unlink()

    print(f"[export] Done! Files in {out_dir}:")
    for p in sorted(out_dir.iterdir()):
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  - {p.name} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
