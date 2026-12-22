#!/usr/bin/env python3
"""
Standalone PEFT LoRA -> llama.cpp GGUF v3 adapter converter for Qwen3 / Llama-like models.

Eliminates the need for a separate llama.cpp checkout (`convert_lora_to_gguf.py`).
Reads `adapter_config.json` and `adapter_model.safetensors` from a PEFT output directory
and writes a standard GGUF v3 f16/f32 LoRA adapter directly loadable via `llama-server --lora`.
"""

import argparse
import json
import re
import struct
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

# GGML tensor element types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

MODULE_NAME_MAP = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}

PEFT_KEY_RE = re.compile(
    r"^base_model\.model\.model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.(lora_[AB])\.weight$"
)


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(key: str, val: str) -> bytes:
    return pack_str(key) + struct.pack("<I", GGUF_TYPE_STRING) + pack_str(val)


def pack_kv_u32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<I", GGUF_TYPE_UINT32) + struct.pack("<I", val)


def pack_kv_f32(key: str, val: float) -> bytes:
    return pack_str(key) + struct.pack("<I", GGUF_TYPE_FLOAT32) + struct.pack("<f", float(val))


def f32_bytes_to_f16_bytes(raw_f32: bytes) -> bytes:
    try:
        import numpy as np

        arr = np.frombuffer(raw_f32, dtype="<f4")
        return arr.astype("<f2").tobytes()
    except ImportError:
        # Pure-Python IEEE-754 float32 -> float16 fallback using standard library struct
        n = len(raw_f32) // 4
        floats = struct.unpack(f"<{n}f", raw_f32)
        out = bytearray(n * 2)
        # Pack in chunks of 4096 for speed
        chunk = 4096
        for i in range(0, n, chunk):
            part = floats[i : i + chunk]
            out[i * 2 : (i + len(part)) * 2] = struct.pack(f"<{len(part)}e", *part)
        return bytes(out)


def align_up(pos: int, alignment: int = GGUF_ALIGNMENT) -> int:
    rem = pos % alignment
    return pos if rem == 0 else pos + (alignment - rem)


def convert_peft_to_gguf(peft_dir: Path, out_path: Path, arch: str = "qwen3", outtype: str = "f16") -> None:
    cfg_path = peft_dir / "adapter_config.json"
    st_path = peft_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {peft_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lora_alpha = float(cfg["lora_alpha"])
    base_name = cfg.get("base_model_name_or_path") or "Qwen/Qwen3-4B-Instruct-2507"

    with st_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        st_header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        raw_payload = f.read()

    ggml_type = GGML_TYPE_F16 if outtype == "f16" else GGML_TYPE_F32
    tensors = []

    for key in sorted(st_header.keys()):
        if key == "__metadata__":
            continue
        m = PEFT_KEY_RE.match(key)
        if not m:
            raise ValueError(f"Unsupported PEFT tensor key: {key}")

        layer_idx = int(m.group(1))
        mod_key = m.group(2)
        ab_key = m.group(3)
        gguf_mod = MODULE_NAME_MAP[mod_key]
        gguf_ab = "lora_a" if ab_key == "lora_A" else "lora_b"
        gguf_name = f"blk.{layer_idx}.{gguf_mod}.weight.{gguf_ab}"

        info = st_header[key]
        dtype = info["dtype"]
        shape = info["shape"]  # [rows, cols] in row-major PyTorch
        start, end = info["data_offsets"]
        tensor_bytes = raw_payload[start:end]

        if dtype == "F32":
            out_bytes = f32_bytes_to_f16_bytes(tensor_bytes) if ggml_type == GGML_TYPE_F16 else tensor_bytes
        elif dtype == "F16":
            if ggml_type != GGML_TYPE_F16:
                raise ValueError("F16 -> F32 upcast not implemented")
            out_bytes = tensor_bytes
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {key}")

        # GGUF dimensions list inner-most contiguous dimension first (shape[::-1])
        gguf_dims = list(reversed(shape))
        tensors.append((layer_idx, gguf_name, gguf_dims, ggml_type, out_bytes))

    # Sort deterministically by (layer_idx, gguf_name) matching llama.cpp
    tensors.sort(key=lambda x: (x[0], x[1]))

    kv_chunks = [
        pack_kv_str("general.architecture", arch),
        pack_kv_str("general.type", "adapter"),
        pack_kv_str("adapter.type", "lora"),
        pack_kv_str("general.name", base_name),
        pack_kv_f32("adapter.lora.alpha", lora_alpha),
        pack_kv_u32("general.quantization_version", 2),
    ]

    tensor_info_chunks = []
    data_offset = 0
    padded_blobs = []
    for _layer_idx, name, dims, ttype, blob in tensors:
        info = bytearray()
        info += pack_str(name)
        info += struct.pack("<I", len(dims))
        for d in dims:
            info += struct.pack("<Q", d)
        info += struct.pack("<IQ", ttype, data_offset)
        tensor_info_chunks.append(bytes(info))

        pad_len = align_up(len(blob)) - len(blob)
        padded = blob + (b"\x00" * pad_len)
        padded_blobs.append(padded)
        data_offset += len(padded)

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_chunks))
    for kv in kv_chunks:
        header += kv
    for ti in tensor_info_chunks:
        header += ti

    header_pad = align_up(len(header)) - len(header)
    header += b"\x00" * header_pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out_f:
        out_f.write(header)
        for blob in padded_blobs:
            out_f.write(blob)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[gguf] Converted {len(tensors)} LoRA tensors (alpha={lora_alpha}, {outtype}) -> {out_path} ({size_mb:.1f} MB)")


def main():
    default_root = Path(__file__).resolve().parent / "output"
    parser = argparse.ArgumentParser(description="Convert PEFT LoRA directory to GGUF v3 adapter.")
    parser.add_argument("peft_dir", nargs="?", type=Path, default=default_root / "peft", help="Directory containing adapter_config.json and adapter_model.safetensors")
    parser.add_argument("--outfile", type=Path, default=default_root / "custom-lora.gguf", help="Output .gguf path")
    parser.add_argument("--arch", default="qwen3", help="Target GGUF model architecture (default: qwen3)")
    parser.add_argument("--outtype", choices=["f16", "f32"], default="f16", help="Output tensor precision (default: f16)")
    args = parser.parse_args()

    convert_peft_to_gguf(args.peft_dir, args.outfile, arch=args.arch, outtype=args.outtype)


if __name__ == "__main__":
    main()
