#!/usr/bin/env python3
"""
extract_weights_9b.py — Extract language-model weights from Qwen3.5-9B-MLX-4bit
into a single binary file that infer_9b can mmap.

Outputs:
  - model_weights_9b.bin  — binary blob (tensors stored in native format)
  - model_weights_9b.json — manifest: tensor name -> {offset, size, shape, dtype}

Usage:
    python extract_weights_9b.py [--model PATH] [--output DIR]
"""

import json, struct, sys, os, argparse, time, re
from pathlib import Path
from collections import defaultdict


def parse_safetensors_header(filepath):
    with open(filepath, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
    return header, data_start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str,
        default=os.path.expanduser(
            '~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-9B-MLX-4bit'
            '/snapshots/938d8919941c6e7efd3c7150eff7fe9d12afa631'),
        help='Path to model snapshot directory')
    parser.add_argument('--output', type=str, default='out_9b',
        help='Output directory')
    args = parser.parse_args()

    model_path = Path(args.model)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Follow symlinks to get real blob paths
    index_sym = model_path / 'model.safetensors.index.json'
    index_real = index_sym.resolve()
    with open(index_real) as f:
        idx = json.load(f)
    weight_map = idx['weight_map']

    # Only keep language_model weights; skip vision tower
    vision_pat = re.compile(r'^(vision_model|visual_|model\.visual)')
    lang_prefix = 'language_model.'

    tensors_to_extract = {}
    skipped = 0
    for name, filename in weight_map.items():
        if vision_pat.match(name) or not name.startswith(lang_prefix):
            skipped += 1
            continue
        tensors_to_extract[name] = filename

    print(f"Model : {model_path}")
    print(f"Total weights: {len(weight_map)}, skipped vision/other: {skipped}, extracting: {len(tensors_to_extract)}")

    # Group by shard for sequential I/O
    by_file = defaultdict(list)
    for name, fn in tensors_to_extract.items():
        by_file[fn].append(name)

    # Parse safetensors headers (follow symlinks)
    print("\nParsing safetensors headers...")
    header_cache = {}
    for fn in sorted(by_file.keys()):
        real = (model_path / fn).resolve()
        header_cache[fn] = parse_safetensors_header(str(real))

    # Strip 'language_model.' prefix so names match what infer_9b.m expects
    def strip_prefix(name):
        return name[len(lang_prefix):] if name.startswith(lang_prefix) else name

    all_tensors = sorted(
        [(strip_prefix(orig), orig, fn) for orig, fn in tensors_to_extract.items()],
        key=lambda x: x[0]
    )

    # Config for infer_9b.m — read from the model's config.json
    config_real = (model_path / 'config.json').resolve()
    with open(config_real) as f:
        raw_cfg = json.load(f)
    tc = raw_cfg['text_config']

    layer_types = tc['layer_types']  # list of "linear_attention" / "full_attention"
    num_layers = tc['num_hidden_layers']

    manifest = {
        "model": str(model_path),
        "num_tensors": len(all_tensors),
        "config": {
            "hidden_size":             tc['hidden_size'],               # 4096
            "num_hidden_layers":       num_layers,                      # 32
            "num_attention_heads":     tc['num_attention_heads'],       # 16
            "num_key_value_heads":     tc['num_key_value_heads'],       # 4
            "head_dim":                tc['head_dim'],                  # 256
            "intermediate_size":       tc['intermediate_size'],         # 12288
            "vocab_size":              tc['vocab_size'],                # 248320
            "rms_norm_eps":            tc['rms_norm_eps'],              # 1e-6
            "full_attention_interval": tc['full_attention_interval'],   # 4
            "linear_num_key_heads":    tc['linear_num_key_heads'],      # 16
            "linear_num_value_heads":  tc['linear_num_value_heads'],    # 32
            "linear_key_head_dim":     tc['linear_key_head_dim'],       # 128
            "linear_value_head_dim":   tc['linear_value_head_dim'],     # 128
            "linear_conv_kernel_dim":  tc['linear_conv_kernel_dim'],    # 4
            "partial_rotary_factor":   tc['rope_parameters']['partial_rotary_factor'],  # 0.25
            "rope_theta":              tc['rope_parameters']['rope_theta'],  # 1e7
            "layer_types":             layer_types,
            # No MoE
            "num_experts":             0,
            "num_experts_per_tok":     0,
        },
        "tensors": {}
    }

    # Write binary
    ALIGN = 64
    bin_path = output_dir / 'model_weights_9b.bin'
    print(f"\nWriting {bin_path} ...")
    t0 = time.time()
    offset = 0
    total_bytes = 0

    with open(bin_path, 'wb') as out_f:
        for i, (san_name, orig_name, fn) in enumerate(all_tensors):
            real_path = str((model_path / fn).resolve())
            header, data_start = header_cache[fn]

            if orig_name not in header:
                print(f"  WARNING: {orig_name} missing in {fn}, skipping")
                continue

            meta = header[orig_name]
            t_off = meta['data_offsets']
            byte_len = t_off[1] - t_off[0]
            shape = meta['shape']
            dtype = meta['dtype']

            # Align
            if offset % ALIGN != 0:
                pad = ALIGN - (offset % ALIGN)
                out_f.write(b'\x00' * pad)
                offset += pad

            with open(real_path, 'rb') as sf:
                sf.seek(data_start + t_off[0])
                data = sf.read(byte_len)

            out_f.write(data)
            manifest["tensors"][san_name] = {
                "offset": offset, "size": byte_len,
                "shape": shape, "dtype": dtype,
            }
            offset += byte_len
            total_bytes += byte_len

            if (i + 1) % 100 == 0 or i == len(all_tensors) - 1:
                print(f"  [{i+1}/{len(all_tensors)}] {total_bytes/1e9:.2f} GB")

    elapsed = time.time() - t0
    print(f"\nDone: {total_bytes/1e9:.2f} GB in {elapsed:.1f}s ({total_bytes/elapsed/1e9:.1f} GB/s)")
    print(f"Bin:  {bin_path} ({os.path.getsize(bin_path)/1e9:.2f} GB)")

    json_path = output_dir / 'model_weights_9b.json'
    with open(json_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"JSON: {json_path}")

    # Category summary
    cats = defaultdict(lambda: {"count": 0, "bytes": 0})
    for sn, info in manifest["tensors"].items():
        if "embed_tokens" in sn:       cat = "embedding"
        elif "lm_head" in sn:          cat = "lm_head"
        elif "model.norm" in sn:       cat = "final_norm"
        elif "layernorm" in sn:        cat = "layer_norms"
        elif "linear_attn" in sn:      cat = "linear_attention"
        elif "self_attn" in sn:        cat = "full_attention"
        elif "mlp" in sn:              cat = "dense_ffn"
        else:                           cat = "other"
        cats[cat]["count"] += 1
        cats[cat]["bytes"] += info["size"]

    print("\nWeight categories:")
    for cat in sorted(cats):
        c = cats[cat]
        print(f"  {cat:20s}: {c['count']:4d} tensors, {c['bytes']/1e6:8.1f} MB")


if __name__ == '__main__':
    main()
