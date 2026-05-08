"""
demo_mole_vla.py
================
Minimal CLI demo for `visualize_mole_vla.py`.

Example
-------
    # Visualise the released CogACT-Base on a single frame
    python tam/demo_mole_vla.py \
        --model_path CogACT/CogACT-Base \
        --image_path tam/imgs/demo.jpg \
        --instruction "move sponge near apple" \
        --save_dir tam/imgs/vis_mole_vla

    # Visualise a locally trained MoLe-VLA checkpoint (set TRAIN_ROUTE=TRUE
    # so that load.py imports the MoE-Llama materialise functions)
    TRAIN_ROUTE=TRUE python tam/demo_mole_vla.py \
        --model_path /path/to/run_dir/checkpoints/latest-checkpoint.pt \
        --image_path /path/to/frame.jpg \
        --instruction "close the box" \
        --save_dir vis_mole_vla
"""

from __future__ import annotations

import argparse
import os

# Defaults required by `vla/cogactvla.py` -- must be set before importing it.
os.environ.setdefault("MSE", "0.5")
os.environ.setdefault("BALANCE", "0.1")
os.environ.setdefault("KD", "0.5")
os.environ.setdefault("TRAIN_ROUTE", "FALSE")

from PIL import Image  # noqa: E402

from visualize_mole_vla import visualize_mole_vla  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MoLe-VLA / CogACT token attention visualiser")
    p.add_argument(
        "--model_path",
        type=str,
        default="CogACT/CogACT-Base",
        help="HF Hub id (e.g. CogACT/CogACT-Base) or local checkpoint .pt path.",
    )
    p.add_argument("--image_path", type=str, required=True, help="Input observation image.")
    p.add_argument(
        "--instruction",
        type=str,
        default="move sponge near apple",
        help="Natural-language task instruction.",
    )
    p.add_argument("--save_dir", type=str, default="tam/imgs/vis_mole_vla")
    p.add_argument("--action_model_type", type=str, default="DiT-B", choices=["DiT-S", "DiT-B", "DiT-L"])
    p.add_argument("--future_action_window_size", type=int, default=15)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["cross_attention", "self_attention", "lm_head_cam"],
        choices=["cross_attention", "self_attention", "lm_head_cam"],
    )
    p.add_argument("--layer", type=int, default=-1, help="LLM layer to read (default: last).")
    p.add_argument("--overlay_alpha", type=float, default=0.5)
    p.add_argument(
        "--bf16",
        action="store_true",
        help="Cast vlm to bfloat16 (matches the README inference recommendation).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Lazy-import to ensure env vars are honoured.
    import torch
    from vla import load_vla

    print(f"[demo] Loading MoLe-VLA / CogACT model from: {args.model_path}")
    model = load_vla(
        args.model_path,
        load_for_training=False,
        action_model_type=args.action_model_type,
        future_action_window_size=args.future_action_window_size,
    )
    if args.bf16:
        model.vlm = model.vlm.to(torch.bfloat16)
    model.to(args.device).eval()

    print(f"[demo] Reading image: {args.image_path}")
    image = Image.open(args.image_path).convert("RGB")

    print(f"[demo] Instruction: {args.instruction!r}")
    paths = visualize_mole_vla(
        model=model,
        image=image,
        instruction=args.instruction,
        save_dir=args.save_dir,
        methods=tuple(args.methods),
        layer=args.layer,
        overlay_alpha=args.overlay_alpha,
    )
    print("[demo] Done. Outputs:")
    for k, v in paths.items():
        print(f"  - {k:<18s} -> {v}")


if __name__ == "__main__":
    main()
