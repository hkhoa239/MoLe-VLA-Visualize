"""
load_rlbench_frame.py
=====================
Read frames + language instructions directly from the bundled RLBench
TFRecord shard at ``dataset/10tasks_selected_keyframe_state/rlbench/1.0.0/``.

Why this exists
---------------
The MoLe-VLA repository already ships a pre-processed RLBench shard
(LIFT3D "selected keyframe" format, 1000 trajectories / 3891 transitions).
This helper extracts an arbitrary (episode, step) frame as a PIL.Image
plus its language instruction so you can pipe it straight into
``tam/visualize_mole_vla.py`` -- no separate download required.

Usage (as a library)
--------------------
    from tam.load_rlbench_frame import iter_rlbench_frames, get_rlbench_frame
    image, instruction = get_rlbench_frame(episode=0, step=0)

CLI
---
    # List the first 5 episodes / steps and print their instructions
    python tam/load_rlbench_frame.py --list 5

    # Save a specific frame to disk
    python tam/load_rlbench_frame.py --episode 3 --step 0 --save out.jpg
"""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
from typing import Generator, Optional, Tuple

# Silence TensorFlow startup warnings (cuDNN/cuFFT/cuBLAS double-register,
# oneDNN, TensorRT not-found, etc.) -- they are harmless when we only use
# TF to parse a TFRecord on CPU.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from PIL import Image

DEFAULT_TFRECORD = (
    Path(__file__).resolve().parent.parent
    / "dataset"
    / "10tasks_selected_keyframe_state"
    / "rlbench"
    / "1.0.0"
    / "rlbench-train.tfrecord-00000-of-00001"
)


def _open_dataset(tfrecord_path: Path):
    """Lazy import of TF + open the TFRecord as a TFDS-style dataset."""
    try:
        import tensorflow as tf  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "tensorflow is required to read the RLBench TFRecord. "
            "Install with `pip install tensorflow` (CPU is fine)."
        ) from e
    import tensorflow as tf

    if not tfrecord_path.exists():
        raise FileNotFoundError(f"TFRecord not found: {tfrecord_path}")

    raw = tf.data.TFRecordDataset(str(tfrecord_path))

    feature_description = {
        "steps/observation/image": tf.io.VarLenFeature(tf.string),
        "steps/observation/proprio": tf.io.VarLenFeature(tf.float32),
        "steps/action": tf.io.VarLenFeature(tf.float32),
        "steps/language_instruction": tf.io.VarLenFeature(tf.string),
    }

    def _parse(example_proto):
        return tf.io.parse_single_example(example_proto, feature_description)

    return raw.map(_parse)


def iter_rlbench_frames(
    tfrecord_path: Optional[Path] = None,
    max_episodes: Optional[int] = None,
) -> Generator[Tuple[int, int, "Image.Image", str], None, None]:
    """Yield ``(episode_idx, step_idx, PIL.Image, language_instruction)``.

    Each TFRecord example is one *episode* (a Dataset feature in TFDS),
    and the variable-length features hold every step concatenated.
    """
    import tensorflow as tf

    path = tfrecord_path or DEFAULT_TFRECORD
    ds = _open_dataset(path)

    for ep_idx, parsed in enumerate(ds):
        if max_episodes is not None and ep_idx >= max_episodes:
            break

        images = tf.sparse.to_dense(parsed["steps/observation/image"]).numpy()
        instructions = tf.sparse.to_dense(parsed["steps/language_instruction"]).numpy()

        for step_idx, (img_bytes, instr_bytes) in enumerate(zip(images, instructions)):
            try:
                image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                continue
            instruction = instr_bytes.decode("utf-8") if isinstance(instr_bytes, bytes) else str(instr_bytes)
            yield ep_idx, step_idx, image, instruction


def get_rlbench_frame(
    episode: int = 0,
    step: int = 0,
    tfrecord_path: Optional[Path] = None,
) -> Tuple["Image.Image", str]:
    """Return ``(image, instruction)`` for the requested (episode, step)."""
    for ep_idx, st_idx, img, instr in iter_rlbench_frames(
        tfrecord_path=tfrecord_path, max_episodes=episode + 1
    ):
        if ep_idx == episode and st_idx == step:
            return img, instr
    raise IndexError(f"No frame found at episode={episode}, step={step}")


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect / extract RLBench frames bundled with MoLe-VLA.")
    p.add_argument("--tfrecord", type=str, default=str(DEFAULT_TFRECORD))
    p.add_argument("--list", type=int, default=0, help="List the first N (ep, step, instr) tuples.")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--save", type=str, default="", help="If set, save the (episode, step) frame to this path.")
    args = p.parse_args()

    if args.list > 0:
        n = 0
        for ep, st, _img, instr in iter_rlbench_frames(Path(args.tfrecord)):
            print(f"  episode={ep:>3d} step={st:>2d}  | {instr}")
            n += 1
            if n >= args.list:
                break
        return

    img, instr = get_rlbench_frame(args.episode, args.step, Path(args.tfrecord))
    print(f"episode={args.episode} step={args.step}")
    print(f"  size = {img.size}")
    print(f"  instruction = {instr!r}")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        img.save(args.save)
        print(f"  saved -> {args.save}")


if __name__ == "__main__":
    main()