"""
visualize_mole_vla.py
=====================
Token-level attention visualisation for the MoLe-VLA / CogACT model.

Background
----------
MoLe-VLA is built on CogACT, which itself wraps Prismatic-VLM
(DinoSigLIP vision backbone + LLaMA-2 LLM backbone) and a DiT diffusion
action head.  At inference time (`predict_action`) the LLM only does a
single forward pass with `max_new_tokens=1`; the hidden state at the
trailing EOS position (id=2) is used as the *cognition feature* that
conditions the action diffusion.  All decision-making about which input
token (image patch / prompt word) matters happens inside that one LLM
forward, so we visualise relevance scores over that single sequence.

Sequence layout that PrismaticVLM feeds to the LLM:

    [BOS]  [<num_patches vision tokens>]  [text tokens ...]  [29871]  [EOS=2]
       0           1 ... num_patches          num_patches+1 ...     S-2  S-1

There is no boundary token between modalities (see
`prismatic_new/models/vlms/prismatic.py` line 388-396), so we identify
modality groups purely by index.

This file provides three complementary scoring methods, all anchored on
the cognition token (position S-1):

1. ``cross_attention``    -- replicates the dot-product attention used
                              inside ``cogactvla.forward`` (cognition Q
                              against all hidden states K/V, no learned
                              projection).
2. ``self_attention``     -- the actual last-layer self-attention from
                              the LLaMA backbone, averaged over heads.
3. ``lm_head_cam``        -- the TAM-style class activation map from
                              ``lm_head(hidden)[:, :, EOS]``.

The image-patch portion of the score is reshaped to ``(side, side)`` and
overlaid on the input frame; text tokens are shown as a coloured bar
chart so the framework remains LaTeX-free (unlike the original
``tam/tam.py``).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Environment defaults required by ``vla/cogactvla.py`` (read at import time).
# Set them BEFORE importing the project modules.
# ---------------------------------------------------------------------------
os.environ.setdefault("MSE", "0.5")
os.environ.setdefault("BALANCE", "0.1")
os.environ.setdefault("KD", "0.5")
# TRAIN_ROUTE controls which materialise function `vla/load.py` uses.
#   - "TRUE"  -> MoLE_VLA_model with Mixture-of-Layers / MoE Llama
#   - "FALSE" -> vanilla Prismatic Llama (recommended for visualisation
#                of the released CogACT/CogACT-Base checkpoint)
os.environ.setdefault("TRAIN_ROUTE", "FALSE")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from prismatic.models.vlms.prismatic import PrismaticVLM  # noqa: E402

try:
    from tam.tam import rank_guassian_filter  # noqa: E402
except Exception:  # pragma: no cover - tam folder may not be a package
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tam import rank_guassian_filter  # type: ignore  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_num_vision_patches(vlm) -> int:
    """Return number of vision patches inserted into the LLM sequence."""
    vb = vlm.vision_backbone
    if getattr(vb, "featurizer", None) is not None:
        return int(vb.featurizer.patch_embed.num_patches)
    if getattr(vb, "siglip_featurizer", None) is not None:
        return int(vb.siglip_featurizer.patch_embed.num_patches)
    if getattr(vb, "dino_featurizer", None) is not None:
        return int(vb.dino_featurizer.patch_embed.num_patches)
    raise ValueError("Could not infer num_patches from vision backbone")


def _pixel_values_to_device(pv, device):
    if isinstance(pv, torch.Tensor):
        return pv[None, ...].to(device)
    if isinstance(pv, dict):
        return {k: v[None, ...].to(device) for k, v in pv.items()}
    raise TypeError(f"Unsupported pixel_values type {type(pv)}")


@torch.inference_mode()
def run_vlm_prefill(
    model,
    image: Image.Image,
    instruction: str,
    output_attentions: bool = True,
) -> Tuple["torch.Tensor", "torch.Tensor", List[int]]:
    """Run a single VLM forward (prefill only) and return hidden states / attentions.

    Returns
    -------
    hidden_states : tuple of torch.Tensor
        ``(num_layers + 1)`` tensors of shape ``[1, S, D]``.  Index 0 is
        the embedding output, index ``-1`` is the final layer output.
    attentions : tuple of torch.Tensor or None
        ``num_layers`` tensors of shape ``[1, H, S, S]``.
    text_ids : list[int]
        The raw input_ids fed to the LLM (BOS + prompt + 29871 + EOS).
    """
    image_transform = model.vlm.vision_backbone.image_transform
    tokenizer = model.vlm.llm_backbone.tokenizer

    prompt_builder = model.vlm.get_prompt_builder()
    prompt_builder.add_turn(
        role="human",
        message=f"What action should the robot take to {instruction.lower()}?",
    )
    prompt_text = prompt_builder.get_prompt()

    input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(model.vlm.device)
    # Append the special trailing pair (' ' + EOS) used in `predict_action`.
    input_ids = torch.cat(
        [input_ids, torch.tensor([[29871, 2]], dtype=torch.long, device=input_ids.device)],
        dim=1,
    )

    pixel_values = _pixel_values_to_device(image_transform(image), model.vlm.device)
    autocast_dtype = model.vlm.llm_backbone.half_precision_dtype

    with torch.autocast("cuda", dtype=autocast_dtype, enabled=model.vlm.enable_mixed_precision_training):
        # Calling generate() with max_new_tokens=1 mirrors `predict_action`,
        # but we only need the prefill outputs (index 0 of every tuple).
        output = super(PrismaticVLM, model.vlm).generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            max_new_tokens=1,
            output_hidden_states=True,
            output_attentions=output_attentions,
            return_dict_in_generate=True,
        )

    prefill_hidden = output.hidden_states[0]  # tuple of tensors [1, S, D]
    prefill_attn = output.attentions[0] if output_attentions and output.attentions else None
    return prefill_hidden, prefill_attn, input_ids[0].cpu().tolist()


# ---------------------------------------------------------------------------
# Scoring methods
# ---------------------------------------------------------------------------
def _cross_attention_scores(hidden_last: torch.Tensor) -> torch.Tensor:
    """Dot-product attention from cognition Q to all KV.  Mirrors the
    helper used inside ``cogactvla.forward()``.
    """
    cog = hidden_last[:, -1:, :]  # [1, 1, D]
    d = hidden_last.shape[-1]
    scores = torch.matmul(cog, hidden_last.transpose(-2, -1)) / math.sqrt(d)
    return torch.softmax(scores, dim=-1).squeeze(0).squeeze(0)  # [S]


def _self_attention_scores(attn_layer: torch.Tensor) -> torch.Tensor:
    """Take row corresponding to cognition token from a layer's attention."""
    # attn_layer shape: [1, H, S, S]
    cog_row = attn_layer[0, :, -1, :]  # [H, S]
    return cog_row.mean(dim=0)         # [S]


def _lm_head_cam_scores(hidden_last: torch.Tensor, lm_head: torch.nn.Module, cls_id: int = 2) -> torch.Tensor:
    """Class activation map: per-token logit on the cognition class (EOS=2)."""
    logits = lm_head(hidden_last)              # [1, S, V]
    return logits[0, :, cls_id].clamp(min=0)   # [S]


def compute_relevance(
    hidden_states,
    attentions,
    model,
    method: str = "cross_attention",
    layer: int = -1,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute per-token relevance scores.

    Returns
    -------
    img_scores : np.ndarray of shape (num_patches,)
    txt_scores : np.ndarray of shape (text_len,)  -- excludes BOS
    bos_score  : float
    """
    num_patches = get_num_vision_patches(model.vlm)
    hidden_last = hidden_states[layer]  # [1, S, D]

    if method == "cross_attention":
        scores = _cross_attention_scores(hidden_last)
    elif method == "self_attention":
        if attentions is None:
            raise RuntimeError("self_attention requested but no attentions were captured.")
        scores = _self_attention_scores(attentions[layer])
    elif method == "lm_head_cam":
        lm_head = model.vlm.llm_backbone.llm.lm_head
        scores = _lm_head_cam_scores(hidden_last, lm_head, cls_id=2)
    else:
        raise ValueError(f"Unknown method: {method}")

    scores_np = scores.detach().cpu().float().numpy()
    bos_score = float(scores_np[0])
    img_scores = scores_np[1 : 1 + num_patches]
    txt_scores = scores_np[1 + num_patches :]
    return img_scores, txt_scores, bos_score


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _normalise(arr: np.ndarray) -> np.ndarray:
    rng = arr.max() - arr.min()
    if rng < 1e-8:
        return np.zeros_like(arr)
    return (arr - arr.min()) / rng


def render_visualisation(
    image: Image.Image,
    img_scores: np.ndarray,
    txt_scores: np.ndarray,
    text_tokens: Sequence[str],
    instruction: str,
    method_name: str,
    save_path: str,
    smooth: bool = True,
    overlay_alpha: float = 0.5,
) -> None:
    """Render the heatmap overlay + text relevance bar chart."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    n = len(img_scores)
    side = int(math.isqrt(n))
    if side * side != n:
        raise ValueError(
            f"num_patches={n} is not a perfect square; cannot reshape into a 2D grid."
        )

    img_map = img_scores.reshape(side, side).astype(np.float32)
    if smooth:
        img_map = rank_guassian_filter(img_map, 3)
    img_map = _normalise(img_map)
    img_map_u8 = (img_map * 255).astype(np.uint8)

    heat_bgr = cv2.applyColorMap(img_map_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    img_np = np.array(image.convert("RGB"))
    h, w = img_np.shape[:2]
    heat_resized = cv2.resize(heat_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    overlay = cv2.addWeighted(img_np, 1 - overlay_alpha, heat_resized, overlay_alpha, 0)

    txt_norm = _normalise(txt_scores)

    fig = plt.figure(figsize=(15, 7))
    gs = GridSpec(2, 2, height_ratios=[3, 1], figure=fig, hspace=0.35, wspace=0.05)

    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(img_np)
    ax_img.set_title("Input image", fontsize=12)
    ax_img.axis("off")

    ax_heat = fig.add_subplot(gs[0, 1])
    ax_heat.imshow(overlay)
    ax_heat.set_title(f"Vision-token attention ({method_name})", fontsize=12)
    ax_heat.axis("off")

    ax_txt = fig.add_subplot(gs[1, :])
    colors = plt.cm.jet(txt_norm)
    ax_txt.bar(range(len(text_tokens)), txt_norm, color=colors)
    ax_txt.set_xticks(range(len(text_tokens)))
    ax_txt.set_xticklabels(text_tokens, rotation=45, ha="right", fontsize=8)
    ax_txt.set_ylim(0, 1.05)
    ax_txt.set_ylabel("Relevance (norm.)")
    ax_txt.set_title(
        f'Per-text-token relevance to cognition feature  |  prompt: "{instruction}"',
        fontsize=11,
    )

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------
def decode_text_tokens(model, input_ids: List[int]) -> List[str]:
    """Decode the post-BOS tokens into readable strings (EOS shown as <COG>)."""
    tokenizer = model.vlm.llm_backbone.tokenizer
    out = []
    for tid in input_ids[1:]:
        if tid == 2:
            out.append("<COG>")
        else:
            out.append(tokenizer.decode([tid]).replace("\n", "\\n").strip() or " ")
    return out


def visualize_mole_vla(
    model,
    image: Image.Image,
    instruction: str,
    save_dir: str = "vis_mole",
    methods: Sequence[str] = ("cross_attention", "self_attention", "lm_head_cam"),
    layer: int = -1,
    overlay_alpha: float = 0.5,
) -> Dict[str, str]:
    """Run all requested methods and dump one figure per method.

    Parameters
    ----------
    model : CogACT
        Loaded via ``vla.load_vla(...)``.
    image : PIL.Image
        Input observation.
    instruction : str
        Natural-language task description (same one used at inference).
    save_dir : str
        Output directory for the rendered images.
    methods : sequence of str
        Subset of ``{"cross_attention", "self_attention", "lm_head_cam"}``.
    layer : int
        Which LLM layer to use.  ``-1`` = final layer (recommended).
    """
    need_attn = "self_attention" in methods
    hidden, attn, input_ids = run_vlm_prefill(model, image, instruction, output_attentions=need_attn)
    text_tokens = decode_text_tokens(model, input_ids)

    out_paths: Dict[str, str] = {}
    for m in methods:
        img_s, txt_s, _ = compute_relevance(hidden, attn, model, method=m, layer=layer)
        save_path = os.path.join(save_dir, f"{m}.jpg")
        render_visualisation(
            image=image,
            img_scores=img_s,
            txt_scores=txt_s,
            text_tokens=text_tokens,
            instruction=instruction,
            method_name=m,
            save_path=save_path,
            overlay_alpha=overlay_alpha,
        )
        out_paths[m] = save_path
        print(f"[visualize_mole_vla] saved -> {save_path}")
    return out_paths


__all__ = [
    "get_num_vision_patches",
    "run_vlm_prefill",
    "compute_relevance",
    "decode_text_tokens",
    "render_visualisation",
    "visualize_mole_vla",
]
