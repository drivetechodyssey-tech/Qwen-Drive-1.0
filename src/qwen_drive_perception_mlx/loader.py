"""Checkpoint (``perception/model.safetensors``) → MLX model.

The keys are the same as in the torch version, so they load by name; only the Conv weights change layout:
  Conv2d  torch [O, I, kH, kW]     → MLX [O, kH, kW, I]
  Conv3d  torch [O, I, kD, kH, kW] → MLX [O, kD, kH, kW, I]
  ConvTranspose2d torch [I, O, kH, kW] → MLX [O, kH, kW, I]
The ``num_batches_tracked`` of BatchNorm is dropped.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from .model import BEVFormerModelV2

__all__ = ["load_config", "load_model", "get_submodule"]


def load_config(model_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(**json.loads((Path(model_dir) / "config.json").read_text()))


def get_submodule(root, path: str):
    mod = root
    for seg in path.split("."):
        mod = mod[int(seg)] if isinstance(mod, (list, tuple)) else getattr(mod, seg)
    return mod


def convert_state(model: nn.Module, state: dict) -> list[tuple[str, mx.array]]:
    items = []
    for key, val in state.items():
        if key.endswith("num_batches_tracked"):
            continue
        name = key[len("bev_modeling."):] if key.startswith("bev_modeling.") else key
        parent, leaf = name.rsplit(".", 1)
        mod = get_submodule(model, parent)
        if leaf == "weight" and isinstance(mod, nn.ConvTranspose2d):
            val = val.transpose(1, 2, 3, 0)
        elif leaf == "weight" and isinstance(mod, nn.Conv2d):
            val = val.transpose(0, 2, 3, 1)
        elif leaf == "weight" and isinstance(mod, nn.Conv3d):
            val = val.transpose(0, 2, 3, 4, 1)
        items.append((name, val))
    return items


def load_model(model_dir: Path, dtype=mx.float32) -> BEVFormerModelV2:
    """``model_dir`` = ``Qwen-Drive-1.0-4B/perception``. Loads the weights, casts them to ``dtype`` and switches to eval mode."""
    model_dir = Path(model_dir)
    model = BEVFormerModelV2(load_config(model_dir))
    state = mx.load(str(model_dir / "model.safetensors"))
    model.load_weights(convert_state(model, state), strict=True)
    if dtype != mx.float32:
        model.set_dtype(dtype)
    model.eval()
    mx.eval(model.parameters())
    return model
