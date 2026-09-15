"""MLX port of the Qwen-Drive perception head, written because 3D convolution runs 3x faster here than on torch MPS (2026-09-14).

Usage: ``model = load_model(".../perception", dtype=mx.bfloat16)`` then ``model(img_vit_feats, img_llm_feats, img_meta)``.
The VLM taps (the two features) are exactly what the torch ``QwenDrivePerception.infer`` produced, passed over as numpy → mx.
"""

from .loader import load_config, load_model
from .model import BEVFormerModelV2, decode_boxes

__all__ = ["load_config", "load_model", "BEVFormerModelV2", "decode_boxes"]
