"""Qwen-Drive 인식 헤드의 MLX 판 — torch MPS 보다 3D 합성곱이 3배 빨라 이식했다(2026-09-14).

사용: ``model = load_model(".../perception", dtype=mx.bfloat16)`` 뒤 ``model(img_vit_feats, img_llm_feats, img_meta)``.
VLM 탭(두 특징)은 torch 판 ``QwenDrivePerception.infer`` 가 뽑던 그대로를 numpy → mx 로 넘긴다.
"""

from .loader import load_config, load_model
from .model import BEVFormerModelV2, decode_boxes

__all__ = ["load_config", "load_model", "BEVFormerModelV2", "decode_boxes"]
