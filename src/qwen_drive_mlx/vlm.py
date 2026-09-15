"""Takes what the perception head and the planner consume out of the mlx-vlm Qwen-Drive VLM.

Corresponds to the torch ``QwenDrivePerception.taps`` / ``QwenDriveForPlanning._prefill``:
  * the patch features **just before** the vision tower merger, with merger.norm applied → ``img_vit_feats`` [N, H, W, 1024]
  * the image token slots of the hidden states of the last language model layer + final norm → ``img_llm_feats`` [N, H/2, W/2, 2560]
  * the K/V cache of the full attention layers (one every 4 layers, 8 of them) after rotary → the scene cache of the planner, [B, S, kv_heads, head_dim]
  * the mRoPE position of the last token (anchor [3, B]); the planner waypoint tokens continue from the position after it

The inputs (input_ids · pixel_values · image_grid_thw) are what the torch processors (PerceptionProcessor ·
QwenDriveProcessor) produced, passed over as numpy; the processors are shared because the token layout and the patch
order have to match HF.
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

__all__ = ["QwenDriveVLM"]


class QwenDriveVLM:
    def __init__(self, path: str | Path):
        from mlx_vlm import load
        self.model, self.processor = load(str(path))
        self.lm = self.model.language_model
        self.vt = self.model.vision_tower
        self.image_token_id = self.model.config.image_token_index
        self.video_token_id = self.model.config.video_token_index
        self.full_attention_layers = [i for i, layer in enumerate(self.lm.model.layers) if not layer.is_linear]
        mx.eval(self.model.parameters())

    # ------------------------------------------------------------------ vision
    def vision(self, pixel_values: mx.array, grid_thw: mx.array) -> tuple[mx.array, mx.array]:
        """qwen3_vl VisionModel.__call__ written out: (merger output [T, 2560], merger.norm(before merging) [P, 1024])."""
        vt = self.vt
        h = vt.patch_embed(pixel_values.astype(vt.patch_embed.proj.weight.dtype))
        h = h + vt.fast_pos_embed_interpolate(grid_thw)
        rot = vt.rot_pos_emb(grid_thw)
        n = h.shape[0]
        h = h.reshape(n, -1)
        rot = rot.reshape(n, -1)
        cu = mx.concatenate([mx.repeat(grid_thw[i, 1] * grid_thw[i, 2], grid_thw[i, 0]) for i in range(grid_thw.shape[0])])
        cu = mx.pad(mx.cumsum(cu.astype(mx.int32), axis=0), (1, 0), mode="constant", constant_values=0)
        for blk in vt.blocks:
            h = blk(h, cu_seqlens=cu, rotary_pos_emb=rot)
        return vt.merger(h), vt.merger.norm(h)

    # ------------------------------------------------------------------ prefill
    def prefill(self, input_ids: np.ndarray, pixel_values: np.ndarray, image_grid_thw: np.ndarray, want_logits: bool = False):
        """Reads the prompt once. Returns a dict: cache · hidden (after the final norm, [1, S, 2560]) · patches · position_ids · logits (last token)."""
        ids = mx.array(np.asarray(input_ids, np.int64)).astype(mx.int32)
        if ids.ndim == 1:
            ids = ids[None]
        pv = mx.array(np.asarray(pixel_values, np.float32))
        thw = mx.array(np.asarray(image_grid_thw, np.int64)).astype(mx.int32)
        merged, patches = self.vision(pv, thw)
        emb = self.lm.model.embed_tokens(ids)
        emb, _ = self.model.merge_input_ids_with_image_features(merged, emb, ids, self.image_token_id, self.video_token_id)
        pos, deltas = self.lm.get_rope_index(ids, thw, None, None)
        self.lm._position_ids = pos
        self.lm._rope_deltas = deltas
        cache = self.lm.make_cache()
        out = self.lm(ids, inputs_embeds=emb, cache=cache, return_hidden=True, skip_logits=not want_logits)
        hidden = out.hidden_states[-1]
        logits = out.logits[:, -1, :] if want_logits else None
        mx.eval(hidden, *( [logits] if logits is not None else [] ), patches)
        return {"cache": cache, "hidden": hidden, "patches": patches, "position_ids": pos, "logits": logits, "ids": ids}

    # ------------------------------------------------------------------ perception taps
    def perception_taps(self, input_ids, pixel_values, image_grid_thw, num_cams: int) -> tuple[np.ndarray, np.ndarray]:
        """The same (img_vit_feats [N, H, W, 1024], img_llm_feats [N, H/2, W/2, 2560]) as the torch ``QwenDrivePerception.taps``, in numpy fp32."""
        pre = self.prefill(input_ids, pixel_values, image_grid_thw)
        ids = np.asarray(input_ids).reshape(-1)
        thw = np.asarray(image_grid_thw)
        gh, gw = int(thw[-1, 1]), int(thw[-1, 2])
        tokens_per_img = gh // 2 * gw // 2
        # HF's hidden_states[-1] has already been through the final norm (confirmed 9/14: logits == lm_head(hidden_states[-1])),
        # but the torch QwenDrivePerception.taps applies language_model.norm to it once more. The head was trained and
        # validated on that "normed twice" value, so apply it once more here as well.
        hidden = np.array(self.lm.model.norm(pre["hidden"])[0].astype(mx.float32))
        llm = hidden[ids == self.image_token_id][-num_cams * tokens_per_img:].reshape(num_cams, gh // 2, gw // 2, -1)
        patches = np.array(pre["patches"].astype(mx.float32))
        feats, offset = [], 0
        for _, h_, w_ in thw.tolist():
            cur = patches[offset : offset + h_ * w_]
            feats.append(cur.reshape(h_ // 2, w_ // 2, 2, 2, -1).transpose(0, 2, 1, 3, 4).reshape(h_, w_, -1))
            offset += h_ * w_
        return np.stack(feats[-num_cams:]), llm

    # ------------------------------------------------------------------ for the planner
    def scene_cache(self, cache) -> list[tuple[mx.array, mx.array]]:
        """(keys, values) of the full attention layers, in the torch ``_scene_cache`` layout [B, S, kv_heads, head_dim]."""
        out = []
        for i in self.full_attention_layers:
            k, v = cache[i].state
            out.append((k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)))
        return out

    def generate_closed_turn(self, pre: dict, terminators: list[int], closing: list[int], max_new_tokens: int, min_new_tokens: int) -> list[int]:
        """Greedily generates the assistant turn and fills the cache up to the same end of turn as in training (``<|im_end|>`` + newline).
        Same as the torch ``_prefill_with_reasoning``. Returns: the generated content tokens (up to the terminator)."""
        logits = pre["logits"]
        cache = pre["cache"]
        content: list[int] = []
        fed_after_prompt = 0
        for step in range(max_new_tokens):
            if step < min_new_tokens:
                logits = mx.array(logits)
                for t in terminators:
                    logits[:, t] = -1e9
            tok = int(mx.argmax(logits, axis=-1)[0])
            if tok in terminators:
                break
            content.append(tok)
            out = self.lm(mx.array([[tok]]), cache=cache)
            fed_after_prompt += 1
            logits = out.logits[:, -1, :]
            mx.eval(logits)
        closed = content + closing
        pending = closed[fed_after_prompt:]
        if pending:
            out = self.lm(mx.array([pending]), cache=cache, skip_logits=True)
            mx.eval(cache[self.full_attention_layers[-1]].keys)
        return content

    def anchor(self, pre: dict, extra: int = 0) -> np.ndarray:
        """The mRoPE position [3, B] of the last prompt token (+ the number of tokens appended after it)."""
        return np.array(pre["position_ids"][:, :, -1]).astype(np.int64) + extra
