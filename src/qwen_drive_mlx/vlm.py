"""mlx-vlm 의 Qwen-Drive VLM 에서 인식 헤드·플래너가 먹는 것을 뽑는다.

torch 판 ``QwenDrivePerception.taps`` / ``QwenDriveForPlanning._prefill`` 에 해당:
  * 비전 타워 합치기(merger) **직전** 패치 특징에 merger.norm 을 건 것 → ``img_vit_feats`` [N, H, W, 1024]
  * 언어 모델 마지막 층 + 최종 norm 의 은닉 중 이미지 토큰 자리 → ``img_llm_feats`` [N, H/2, W/2, 2560]
  * 전체 어텐션 층(4층마다 하나, 8개)의 rotary 적용 후 K/V 캐시 → 플래너의 scene cache, [B, S, kv_heads, head_dim]
  * 마지막 토큰의 mRoPE 위치(anchor [3, B]) — 플래너 웨이포인트 토큰이 그 다음 위치를 이어 쓴다

입력(input_ids · pixel_values · image_grid_thw)은 torch 판 프로세서(PerceptionProcessor · QwenDriveProcessor)가 만든 것을
numpy 로 넘긴다 — 토큰 배열과 패치 순서가 HF 와 같아야 하므로 프로세서는 공유한다.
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

    # ------------------------------------------------------------------ 비전
    def vision(self, pixel_values: mx.array, grid_thw: mx.array) -> tuple[mx.array, mx.array]:
        """qwen3_vl VisionModel.__call__ 을 풀어 쓴 것 — (merger 출력 [T, 2560], merger.norm(합치기 전) [P, 1024])."""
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
        """프롬프트를 한 번 읽는다. 반환 dict: cache · hidden(최종 norm 뒤, [1, S, 2560]) · patches · position_ids · logits(마지막 토큰)."""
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

    # ------------------------------------------------------------------ 인식 탭
    def perception_taps(self, input_ids, pixel_values, image_grid_thw, num_cams: int) -> tuple[np.ndarray, np.ndarray]:
        """torch ``QwenDrivePerception.taps`` 와 같은 (img_vit_feats [N, H, W, 1024], img_llm_feats [N, H/2, W/2, 2560]) — numpy fp32."""
        pre = self.prefill(input_ids, pixel_values, image_grid_thw)
        ids = np.asarray(input_ids).reshape(-1)
        thw = np.asarray(image_grid_thw)
        gh, gw = int(thw[-1, 1]), int(thw[-1, 2])
        tokens_per_img = gh // 2 * gw // 2
        # HF 의 hidden_states[-1] 은 이미 최종 norm 을 거친 값인데(logits == lm_head(hidden_states[-1]) 로 확인, 9/14),
        # torch 판 QwenDrivePerception.taps 는 거기에 language_model.norm 을 한 번 더 건다. 헤드는 그 "두 번 norm" 값으로
        # 학습·검증됐으므로 여기서도 똑같이 한 번 더 건다.
        hidden = np.array(self.lm.model.norm(pre["hidden"])[0].astype(mx.float32))
        llm = hidden[ids == self.image_token_id][-num_cams * tokens_per_img:].reshape(num_cams, gh // 2, gw // 2, -1)
        patches = np.array(pre["patches"].astype(mx.float32))
        feats, offset = [], 0
        for _, h_, w_ in thw.tolist():
            cur = patches[offset : offset + h_ * w_]
            feats.append(cur.reshape(h_ // 2, w_ // 2, 2, 2, -1).transpose(0, 2, 1, 3, 4).reshape(h_, w_, -1))
            offset += h_ * w_
        return np.stack(feats[-num_cams:]), llm

    # ------------------------------------------------------------------ 플래너용
    def scene_cache(self, cache) -> list[tuple[mx.array, mx.array]]:
        """전체 어텐션 층의 (keys, values) — torch ``_scene_cache`` 배치 [B, S, kv_heads, head_dim]."""
        out = []
        for i in self.full_attention_layers:
            k, v = cache[i].state
            out.append((k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)))
        return out

    def generate_closed_turn(self, pre: dict, terminators: list[int], closing: list[int], max_new_tokens: int, min_new_tokens: int) -> list[int]:
        """탐욕 생성으로 assistant 턴을 만들고, 캐시를 학습 때와 같은 턴 끝(``<|im_end|>``+개행)까지 채운다.
        torch ``_prefill_with_reasoning`` 과 같다. 반환: 생성된 내용 토큰(터미네이터 전까지)."""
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
        """마지막 프롬프트 토큰의 mRoPE 위치 [3, B] (+ 그 뒤에 붙인 토큰 수)."""
        return np.array(pre["position_ids"][:, :, -1]).astype(np.int64) + extra
