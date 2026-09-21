"""MLX 에 없는 연산의 대체 구현.

torch 판이 쓰는 ``grid_sample``·``interpolate``·``index_add_`` 를 MLX 로 옮긴다.
축에 정렬된 격자(점유 범위 잘라내기·지도 자르기·업샘플)는 **축마다 1차 보간 행렬을 곱하는 분리형**으로 푼다 —
쌍선형/삼선형 보간은 축별 선형 보간의 합성이라 결과가 같고, gather 없이 matmul 로 끝난다.
임의 좌표(변형 어텐션의 샘플링 점)만 gather 기반 쌍선형 샘플링을 쓴다.

텐서 배치는 전부 채널 마지막(NHWC / NDHWC).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

__all__ = [
    "interp_matrix_align_corners",
    "interp_matrix_half_pixel",
    "interp_matrix_from_norm",
    "apply_matrix",
    "bilinear_sample",
    "ms_deform_attn",
    "voxel_pool_depth",
    "inverse_sigmoid",
]


# ----------------------------------------------------------------------------- 분리형 보간 행렬

def _matrix_from_index(src_idx: np.ndarray, src_size: int, clamp_hi: bool) -> np.ndarray:
    """목표 위치마다의 (실수) 원본 인덱스 → [target, source] 선형 보간 행렬. 범위 밖은 0 (zeros padding)."""
    src_idx = np.asarray(src_idx, dtype=np.float64)
    x0 = np.floor(src_idx)
    w1 = src_idx - x0
    x1 = x0 + 1
    if clamp_hi:  # F.interpolate 방식: 위쪽 이웃을 마지막 칸으로 붙든다
        x1 = np.minimum(x1, src_size - 1)
    m = np.zeros((len(src_idx), src_size), dtype=np.float32)
    for i in range(len(src_idx)):
        if 0 <= x0[i] < src_size:
            m[i, int(x0[i])] += 1.0 - w1[i]
        if 0 <= x1[i] < src_size:
            m[i, int(x1[i])] += w1[i]
    return m


def interp_matrix_align_corners(src_size: int, dst_size: int) -> np.ndarray:
    """``Upsample(mode=bilinear, align_corners=True)`` 의 한 축."""
    if dst_size == 1:
        return _matrix_from_index(np.zeros(1), src_size, True)
    idx = np.arange(dst_size) * (src_size - 1) / (dst_size - 1)
    return _matrix_from_index(idx, src_size, True)


def interp_matrix_half_pixel(src_size: int, dst_size: int) -> np.ndarray:
    """``F.interpolate(mode=trilinear/bilinear, align_corners=False)`` 의 한 축 (음수는 0 으로)."""
    idx = (np.arange(dst_size) + 0.5) * (src_size / dst_size) - 0.5
    idx = np.maximum(idx, 0.0)
    return _matrix_from_index(idx, src_size, True)


def interp_matrix_from_norm(norm: np.ndarray, src_size: int, align_corners: bool = True) -> np.ndarray:
    """``grid_sample`` 의 정규화 좌표([-1, 1]) 한 축 → 보간 행렬."""
    norm = np.asarray(norm, dtype=np.float64)
    if align_corners:
        idx = (norm + 1) / 2 * (src_size - 1)
    else:
        idx = ((norm + 1) * src_size - 1) / 2
    return _matrix_from_index(idx, src_size, False)


def apply_matrix(x: mx.array, m: mx.array, axis: int) -> mx.array:
    """``x`` 의 ``axis`` 축(길이 S)에 [T, S] 행렬을 곱해 길이 T 로 바꾼다."""
    moved = mx.moveaxis(x, axis, -1)
    out = moved @ m.T.astype(moved.dtype)
    return mx.moveaxis(out, -1, axis)


# ----------------------------------------------------------------------------- 임의 좌표 쌍선형 샘플링

def bilinear_sample(value: mx.array, grid: mx.array, align_corners: bool = False) -> mx.array:
    """``F.grid_sample(mode=bilinear, padding_mode=zeros)`` — value [N, H, W, C], grid [N, P, 2] (x, y ∈ [-1, 1]) → [N, P, C]."""
    n, h, w, c = value.shape
    gx, gy = grid[..., 0], grid[..., 1]
    if align_corners:
        ix = (gx + 1) / 2 * (w - 1)
        iy = (gy + 1) / 2 * (h - 1)
    else:
        ix = ((gx + 1) * w - 1) / 2
        iy = ((gy + 1) * h - 1) / 2
    x0 = mx.floor(ix)
    y0 = mx.floor(iy)
    x1 = x0 + 1
    y1 = y0 + 1
    wx1 = ix - x0
    wx0 = 1 - wx1
    wy1 = iy - y0
    wy0 = 1 - wy1
    flat = value.reshape(n, h * w, c)

    def gather(xi, yi, wt):
        valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        idx = (mx.clip(yi, 0, h - 1) * w + mx.clip(xi, 0, w - 1)).astype(mx.int32)
        g = mx.take_along_axis(flat, idx[..., None], axis=1)
        return g * (wt * valid)[..., None]

    return gather(x0, y0, wx0 * wy0) + gather(x1, y0, wx1 * wy0) + gather(x0, y1, wx0 * wy1) + gather(x1, y1, wx1 * wy1)


def _deform_level_fn(h: int, w: int, nq: int, points: int):
    """한 해상도 층의 이중선형 샘플링 + 가중 합. 모양(h·w·nq·points)마다 한 번 컴파일해 둔다.

    v [B, h*w, dim] (원래 dtype) · loc [B, nq*P, 2] (0~1, fp32) · aw [B, nq*P] (어텐션 가중치, fp32) → [B, nq, dim] fp32
    """
    def f(v, loc, aw):
        ix = loc[..., 0] * w - 0.5                     # F.grid_sample(align_corners=False) 의 픽셀 좌표
        iy = loc[..., 1] * h - 0.5
        x0 = mx.floor(ix)
        y0 = mx.floor(iy)
        wx1 = ix - x0
        wy1 = iy - y0
        wx0 = 1 - wx1
        wy0 = 1 - wy1
        acc = None
        for xi, yi, cw in ((x0, y0, wx0 * wy0), (x0 + 1, y0, wx1 * wy0), (x0, y0 + 1, wx0 * wy1), (x0 + 1, y0 + 1, wx1 * wy1)):
            valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)                 # padding_mode=zeros
            idx = (mx.clip(yi, 0, h - 1) * w + mx.clip(xi, 0, w - 1)).astype(mx.int32)
            g = mx.take_along_axis(v, idx[..., None], axis=1).astype(mx.float32)   # bf16 값을 그대로 모은 뒤 fp32 로 — 값은 동일, 바이트는 절반
            term = g * (cw * valid * aw)[..., None]
            acc = term if acc is None else acc + term
        return acc.reshape(acc.shape[0], nq, points, acc.shape[-1]).sum(axis=2)
    return mx.compile(f)


_deform_level_cache: dict = {}
LEGACY_DEFORM = False      # True 면 2026-09-14 구현(bilinear_sample + concat) — A/B·회귀 검사용


def ms_deform_attn_legacy(value: mx.array, spatial_shapes, sampling_locations: mx.array, attention_weights: mx.array) -> mx.array:
    """9/14 구현. 값을 fp32 로 올린 뒤 층마다 bilinear_sample → concat → 가중합. (실차 프레임 인코더 6층 250 ms)"""
    out_dtype = value.dtype
    bs, _, heads, dim = value.shape
    _, nq, _, levels, points, _ = sampling_locations.shape
    value = value.astype(mx.float32)
    grids = (2 * sampling_locations - 1).astype(mx.float32)
    sampled = []
    start = 0
    for lvl, (h, w) in enumerate(spatial_shapes):
        h, w = int(h), int(w)
        v = value[:, start : start + h * w]
        start += h * w
        v = v.transpose(0, 2, 1, 3).reshape(bs * heads, h, w, dim)
        g = grids[:, :, :, lvl].transpose(0, 2, 1, 3, 4).reshape(bs * heads, nq * points, 2)
        sampled.append(bilinear_sample(v, g).reshape(bs * heads, nq, points, dim))
    s = mx.concatenate(sampled, axis=2)                                          # [bs*heads, nq, L*P, dim]
    wgt = attention_weights.astype(mx.float32).transpose(0, 2, 1, 3, 4).reshape(bs * heads, nq, levels * points, 1)
    out = (s * wgt).sum(axis=2)                                                  # [bs*heads, nq, dim]
    return out.reshape(bs, heads, nq, dim).transpose(0, 2, 1, 3).reshape(bs, nq, heads * dim).astype(out_dtype)


def ms_deform_attn(value: mx.array, spatial_shapes, sampling_locations: mx.array, attention_weights: mx.array) -> mx.array:
    """``multi_scale_deformable_attn_pytorch`` 와 같은 계산 (fp32 누산).

    value [bs, num_value, heads, dim] · sampling_locations [bs, nq, heads, levels, points, 2] (0~1) ·
    attention_weights [bs, nq, heads, levels, points] → [bs, nq, heads*dim]

    2026-09-17: 층마다 mx.compile 한 함수로 — 코너 가중치·어텐션 가중치를 한 번에 곱해 concat 없이 누적하고, 값은 원래 dtype 으로
    gather 한 뒤 fp32 로 올린다(같은 값). 실차 프레임 인코더 6층 250 → 111 ms. 진짜 fp32 에서 옛 구현과 최대차 <1e-4(반올림 순서).
    """
    if LEGACY_DEFORM:
        return ms_deform_attn_legacy(value, spatial_shapes, sampling_locations, attention_weights)
    out_dtype = value.dtype
    bs, _, heads, dim = value.shape
    _, nq, _, levels, points, _ = sampling_locations.shape
    wgt = attention_weights.astype(mx.float32).transpose(0, 2, 1, 3, 4).reshape(bs * heads, nq, levels, points)
    locs = sampling_locations.astype(mx.float32)
    out = None
    start = 0
    for lvl, (h, w) in enumerate(spatial_shapes):
        h, w = int(h), int(w)
        v = value[:, start : start + h * w].transpose(0, 2, 1, 3).reshape(bs * heads, h * w, dim)
        start += h * w
        loc = locs[:, :, :, lvl].transpose(0, 2, 1, 3, 4).reshape(bs * heads, nq * points, 2)
        aw = wgt[:, :, lvl].reshape(bs * heads, nq * points)
        key = (h, w, nq, points)
        fn = _deform_level_cache.get(key)
        if fn is None:
            fn = _deform_level_cache[key] = _deform_level_fn(h, w, nq, points)
        o = fn(v, loc, aw)
        out = o if out is None else out + o
    return out.reshape(bs, heads, nq, dim).transpose(0, 2, 1, 3).reshape(bs, nq, heads * dim).astype(out_dtype)


# ----------------------------------------------------------------------------- 복셀 풀링

def voxel_pool_depth(img_feats: mx.array, img_depth: mx.array, point_index: np.ndarray, ranks: np.ndarray,
                     image_index: np.ndarray, X: int, Y: int, Z: int) -> mx.array:
    """``_voxel_pool_depth_torch`` 와 같은 계산: 유효한 절두체 점마다 ``feat[img, h, w] * depth[img, h, w, d]`` 를 복셀에 더한다.

    img_feats [N_img, H, W, C] · img_depth [N_img, H, W, D] (softmax) · point_index [P] (한 이미지 안 d*H*W + h*W + w) ·
    ranks [P] (x*Y*Z + y*Z + z) · image_index [P]. 카메라(sweep) 합은 여기서 같이 한다 → [Z, Y, X, C] fp32.
    """
    n_img, h, w, c = img_feats.shape
    d = img_depth.shape[-1]
    out = mx.zeros((X * Y * Z, c), dtype=mx.float32)
    feats = img_feats.reshape(n_img, h * w, c).astype(mx.float32)
    depth = img_depth.reshape(n_img, h * w, d).astype(mx.float32)
    for img in range(n_img):
        sel = image_index == img
        if not sel.any():
            continue
        p = point_index[sel]
        di = p // (h * w)
        hw = p % (h * w)
        f = feats[img][mx.array(hw.astype(np.int32))]                                     # [P, C]
        dep = depth[img][mx.array(hw.astype(np.int32)), mx.array(di.astype(np.int32))]    # [P]
        out = out.at[mx.array(ranks[sel].astype(np.int32))].add(f * dep[:, None])
    vol = out.reshape(X, Y, Z, c)
    return vol.transpose(2, 1, 0, 3)                                                       # [Z, Y, X, C]


def inverse_sigmoid(x: mx.array, eps: float = 1e-5) -> mx.array:
    x = mx.clip(x, 0, 1)
    x1 = mx.maximum(x, eps)
    x2 = mx.maximum(1 - x, eps)
    return mx.log(x1 / x2)
