"""Replacements for the operations MLX does not have.

Ports the ``grid_sample``, ``interpolate`` and ``index_add_`` used by the torch version.
Axis-aligned grids (cropping to the occupancy range, cropping the map, upsampling) are done **separably, as one 1D
interpolation matrix multiplied per axis**: bilinear/trilinear interpolation is a composition of per-axis linear
interpolation, so the result is the same and it reduces to a matmul with no gather.
Only arbitrary coordinates (the sampling points of deformable attention) use gather-based bilinear sampling.

Every tensor layout is channel-last (NHWC / NDHWC).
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


# ----------------------------------------------------------------------------- separable interpolation matrices

def _matrix_from_index(src_idx: np.ndarray, src_size: int, clamp_hi: bool) -> np.ndarray:
    """Per-target (real valued) source index → [target, source] linear interpolation matrix. Out of range is 0 (zeros padding)."""
    src_idx = np.asarray(src_idx, dtype=np.float64)
    x0 = np.floor(src_idx)
    w1 = src_idx - x0
    x1 = x0 + 1
    if clamp_hi:  # the F.interpolate way: hold the upper neighbour at the last cell
        x1 = np.minimum(x1, src_size - 1)
    m = np.zeros((len(src_idx), src_size), dtype=np.float32)
    for i in range(len(src_idx)):
        if 0 <= x0[i] < src_size:
            m[i, int(x0[i])] += 1.0 - w1[i]
        if 0 <= x1[i] < src_size:
            m[i, int(x1[i])] += w1[i]
    return m


def interp_matrix_align_corners(src_size: int, dst_size: int) -> np.ndarray:
    """One axis of ``Upsample(mode=bilinear, align_corners=True)``."""
    if dst_size == 1:
        return _matrix_from_index(np.zeros(1), src_size, True)
    idx = np.arange(dst_size) * (src_size - 1) / (dst_size - 1)
    return _matrix_from_index(idx, src_size, True)


def interp_matrix_half_pixel(src_size: int, dst_size: int) -> np.ndarray:
    """One axis of ``F.interpolate(mode=trilinear/bilinear, align_corners=False)`` (negatives clamped to 0)."""
    idx = (np.arange(dst_size) + 0.5) * (src_size / dst_size) - 0.5
    idx = np.maximum(idx, 0.0)
    return _matrix_from_index(idx, src_size, True)


def interp_matrix_from_norm(norm: np.ndarray, src_size: int, align_corners: bool = True) -> np.ndarray:
    """One axis of ``grid_sample`` normalized coordinates ([-1, 1]) → interpolation matrix."""
    norm = np.asarray(norm, dtype=np.float64)
    if align_corners:
        idx = (norm + 1) / 2 * (src_size - 1)
    else:
        idx = ((norm + 1) * src_size - 1) / 2
    return _matrix_from_index(idx, src_size, False)


def apply_matrix(x: mx.array, m: mx.array, axis: int) -> mx.array:
    """Multiply axis ``axis`` of ``x`` (length S) by a [T, S] matrix, turning it into length T."""
    moved = mx.moveaxis(x, axis, -1)
    out = moved @ m.T.astype(moved.dtype)
    return mx.moveaxis(out, -1, axis)


# ----------------------------------------------------------------------------- bilinear sampling at arbitrary coordinates

def bilinear_sample(value: mx.array, grid: mx.array, align_corners: bool = False) -> mx.array:
    """``F.grid_sample(mode=bilinear, padding_mode=zeros)``: value [N, H, W, C], grid [N, P, 2] (x, y ∈ [-1, 1]) → [N, P, C]."""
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


def ms_deform_attn(value: mx.array, spatial_shapes, sampling_locations: mx.array, attention_weights: mx.array) -> mx.array:
    """The same computation as ``multi_scale_deformable_attn_pytorch`` (fp32).

    value [bs, num_value, heads, dim] · sampling_locations [bs, nq, heads, levels, points, 2] (0~1) ·
    attention_weights [bs, nq, heads, levels, points] → [bs, nq, heads*dim]
    """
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


# ----------------------------------------------------------------------------- voxel pooling

def voxel_pool_depth(img_feats: mx.array, img_depth: mx.array, point_index: np.ndarray, ranks: np.ndarray,
                     image_index: np.ndarray, X: int, Y: int, Z: int) -> mx.array:
    """The same computation as ``_voxel_pool_depth_torch``: for every valid frustum point, add ``feat[img, h, w] * depth[img, h, w, d]`` into its voxel.

    img_feats [N_img, H, W, C] · img_depth [N_img, H, W, D] (softmax) · point_index [P] (d*H*W + h*W + w within one image) ·
    ranks [P] (x*Y*Z + y*Z + z) · image_index [P]. The sum over cameras (sweeps) is done here too → [Z, Y, X, C] fp32.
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
