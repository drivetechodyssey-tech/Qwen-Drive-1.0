"""MLX port of the Qwen-Drive perception head (BEVFormerModelV2).

The torch ``modeling_perception.py``, ``view_transform.py``, ``attention.py``, ``bev_encoder.py``,
``perception_transformer.py``, ``occ_refiner.py``, ``map_seg.py`` and ``heads.py`` are moved into one file. The module
tree and the attribute names are as in the torch version, so checkpoint keys line up unchanged (see ``loader.py``).

Layout convention: channel-last. 2D features [N, H, W, C], voxel volumes [B, Z, Y, X, C], sequences [bs, L, C].
Geometry (frustum unprojection, reference point projection, grid coordinates) is computed in fp32 with numpy, as in the
torch version, and cached; it is not redone per frame as long as the camera poses stay the same.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .layers import (
    BasicBlock, BatchNormEval, ConvModule, FFN, GroupNorm, Identity, LearnedPositionalEncoding, MultiheadAttention,
    ReLU, SimpleFPN, Softplus, run_seq, upsample_align_corners,
)
from .ops import apply_matrix, interp_matrix_from_norm, interp_matrix_half_pixel, inverse_sigmoid, ms_deform_attn, voxel_pool_depth

__all__ = ["BEVFormerModelV2", "decode_boxes"]


# ============================================================================= view transform (UVTR)

class _ASPPModule(nn.Module):
    def __init__(self, inplanes, planes, k, padding, dilation):
        super().__init__()
        self.atrous_conv = nn.Conv2d(inplanes, planes, kernel_size=k, stride=1, padding=padding, dilation=dilation, bias=False)
        self.bn = GroupNorm(32, planes)

    def __call__(self, x):
        return nn.relu(self.bn(self.atrous_conv(x)))


class ASPP(nn.Module):
    def __init__(self, inplanes, mid):
        super().__init__()
        self.aspp1 = _ASPPModule(inplanes, mid, 1, 0, 1)
        self.aspp2 = _ASPPModule(inplanes, mid, 3, 6, 6)
        self.aspp3 = _ASPPModule(inplanes, mid, 3, 12, 12)
        self.aspp4 = _ASPPModule(inplanes, mid, 3, 18, 18)
        self.global_avg_pool = [Identity(), nn.Conv2d(inplanes, mid, 1, bias=False), GroupNorm(32, mid), ReLU()]
        self.conv1 = nn.Conv2d(mid * 5, inplanes, 1, bias=False)
        self.bn1 = GroupNorm(32, inplanes)

    def __call__(self, x):
        n, h, w, _ = x.shape
        x5 = x.mean(axis=(1, 2), keepdims=True)                                   # AdaptiveAvgPool2d(1)
        x5 = run_seq(self.global_avg_pool[1:], x5)
        x5 = mx.broadcast_to(x5, (n, h, w, x5.shape[-1]))                        # interpolating 1×1 → H×W is replication
        x = mx.concatenate([self.aspp1(x), self.aspp2(x), self.aspp3(x), self.aspp4(x), x5], axis=-1)
        return nn.relu(self.bn1(self.conv1(x)))                                  # dropout is identity at inference


class DepthNet(nn.Module):
    def __init__(self, cin, mid, depth_channels, aspp_mid):
        super().__init__()
        self.reduce_conv = [nn.Conv2d(cin, mid, 3, stride=1, padding=1), GroupNorm(32, mid), ReLU()]
        self.depth_conv = [BasicBlock(mid, mid), BasicBlock(mid, mid), BasicBlock(mid, mid), ASPP(mid, aspp_mid),
                           nn.Conv2d(mid, depth_channels, 1)]

    def __call__(self, x):
        return run_seq(self.depth_conv, run_seq(self.reduce_conv, x))


class Uni3DVoxelPoolDepth(nn.Module):
    """Frustum unprojection + voxel pooling + 3 layers of 3D convolution. Output [B, Z, Y, X, C]."""

    def __init__(self, pc_range, voxel_size, voxel_shape, frustum_range, frustum_size, embed_dim=256, num_convs=3):
        super().__init__()
        self.pc_range = list(pc_range)
        self.voxel_size = list(voxel_size)
        self.voxel_shape = list(voxel_shape)                                     # [X, Y, Z]
        self.frustum_range = list(frustum_range)
        self.frustum_size = list(frustum_size)
        self.depth_dim = int((frustum_range[5] - frustum_range[2]) / frustum_size[2])
        self.conv_layer = [[nn.Conv3d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1, bias=True), BatchNormEval(embed_dim), ReLU()]
                           for _ in range(num_convs)]
        self.crop_frustum = False
        self._geom_cache = {}
        self._empty_cache = {}

    # --- geometry (numpy fp32, in the same order as the torch coord_preparing)
    def _frustum(self) -> np.ndarray:
        axes = [np.arange(self.frustum_range[i], self.frustum_range[i + 3], self.frustum_size[i], dtype=np.float32) for i in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)               # [W, H, D, 3]

    def prepare(self, lidar2img: np.ndarray, lidar2ego: np.ndarray) -> dict:
        """lidar2img [N, 4, 4] · lidar2ego [4, 4] → (image, point_index, ranks, coords) of the valid frustum points, plus their bounding box."""
        key = (lidar2img.astype(np.float32).tobytes(), lidar2ego.astype(np.float32).tobytes())
        if key in self._geom_cache:
            return self._geom_cache[key]
        frustum = self._frustum()
        w_, h_, d_ = frustum.shape[:3]
        pts = np.concatenate([frustum, np.ones_like(frustum[..., :1])], -1).reshape(-1, 4).astype(np.float32)
        pts[:, :2] *= pts[:, 2:3]
        n = lidar2img.shape[0]
        inv = np.linalg.inv(lidar2img.astype(np.float32))                          # [N, 4, 4]
        lidar_pts = np.einsum("nij,pj->npi", inv, pts)                             # [N, P, 4]
        ego_pts = np.einsum("ij,npj->npi", lidar2ego.astype(np.float32), lidar_pts)
        coords = ((ego_pts[..., :3] - np.asarray(self.pc_range[:3], np.float32)) / np.asarray(self.voxel_size, np.float32)).astype(np.int32)
        # torch reorders the points from (W, H, D) to (D, H, W) before assigning flat indices
        coords = coords.reshape(n, w_, h_, d_, 3).transpose(0, 3, 2, 1, 4).reshape(n, -1, 3)
        x, y, z = self.voxel_shape
        mask = (coords[..., 0] >= 0) & (coords[..., 0] < x) & (coords[..., 1] >= 0) & (coords[..., 1] < y) & (coords[..., 2] >= 0) & (coords[..., 2] < z)
        image_index, point_index = np.nonzero(mask)
        valid = coords[image_index, point_index]
        ranks = valid[:, 0] * y * z + valid[:, 1] * z + valid[:, 2]
        geom = {"image_index": image_index.astype(np.int32), "point_index": point_index.astype(np.int32),
                "ranks": ranks.astype(np.int32), "lo": valid.min(0) if len(valid) else None, "hi": valid.max(0) + 1 if len(valid) else None}
        self._geom_cache.clear()
        self._geom_cache[key] = geom
        return geom

    def _empty_response(self, shape, dtype):
        key = (tuple(shape), dtype)
        if key not in self._empty_cache:
            self._empty_cache.clear()
            vol = mx.zeros(shape, dtype=dtype)
            for layer in self.conv_layer:
                vol = run_seq(layer, vol)
            mx.eval(vol)
            self._empty_cache[key] = vol
        return self._empty_cache[key]

    def encode(self, vol):
        for layer in self.conv_layer:
            vol = run_seq(layer, vol)
        return vol

    def __call__(self, img_feats, img_depth, geom: dict):
        """img_feats [N, H, W, C] · img_depth [N, H, W, D] (softmax) → [1, Z, Y, X, C]."""
        x, y, z = self.voxel_shape
        dtype = img_feats.dtype
        if geom["lo"] is None:
            return self._empty_response((1, z, y, x, img_feats.shape[-1]), dtype)
        if not self.crop_frustum:
            vol = voxel_pool_depth(img_feats, img_depth, geom["point_index"], geom["ranks"], geom["image_index"], x, y, z)
            return self.encode(vol[None].astype(dtype))
        # crop path: convolve only the valid voxel bounding box + (2L-1) cells, then write the inner + L cells over the empty-volume response
        num_layers = len(self.conv_layer)
        margin = 2 * num_layers - 1
        lo, hi = geom["lo"], geom["hi"]
        xa, xb = max(0, int(lo[0]) - margin), min(x, int(hi[0]) + margin)
        ya, yb = max(0, int(lo[1]) - margin), min(y, int(hi[1]) + margin)
        cx, cy = xb - xa, yb - ya
        # remap ranks into crop coordinates
        r = geom["ranks"].astype(np.int64)
        vx, rem = r // (y * z), r % (y * z)
        vy, vz = rem // z, rem % z
        ranks_c = ((vx - xa) * cy + (vy - ya)) * z + vz
        vol = voxel_pool_depth(img_feats, img_depth, geom["point_index"], ranks_c.astype(np.int32), geom["image_index"], cx, cy, z)
        crop = self.encode(vol[None].astype(dtype))
        out = self._empty_response((1, z, y, x, img_feats.shape[-1]), dtype)
        ex0, ex1 = max(0, int(lo[0]) - num_layers), min(x, int(hi[0]) + num_layers)
        ey0, ey1 = max(0, int(lo[1]) - num_layers), min(y, int(hi[1]) + num_layers)
        patch = crop[:, :, ey0 - ya : ey1 - ya, ex0 - xa : ex1 - xa]
        # out[..., ey0:ey1, ex0:ex1, :] = patch  (in MLX a slice assignment builds a new array)
        out = mx.array(out)
        out[:, :, ey0:ey1, ex0:ex1, :] = patch
        return out


# ============================================================================= deformable attention

class TemporalSelfAttention(nn.Module):
    def __init__(self, embed_dims=256, num_heads=8, num_levels=1, num_points=4, num_bev_queue=2):
        super().__init__()
        self.embed_dims, self.num_heads, self.num_levels, self.num_points, self.num_bev_queue = embed_dims, num_heads, num_levels, num_points, num_bev_queue
        self.sampling_offsets = nn.Linear(embed_dims * num_bev_queue, num_bev_queue * num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims * num_bev_queue, num_bev_queue * num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def __call__(self, query, query_pos, reference_points, spatial_shapes):
        """Single frame: value = [query, query]. query [bs, nq, C] · reference_points [bs*2, nq, 1, 2]."""
        bs, nq, c = query.shape
        value = mx.stack([query, query], axis=1).reshape(bs * 2, nq, c)
        identity = query
        query = query + query_pos
        query = mx.concatenate([value[:bs], query], axis=-1)
        value = self.value_proj(value).reshape(bs * self.num_bev_queue, nq, self.num_heads, -1)
        q_, h_, l_, p_ = self.num_bev_queue, self.num_heads, self.num_levels, self.num_points
        offsets = self.sampling_offsets(query).reshape(bs, nq, h_, q_, l_, p_, 2)
        weights = self.attention_weights(query).reshape(bs, nq, h_, q_, l_ * p_)
        weights = mx.softmax(weights.astype(mx.float32), axis=-1).astype(query.dtype).reshape(bs, nq, h_, q_, l_, p_)
        weights = weights.transpose(0, 3, 1, 2, 4, 5).reshape(bs * q_, nq, h_, l_, p_)
        offsets = offsets.transpose(0, 3, 1, 2, 4, 5, 6).reshape(bs * q_, nq, h_, l_, p_, 2)
        normalizer = mx.array([[float(s[1]), float(s[0])] for s in spatial_shapes], dtype=offsets.dtype)      # (W, H)
        locations = reference_points[:, :, None, :, None, :] + offsets / normalizer[None, None, None, :, None, :]
        out = ms_deform_attn(value, spatial_shapes, locations, weights)                                        # [bs*2, nq, C]
        out = out.reshape(bs, q_, nq, c).mean(axis=1)
        return self.output_proj(out) + identity


class MSDeformableAttention3D(nn.Module):
    def __init__(self, embed_dims=256, num_heads=8, num_levels=4, num_points=8):
        super().__init__()
        self.embed_dims, self.num_levels, self.num_heads, self.num_points = embed_dims, num_levels, num_heads, num_points
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)

    def __call__(self, query, value, reference_points, spatial_shapes):
        """query [bs', nq, C] · value [bs', nv, C] · reference_points [bs', nq, D, 2] → [bs', nq, C] (no output projection)."""
        bs, nq, _ = query.shape
        nv = value.shape[1]
        value = self.value_proj(value).reshape(bs, nv, self.num_heads, -1)
        h_, l_, p_ = self.num_heads, self.num_levels, self.num_points
        offsets = self.sampling_offsets(query).reshape(bs, nq, h_, l_, p_, 2)
        weights = self.attention_weights(query).reshape(bs, nq, h_, l_ * p_)
        weights = mx.softmax(weights.astype(mx.float32), axis=-1).astype(query.dtype).reshape(bs, nq, h_, l_, p_)
        normalizer = mx.array([[float(s[1]), float(s[0])] for s in spatial_shapes], dtype=offsets.dtype)
        d_ = reference_points.shape[2]
        ref = reference_points[:, :, None, None, None, :, :]                                  # [bs, nq, 1, 1, 1, D, 2]
        offsets = (offsets / normalizer[None, None, None, :, None, :]).reshape(bs, nq, h_, l_, p_ // d_, d_, 2)
        locations = (ref + offsets).reshape(bs, nq, h_, l_, p_, 2)
        return ms_deform_attn(value, spatial_shapes, locations, weights)


class SpatialCrossAttention(nn.Module):
    def __init__(self, embed_dims=256):
        super().__init__()
        self.embed_dims = embed_dims
        self.deformable_attention = MSDeformableAttention3D(embed_dims=embed_dims, num_heads=8, num_levels=4, num_points=8)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def __call__(self, query, key_value, query_pos, reference_points_cam, rebatch: dict, spatial_shapes):
        """query [bs, nq, C] · key_value [N_cam, L, bs, C] · reference_points_cam [N_cam, bs, nq, D, 2] (mx).
        rebatch: the valid query indices per camera (numpy, from the geometry cache)."""
        inp_residual = query
        if query_pos is not None:                 # the torch BEVFormerLayer does not pass query_pos to cross attention (None)
            query = query + query_pos
        bs, nq, c = query.shape
        num_cams = key_value.shape[0]
        idx = mx.array(rebatch["indices"])                                                   # [N_cam, max_len]
        max_len = idx.shape[1]
        d_ = reference_points_cam.shape[3]
        queries_rebatch = mx.take(query, idx.reshape(-1), axis=1).reshape(bs, num_cams, max_len, c)
        # mixing integer, slice and array indices moves the axis to the front under numpy rules, so spell it out with take
        ref_rebatch = mx.stack([mx.take(reference_points_cam[cam], idx[cam], axis=1) for cam in range(num_cams)], axis=1)   # [bs, N_cam, max_len, D, 2]
        value = key_value.transpose(2, 0, 1, 3).reshape(bs * num_cams, -1, c)
        queries = self.deformable_attention(queries_rebatch.reshape(bs * num_cams, max_len, c), value,
                                            ref_rebatch.reshape(bs * num_cams, max_len, d_, 2), spatial_shapes)
        queries = queries.reshape(bs, num_cams, max_len, c) * mx.array(rebatch["valid"], dtype=queries.dtype)[None, :, :, None]
        slots = mx.zeros((bs, nq, c), dtype=queries.dtype)
        slots = slots.at[:, idx.reshape(-1)].add(queries.reshape(bs, num_cams * max_len, c))
        slots = slots / mx.array(rebatch["count"], dtype=slots.dtype)[None, :, None]
        return self.output_proj(slots) + inp_residual


class CustomMSDeformableAttention(nn.Module):
    """The deformable cross attention of the detection decoder. Input is [L, bs, C] (batch_first=False)."""

    def __init__(self, embed_dims=256, num_heads=8, num_levels=1, num_points=4):
        super().__init__()
        self.embed_dims, self.num_levels, self.num_heads, self.num_points = embed_dims, num_levels, num_heads, num_points
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

    def __call__(self, query, value, query_pos, reference_points, spatial_shapes):
        identity = query
        query = (query + query_pos).transpose(1, 0, 2)
        value = value.transpose(1, 0, 2)
        bs, nq, _ = query.shape
        nv = value.shape[1]
        value = self.value_proj(value).reshape(bs, nv, self.num_heads, -1)
        h_, l_, p_ = self.num_heads, self.num_levels, self.num_points
        offsets = self.sampling_offsets(query).reshape(bs, nq, h_, l_, p_, 2)
        weights = self.attention_weights(query).reshape(bs, nq, h_, l_ * p_)
        weights = mx.softmax(weights.astype(mx.float32), axis=-1).astype(query.dtype).reshape(bs, nq, h_, l_, p_)
        normalizer = mx.array([[float(s[1]), float(s[0])] for s in spatial_shapes], dtype=offsets.dtype)
        locations = reference_points[:, :, None, :, None, :] + offsets / normalizer[None, None, None, :, None, :]
        out = self.output_proj(ms_deform_attn(value, spatial_shapes, locations, weights))
        return out.transpose(1, 0, 2) + identity


# ============================================================================= encoder · decoder

class BEVFormerLayer(nn.Module):
    def __init__(self, embed_dims=256, ffn_channels=512):
        super().__init__()
        self.attentions = [TemporalSelfAttention(embed_dims=embed_dims, num_heads=8, num_levels=1), SpatialCrossAttention(embed_dims=embed_dims)]
        self.ffns = [FFN(embed_dims, ffn_channels)]
        self.norms = [nn.LayerNorm(embed_dims) for _ in range(3)]

    def __call__(self, query, key_value, bev_pos, ref_2d, reference_points_cam, rebatch, bev_spatial_shapes, spatial_shapes):
        query = self.attentions[0](query, bev_pos, ref_2d, bev_spatial_shapes)
        query = self.norms[0](query)
        query = self.attentions[1](query, key_value, None, reference_points_cam, rebatch, spatial_shapes)
        query = self.norms[1](query)
        query = self.ffns[0](query)
        return self.norms[2](query)


class BEVFormerEncoder(nn.Module):
    def __init__(self, num_layers: int, pc_range, num_points_in_pillar: int = 4):
        super().__init__()
        self.pc_range = list(pc_range)
        self.num_points_in_pillar = num_points_in_pillar
        self.layers = [BEVFormerLayer() for _ in range(num_layers)]
        self._geom_cache = {}

    @staticmethod
    def reference_points(h, w, z, num_points_in_pillar):
        zs = np.linspace(0.5, z - 0.5, num_points_in_pillar, dtype=np.float32)[:, None, None] / z
        xs = np.linspace(0.5, w - 0.5, w, dtype=np.float32)[None, None, :] / w
        ys = np.linspace(0.5, h - 0.5, h, dtype=np.float32)[None, :, None] / h
        ref_3d = np.stack(np.broadcast_arrays(xs, ys, zs), -1).reshape(num_points_in_pillar, h * w, 3)         # [D, hw, 3]
        ry, rx = np.meshgrid(np.linspace(0.5, h - 0.5, h, dtype=np.float32), np.linspace(0.5, w - 0.5, w, dtype=np.float32), indexing="ij")
        ref_2d = np.stack([rx.reshape(-1) / w, ry.reshape(-1) / h], -1)                                        # [hw, 2]
        return ref_3d, ref_2d

    def geometry(self, bev_h, bev_w, lidar2img: np.ndarray, lidar2ego: np.ndarray, img_shape) -> dict:
        """Project the reference points into every camera (fp32) and build the rebatch indices of cross attention. Cached per camera pose."""
        key = (bev_h, bev_w, lidar2img.astype(np.float32).tobytes(), lidar2ego.astype(np.float32).tobytes(), tuple(img_shape))
        if key in self._geom_cache:
            return self._geom_cache[key]
        pc = self.pc_range
        ref_3d, ref_2d = self.reference_points(bev_h, bev_w, pc[5] - pc[2], self.num_points_in_pillar)
        pts = ref_3d.copy()
        pts[..., 0] = pts[..., 0] * (pc[3] - pc[0]) + pc[0]
        pts[..., 1] = pts[..., 1] * (pc[4] - pc[1]) + pc[1]
        pts[..., 2] = pts[..., 2] * (pc[5] - pc[2]) + pc[2]
        pts = np.concatenate([pts, np.ones_like(pts[..., :1])], -1)                                            # [D, hw, 4]
        ego2lidar = np.linalg.inv(lidar2ego.astype(np.float32))
        mats = np.einsum("nij,jk->nik", lidar2img.astype(np.float32), ego2lidar)                                # [N, 4, 4]
        cam = np.einsum("nij,dqj->ndqi", mats, pts)                                                            # [N, D, hw, 4]
        eps = 1e-5
        mask = cam[..., 2] > eps
        xy = cam[..., :2] / np.maximum(cam[..., 2:3], eps)
        xy[..., 0] /= img_shape[1]
        xy[..., 1] /= img_shape[0]
        mask &= (xy[..., 1] > 0) & (xy[..., 1] < 1) & (xy[..., 0] < 1) & (xy[..., 0] > 0)
        ref_cam = np.transpose(xy, (0, 2, 1, 3))                                                               # [N, hw, D, 2]
        bev_mask = np.transpose(mask, (0, 2, 1))                                                               # [N, hw, D]
        mask_any = bev_mask.any(-1)                                                                            # [N, hw]
        counts = mask_any.sum(-1)
        max_len = int(counts.max())
        indices = np.zeros((len(counts), max_len), np.int32)
        valid = np.zeros((len(counts), max_len), np.float32)
        for c in range(len(counts)):
            where = np.nonzero(mask_any[c])[0]
            indices[c, : len(where)] = where
            valid[c, : len(where)] = 1.0
        count = np.maximum(mask_any.sum(0), 1).astype(np.float32)                                              # [hw]
        geom = {"ref_3d": ref_3d, "ref_2d": ref_2d, "ref_cam": ref_cam.astype(np.float32),
                "rebatch": {"indices": indices, "valid": valid, "count": count}}
        self._geom_cache.clear()
        self._geom_cache[key] = geom
        return geom

    def __call__(self, bev_query, key_value, bev_h, bev_w, bev_pos, spatial_shapes, geom):
        """bev_query [bs, hw, C] · key_value [N_cam, L, bs, C] → [bs, hw, C]."""
        bs = bev_query.shape[0]
        dtype = bev_query.dtype
        ref_2d = mx.array(geom["ref_2d"]).astype(dtype)[None, :, None, :]                                       # [1, hw, 1, 2]
        hybrid_ref_2d = mx.broadcast_to(ref_2d, (bs * 2, ref_2d.shape[1], 1, 2))
        ref_cam = mx.array(geom["ref_cam"])[:, None].astype(mx.float32)                                        # [N, 1, hw, D, 2]
        ref_cam = mx.broadcast_to(ref_cam, (ref_cam.shape[0], bs) + ref_cam.shape[2:]).astype(dtype)
        for layer in self.layers:
            bev_query = layer(bev_query, key_value, bev_pos, hybrid_ref_2d, ref_cam, geom["rebatch"], [(bev_h, bev_w)], spatial_shapes)
        return bev_query


class DetrTransformerDecoderLayer(nn.Module):
    def __init__(self, embed_dims=256, ffn_channels=512):
        super().__init__()
        self.attentions = [MultiheadAttention(embed_dims, 8), CustomMSDeformableAttention(embed_dims, 8, 1, 4)]
        self.ffns = [FFN(embed_dims, ffn_channels)]
        self.norms = [nn.LayerNorm(embed_dims) for _ in range(3)]

    def __call__(self, query, value, query_pos, reference_points, spatial_shapes):
        query = self.attentions[0](query, query, query, query_pos=query_pos, key_pos=query_pos)
        query = self.norms[0](query)
        query = self.attentions[1](query, value, query_pos, reference_points, spatial_shapes)
        query = self.norms[1](query)
        query = self.ffns[0](query)
        return self.norms[2](query)


class DetectionTransformerDecoder(nn.Module):
    def __init__(self, num_layers: int, embed_dims=256, ffn_channels=512):
        super().__init__()
        self.layers = [DetrTransformerDecoderLayer(embed_dims, ffn_channels) for _ in range(num_layers)]

    def __call__(self, query, value, query_pos, reference_points, reg_branches, spatial_shapes):
        """query/query_pos [900, bs, C] · value [hw, bs, C] · reference_points [bs, 900, 3] → (states [L, 900, bs, C], refs [L, bs, 900, 3])."""
        output = query
        states, refs = [], []
        for lid, layer in enumerate(self.layers):
            output = layer(output, value, query_pos, reference_points[..., :2][:, :, None, :], spatial_shapes)
            out_b = output.transpose(1, 0, 2)
            tmp = run_seq(reg_branches[lid], out_b)
            new_xy = tmp[..., :2] + inverse_sigmoid(reference_points[..., :2])
            new_z = tmp[..., 4:5] + inverse_sigmoid(reference_points[..., 2:3])
            reference_points = mx.sigmoid(mx.concatenate([new_xy, new_z], axis=-1))
            states.append(output)
            refs.append(reference_points)
        return mx.stack(states), mx.stack(refs)


# ============================================================================= occupancy U-Net · map

class BasicBlock3D(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1, 1)):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = BatchNormEval(cout)
        self.conv2 = nn.Conv3d(cout, cout, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = BatchNormEval(cout)
        if stride != (1, 1, 1) or cin != cout:
            self.downsample = [nn.Conv3d(cin, cout, kernel_size=1, stride=stride, bias=False), BatchNormEval(cout)]
        else:
            self.downsample = Identity()

    def __call__(self, x):
        identity = run_seq(self.downsample, x) if isinstance(self.downsample, list) else x
        out = nn.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out)) + identity
        return nn.relu(out)


class ResidualStage3D(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1, 1), num_blocks=2):
        super().__init__()
        self.blocks = [BasicBlock3D(cin, cout, stride)] + [BasicBlock3D(cout, cout) for _ in range(1, num_blocks)]

    def __call__(self, x):
        return run_seq(self.blocks, x)


class OccVoxelUNetRefiner(nn.Module):
    """Residual 3D U-Net: halves XY only and keeps Z. [B, Z, Y, X, C]."""

    def __init__(self, cin, cout):
        super().__init__()
        c0 = max(64, cout * 2)
        c1, c2, c3 = c0 * 2, c0 * 4, c0 * 6
        self.input_proj = ResidualStage3D(cin, c0)
        self.enc1 = ResidualStage3D(c0, c1, stride=(1, 2, 2))
        self.enc2 = ResidualStage3D(c1, c2, stride=(1, 2, 2))
        self.enc3 = ResidualStage3D(c2, c3, stride=(1, 2, 2))
        self.bottleneck = ResidualStage3D(c3, c3)
        self.dec2 = ResidualStage3D(c3 + c2, c2)
        self.dec1 = ResidualStage3D(c2 + c1, c1)
        self.dec0 = ResidualStage3D(c1 + c0, c0)
        self.out_block = ResidualStage3D(c0, c0)
        self.out_proj = [nn.Conv3d(c0, cout, kernel_size=3, stride=1, padding=1, bias=False), BatchNormEval(cout), ReLU()]
        self._up_cache = {}

    def _upsample_to(self, x, target):
        """trilinear, align_corners=False → separable per-axis interpolation (Z keeps its size, so it is identity)."""
        for axis in (1, 2, 3):
            s, t = x.shape[axis], target.shape[axis]
            if s == t:
                continue
            key = (s, t)
            if key not in self._up_cache:
                self._up_cache[key] = mx.array(interp_matrix_half_pixel(s, t))
            x = apply_matrix(x, self._up_cache[key], axis)
        return x

    def __call__(self, x):
        skip0 = self.input_proj(x)
        skip1 = self.enc1(skip0)
        skip2 = self.enc2(skip1)
        x = self.bottleneck(self.enc3(skip2))
        x = self.dec2(mx.concatenate([self._upsample_to(x, skip2), skip2], axis=-1))
        x = self.dec1(mx.concatenate([self._upsample_to(x, skip1), skip1], axis=-1))
        x = self.dec0(mx.concatenate([self._upsample_to(x, skip0), skip0], axis=-1))
        return run_seq(self.out_proj, self.out_block(x))


def _gn(channels):
    return GroupNorm(min(32, channels), channels)


class _GNBasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = _gn(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = _gn(planes)
        self.downsample = downsample

    def __call__(self, x):
        identity = run_seq(self.downsample, x) if self.downsample is not None else x
        out = nn.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return nn.relu(out + identity)


class _Up(nn.Module):
    def __init__(self, cin, cout, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        self.conv = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), _gn(cout), ReLU(), nn.Conv2d(cout, cout, 3, padding=1, bias=False), _gn(cout), ReLU()]

    def __call__(self, x1, x2):
        x1 = upsample_align_corners(x1, self.scale_factor)
        return run_seq(self.conv, mx.concatenate([x2, x1], axis=-1))


class MapSegEncode(nn.Module):
    def __init__(self, inC, outC):
        super().__init__()
        self.conv1 = nn.Conv2d(inC, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = _gn(64)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.up1 = _Up(64 + 256, 256, scale_factor=4)
        self.up2 = [Identity(), nn.Conv2d(256, 128, 3, padding=1, bias=False), _gn(128), ReLU(), nn.Conv2d(128, outC, 1)]

    @staticmethod
    def _make_layer(inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes:
            downsample = [nn.Conv2d(inplanes, planes, 1, stride=stride, bias=False), _gn(planes)]
        return [_GNBasicBlock(inplanes, planes, stride, downsample)] + [_GNBasicBlock(planes, planes) for _ in range(1, blocks)]

    def __call__(self, x):
        x = nn.relu(self.bn1(self.conv1(x)))
        x1 = run_seq(self.layer1, x)
        x = run_seq(self.layer2, x1)
        x2 = run_seq(self.layer3, x)
        x = self.up1(x2, x1)
        x = upsample_align_corners(x, 2)
        return run_seq(self.up2[1:], x)


# ============================================================================= perception transformer · heads

class PerceptionTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_dims = cfg.embed_dim
        self.det_pc_range = list(cfg.det_pc_range)
        self.occ_pc_range = list(cfg.nuscenes_occ_pc_range)
        self.nuplan_occ_pc_range = list(cfg.nuplan_occ_pc_range)
        self.occ_voxel_size = list(cfg.nuscenes_occ_voxel_size)
        self.nuplan_occ_voxel_size = list(cfg.nuplan_occ_voxel_size)
        self.occ_pillar_h = cfg.occ_pillar_h
        self.occ_dim = cfg.occ_dim
        self.occ_num_classes = cfg.occ_num_classes
        self.num_feature_levels = 4
        self.encoder = BEVFormerEncoder(cfg.num_encoder_layers, self.det_pc_range)
        self.level_embeds = mx.zeros((self.num_feature_levels, self.embed_dims))
        self.decoder = DetectionTransformerDecoder(cfg.num_decoder_layers)
        self.reference_points = nn.Linear(self.embed_dims, 3)
        self.middle_dims = self.embed_dims // self.occ_pillar_h
        self.occ_decoder = OccVoxelUNetRefiner(self.middle_dims, self.occ_dim)
        self.occ_pred_head = [nn.Linear(self.occ_dim, self.occ_dim * 2), Softplus(), nn.Linear(self.occ_dim * 2, self.occ_num_classes)]
        self.uvtr_occ_proj = nn.Conv3d(self.embed_dims, self.middle_dims, kernel_size=1)
        self.uvtr_occ_fuse = ConvModule(self.middle_dims * 2, self.middle_dims, 1, bias=False, conv_3d=True, norm="BN3d")
        self.skip_occ = False
        self._occ_mats = {}

    # --- cropping to the occupancy range (separable interpolation)
    @staticmethod
    def _axis_norm(target_min, target_max, source_min, source_max, source_size, target_size):
        source_step = (source_max - source_min) / max(float(source_size), 1e-6)
        source_center0 = source_min + 0.5 * source_step
        target_step = (target_max - target_min) / max(float(target_size), 1e-6)
        centers = target_min + (np.arange(target_size, dtype=np.float32) + 0.5) * target_step
        idx = (centers - source_center0) / max(source_step, 1e-6)
        norm = 2.0 * idx / float(source_size - 1) - 1.0 if source_size > 1 else np.zeros_like(idx)
        return np.clip(norm, -1.0, 1.0)

    def occ_matrices(self, bev_h, bev_w, dataset_type):
        key = (bev_h, bev_w, dataset_type)
        if key not in self._occ_mats:
            pc, vs = (self.nuplan_occ_pc_range, self.nuplan_occ_voxel_size) if dataset_type == "nuplan" else (self.occ_pc_range, self.occ_voxel_size)
            sx0, sy0, sz0, sx1, sy1, sz1 = self.det_pc_range
            tx0, ty0, tz0, tx1, ty1, tz1 = pc
            tw = max(int(round((tx1 - tx0) / max(float(vs[0]), 1e-6))), 1)
            th = max(int(round((ty1 - ty0) / max(float(vs[1]), 1e-6))), 1)
            td = self.occ_pillar_h
            mats = (mx.array(interp_matrix_from_norm(self._axis_norm(tz0, tz1, sz0, sz1, self.occ_pillar_h, td), self.occ_pillar_h)),
                    mx.array(interp_matrix_from_norm(self._axis_norm(ty0, ty1, sy0, sy1, bev_h, th), bev_h)),
                    mx.array(interp_matrix_from_norm(self._axis_norm(tx0, tx1, sx0, sx1, bev_w, tw), bev_w)))
            self._occ_mats[key] = mats
        return self._occ_mats[key]

    def _adapt_volume(self, vol, mats):
        """[B, Z, Y, X, C] → trilinear resample onto the occupancy range (one matmul per axis)."""
        mz, my, mx_ = mats
        vol = apply_matrix(vol, mz, 1)
        vol = apply_matrix(vol, my, 2)
        return apply_matrix(vol, mx_, 3)

    def __call__(self, mlvl_feats, bev_queries, object_query_embed, bev_h, bev_w, bev_pos, reg_branches, img_meta, uvtr_occ_feat, enc_geom):
        """mlvl_feats: four levels of [B, N, h, w, C]. Returns (bev_embed [bs, hw, C], states, init_ref, refs, occ_pred, bev_feat_ego [bs, H, W, C])."""
        bs = mlvl_feats[0].shape[0]
        dtype = mlvl_feats[0].dtype
        feats, spatial_shapes = [], []
        for lvl, feat in enumerate(mlvl_feats):
            _, n, h, w, c = feat.shape
            f = feat.reshape(bs, n, h * w, c).transpose(1, 0, 2, 3) + self.level_embeds[lvl].astype(dtype)  # [N, bs, hw, C]
            feats.append(f)
            spatial_shapes.append((h, w))
        key_value = mx.concatenate(feats, axis=2).transpose(0, 2, 1, 3)                                   # [N, L, bs, C]
        bev_query = mx.broadcast_to(bev_queries[None], (bs,) + bev_queries.shape)
        bev_pos_b = mx.broadcast_to(bev_pos[None], (bs,) + bev_pos.shape)
        bev_embed = self.encoder(bev_query, key_value, bev_h, bev_w, bev_pos_b, spatial_shapes, enc_geom)   # [bs, hw, C]
        bev_feat_ego = bev_embed.reshape(bs, bev_h, bev_w, -1)

        query_pos, query = mx.split(object_query_embed, 2, axis=1)
        query_pos = mx.broadcast_to(query_pos[None], (bs,) + query_pos.shape)
        query = mx.broadcast_to(query[None], (bs,) + query.shape)
        reference_points = mx.sigmoid(self.reference_points(query_pos))
        init_reference = reference_points
        states, refs = self.decoder(query.transpose(1, 0, 2), bev_embed.transpose(1, 0, 2), query_pos.transpose(1, 0, 2),
                                    reference_points, reg_branches, [(bev_h, bev_w)])

        occ_pred = None
        if not self.skip_occ:
            mats = self.occ_matrices(bev_h, bev_w, img_meta.get("dataset_type"))
            vol = bev_feat_ego.reshape(bs, bev_h, bev_w, self.middle_dims, self.occ_pillar_h).transpose(0, 4, 1, 2, 3)   # [B, Z, Y, X, m]
            bev_feat = self._adapt_volume(vol, mats)
            if uvtr_occ_feat is not None:
                uvtr = self._adapt_volume(uvtr_occ_feat.astype(bev_feat.dtype), mats)
                uvtr = self.uvtr_occ_proj(uvtr)
                bev_feat = bev_feat + self.uvtr_occ_fuse(mx.concatenate([bev_feat, uvtr], axis=-1))
            occ_feat = self.occ_decoder(bev_feat).transpose(0, 3, 2, 1, 4)                                 # [B, X, Y, Z, occ_dim]
            occ_pred = run_seq(self.occ_pred_head, occ_feat)
        return bev_embed, states, init_reference, refs, occ_pred, bev_feat_ego


class BevFeatureSlicer(nn.Module):
    """Crops the detection BEV (ego coordinates) to the map window; the grid is fixed, so two per-axis interpolation matrices are enough."""

    def __init__(self, grid_conf, map_grid_conf):
        super().__init__()
        self.bev_start_position = mx.zeros((3,))                                                             # present in the checkpoint but unused
        nx = -(grid_conf["xbound"][0] + grid_conf["xbound"][2] / 2.0)
        ny = -(grid_conf["ybound"][0] + grid_conf["ybound"][2] / 2.0)
        mx0, mx1, dx = map_grid_conf["xbound"]
        my0, my1, dy = map_grid_conf["ybound"]
        norm_x = np.arange(mx0 + dx / 2.0, mx1, dx, dtype=np.float32) / nx
        norm_y = np.arange(my0 + dy / 2.0, my1, dy, dtype=np.float32) / ny
        self._norm = (norm_y, norm_x)
        self._mats = None

    def __call__(self, x):
        if self._mats is None:
            _, h, w, _ = x.shape
            self._mats = (mx.array(interp_matrix_from_norm(self._norm[0], h)), mx.array(interp_matrix_from_norm(self._norm[1], w)))
        x = apply_matrix(x, self._mats[0], 1)
        return apply_matrix(x, self._mats[1], 2)


class BEVFormerHead(nn.Module):
    def __init__(self, cfg, det_grid_conf, map_grid_conf, post_center_range, max_num=300):
        super().__init__()
        self.bev_h, self.bev_w = cfg.bev_h, cfg.bev_w
        self.num_query = cfg.num_query
        self.num_classes = cfg.det_num_classes
        self.embed_dims = cfg.embed_dim
        self.code_size = cfg.code_size
        self.pc_range = list(cfg.det_pc_range)
        self.post_center_range = list(post_center_range)
        self.max_num = max_num
        self.transformer = PerceptionTransformer(cfg)
        self.positional_encoding = LearnedPositionalEncoding(cfg.embed_dim // 2, cfg.bev_h, cfg.bev_w)
        e = cfg.embed_dim
        self.cls_branches = [[nn.Linear(e, e), nn.LayerNorm(e), ReLU(), nn.Linear(e, e), nn.LayerNorm(e), ReLU(), nn.Linear(e, self.num_classes)]
                             for _ in range(cfg.num_decoder_layers)]
        self.reg_branches = [[nn.Linear(e, e), ReLU(), nn.Linear(e, e), ReLU(), nn.Linear(e, self.code_size)] for _ in range(cfg.num_decoder_layers)]
        self.bev_embedding = nn.Embedding(cfg.bev_h * cfg.bev_w, e)
        self.query_embedding = nn.Embedding(cfg.num_query, e * 2)
        self.feat_cropper = BevFeatureSlicer(det_grid_conf, map_grid_conf)
        self.seg_decoder = MapSegEncode(e, cfg.map_num_classes)

    def __call__(self, mlvl_feats, img_meta, uvtr_bev_feat, uvtr_occ_feat, enc_geom):
        dtype = mlvl_feats[0].dtype
        object_query_embeds = self.query_embedding.weight.astype(dtype)
        bev_queries = self.bev_embedding.weight.astype(dtype) + uvtr_bev_feat.astype(dtype)
        bev_pos = self.positional_encoding(self.bev_h, self.bev_w).astype(dtype)
        bev_embed, hs, init_reference, inter_references, occ_pred, bev_feat_ego = self.transformer(
            mlvl_feats, bev_queries, object_query_embeds, self.bev_h, self.bev_w, bev_pos, self.reg_branches, img_meta, uvtr_occ_feat, enc_geom)
        hs = hs.transpose(0, 2, 1, 3)                                                                       # [L, bs, 900, C]
        pc = self.pc_range
        classes, coords = [], []
        for lvl in range(hs.shape[0]):
            reference = inverse_sigmoid(init_reference if lvl == 0 else inter_references[lvl - 1])
            classes.append(run_seq(self.cls_branches[lvl], hs[lvl]))
            tmp = run_seq(self.reg_branches[lvl], hs[lvl])
            xy = mx.sigmoid(tmp[..., 0:2] + reference[..., 0:2])
            z = mx.sigmoid(tmp[..., 4:5] + reference[..., 2:3])
            x = xy[..., 0:1] * (pc[3] - pc[0]) + pc[0]
            y = xy[..., 1:2] * (pc[4] - pc[1]) + pc[1]
            z = z * (pc[5] - pc[2]) + pc[2]
            coords.append(mx.concatenate([x, y, tmp[..., 2:4], z, tmp[..., 5:]], axis=-1))
        seg_preds = self.seg_decoder(self.feat_cropper(bev_feat_ego))
        return {"bev_embed": bev_embed, "all_cls_scores": mx.stack(classes), "all_bbox_preds": mx.stack(coords),
                "occ_pred": occ_pred, "seg_preds": seg_preds}


# ============================================================================= full model

class BEVFormerModelV2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        det_pc_range = list(cfg.det_pc_range)
        det_voxel_size = list(cfg.det_voxel_size)
        occ_pillar_h = cfg.occ_pillar_h
        self.adaptor = SimpleFPN(cfg.llm_dim, cfg.embed_dim, (4.0, 2.0, 1.0, 0.5))
        self.vit_neck = SimpleFPN(cfg.vit_dim, cfg.embed_dim, (1.0,))
        uvtr_voxel_size = list(det_voxel_size)
        uvtr_voxel_size[2] = (det_pc_range[5] - det_pc_range[2]) / occ_pillar_h
        uvtr_voxel_shape = [int((det_pc_range[3] - det_pc_range[0]) / det_voxel_size[0]),
                            int((det_pc_range[4] - det_pc_range[1]) / det_voxel_size[1]), occ_pillar_h]
        self.view_trans = Uni3DVoxelPoolDepth(det_pc_range, uvtr_voxel_size, uvtr_voxel_shape, cfg.frustum_range, cfg.frustum_size, cfg.embed_dim)
        self.uvtr_query_proj = nn.Conv2d(cfg.embed_dim * occ_pillar_h, cfg.embed_dim, kernel_size=1)
        self.depth_net = DepthNet(cfg.embed_dim, cfg.embed_dim, self.view_trans.depth_dim, 96)
        det_grid_conf = {"xbound": [det_pc_range[0], det_pc_range[3], det_voxel_size[0]],
                         "ybound": [det_pc_range[1], det_pc_range[4], det_voxel_size[1]],
                         "zbound": [det_pc_range[2], det_pc_range[5], det_voxel_size[2]]}
        map_grid_conf = {"xbound": list(cfg.map_xbound), "ybound": list(cfg.map_ybound), "zbound": [-10.0, 10.0, 20.0]}
        self.head = BEVFormerHead(cfg, det_grid_conf, map_grid_conf, [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0], 300)

    def __call__(self, img_vit_feats, img_llm_feats, img_meta: dict):
        """img_vit_feats [N, H, W, vit_dim] · img_llm_feats [N, H/2, W/2, llm_dim] · img_meta (lidar2img [N,4,4] · lidar2ego [N,4,4] ·
        img_shape · dataset_type). N cameras, batch 1."""
        n = img_llm_feats.shape[0]
        mlvl = [f.reshape((1, n) + f.shape[1:]) for f in self.adaptor(img_llm_feats)]                           # [1, N, h, w, C]
        vit = self.vit_neck(img_vit_feats)[0]                                                                 # [N, 32, 56, C]
        depth = mx.softmax(self.depth_net(vit).astype(mx.float32), axis=-1).astype(vit.dtype)               # [N, 32, 56, D]
        lidar2img = np.asarray(img_meta["lidar2img"], np.float32)
        lidar2ego = np.asarray(img_meta["lidar2ego"], np.float32)
        lidar2ego0 = lidar2ego[0] if lidar2ego.ndim == 3 else lidar2ego
        geom = self.view_trans.prepare(lidar2img, lidar2ego0)
        voxel = self.view_trans(vit, depth, geom)                                                             # [1, Z, Y, X, C]
        b, z, y, x, c = voxel.shape
        bev_tokens = self.uvtr_query_proj(voxel.transpose(0, 2, 3, 4, 1).reshape(b, y, x, c * z)).reshape(y * x, c)
        enc_geom = self.head.transformer.encoder.geometry(self.head.bev_h, self.head.bev_w, lidar2img, lidar2ego0, tuple(img_meta["img_shape"][0]))
        return self.head(mlvl, img_meta, bev_tokens, voxel, enc_geom)


# ============================================================================= post-processing (numpy)

def decode_boxes(all_cls_scores: np.ndarray, all_bbox_preds: np.ndarray, pc_range, post_center_range, lidar2ego: np.ndarray | None,
                 max_num=300, num_classes=7) -> dict:
    """NMSFreeCoder.decode + get_bboxes, last layer, batch 0. Ego coordinates → lidar coordinates, with z moved to the bottom center."""
    scores = 1 / (1 + np.exp(-all_cls_scores[-1, 0].astype(np.float64))).reshape(-1)
    idx = np.argsort(-scores, kind="stable")[:max_num]
    top = scores[idx]
    labels = idx % num_classes
    b = all_bbox_preds[-1, 0][idx // num_classes].astype(np.float64)
    rot = np.arctan2(b[:, 6], b[:, 7])
    boxes = np.stack([b[:, 0], b[:, 1], b[:, 4], np.exp(b[:, 2]), np.exp(b[:, 3]), np.exp(b[:, 5]), rot, b[:, 8], b[:, 9]], -1)
    pcr = np.asarray(post_center_range)
    keep = (boxes[:, :3] >= pcr[:3]).all(1) & (boxes[:, :3] <= pcr[3:]).all(1)
    boxes, top, labels = boxes[keep], top[keep], labels[keep]
    if lidar2ego is not None and len(boxes):
        rt = np.linalg.inv(lidar2ego.astype(np.float32)).astype(np.float64)
        centers = np.concatenate([boxes[:, :3], np.ones((len(boxes), 1))], -1) @ rt.T
        boxes[:, :3] = centers[:, :3]
        boxes[:, 6] += math.atan2(rt[1, 0], rt[0, 0])
        boxes[:, 7:9] = boxes[:, 7:9] @ rt[:2, :2].T
    boxes[:, 2] -= boxes[:, 5] * 0.5
    return {"boxes": boxes.astype(np.float32), "scores": top.astype(np.float32), "labels": labels.astype(np.int64)}
