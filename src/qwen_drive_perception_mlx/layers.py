"""MLX version of the basic layers of the torch ``layers.py`` and ``fpn.py``.

Module attribute names and list indices are kept identical to the torch version, so that checkpoint keys
(``adaptor.stages.0.0.weight`` and the like) go through ``load_weights`` under their own names. Where torch has
``nn.Sequential`` this keeps a plain python list and walks it with ``run_seq`` (MLX ``nn.Sequential`` inserts ``layers.``
into the path, which changes the keys). Weightless layers such as ReLU and Dropout are kept as empty modules so that
the numbering still lines up.

Tensors are channel-last. The loader rewrites Conv weights from the torch layout ([O, I, k...]) to the MLX layout ([O, k..., I]).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .ops import apply_matrix, interp_matrix_align_corners

__all__ = [
    "run_seq", "Identity", "ReLU", "GELU", "Softplus", "MaxPool2d", "BatchNormEval", "GroupNorm", "LayerNorm2d",
    "ConvModule", "BasicBlock", "FFN", "MultiheadAttention", "LearnedPositionalEncoding", "SimpleFPN",
]


def run_seq(layers, x):
    for layer in layers:
        x = layer(x)
    return x


class Identity(nn.Module):
    def __call__(self, x):
        return x


class ReLU(nn.Module):
    def __call__(self, x):
        return nn.relu(x)


class GELU(nn.Module):
    """torch ``nn.GELU()`` default = the exact erf form."""

    def __call__(self, x):
        return nn.gelu(x)


class Softplus(nn.Module):
    def __call__(self, x):
        return nn.softplus(x)


class MaxPool2d(nn.Module):
    def __init__(self, kernel_size: int = 2, stride: int = 2):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride)

    def __call__(self, x):
        return self.pool(x)


class BatchNormEval(nn.Module):
    """Inference-only BatchNorm; the running stats are folded into a per-channel affine. Keys are as in torch (weight, bias, running_mean, running_var)."""

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((num_features,))
        self.bias = mx.zeros((num_features,))
        self.running_mean = mx.zeros((num_features,))
        self.running_var = mx.ones((num_features,))

    def __call__(self, x):
        scale = self.weight * mx.rsqrt(self.running_var + self.eps)
        shift = self.bias - self.running_mean * scale
        return x * scale.astype(x.dtype) + shift.astype(x.dtype)


class GroupNorm(nn.Module):
    """torch ``nn.GroupNorm``: channels are split into contiguous groups and normalized over (spatial x group). Computed in fp32."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        self.weight = mx.ones((num_channels,))
        self.bias = mx.zeros((num_channels,))

    def __call__(self, x):
        shape = x.shape
        c = shape[-1]
        g = self.num_groups
        xf = x.astype(mx.float32).reshape(shape[0], -1, g, c // g)                   # [N, spatial, G, C/G]
        mean = xf.mean(axis=(1, 3), keepdims=True)
        var = ((xf - mean) ** 2).mean(axis=(1, 3), keepdims=True)
        xf = (xf - mean) * mx.rsqrt(var + self.eps)
        return (xf.reshape(shape) * self.weight + self.bias).astype(x.dtype)


class LayerNorm2d(nn.Module):
    """The channel LayerNorm of ViTDet (eps 1e-6). Tensors are channel-last, so this is a plain LayerNorm over the last axis."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((num_channels,))
        self.bias = mx.zeros((num_channels,))

    def __call__(self, x):
        xf = x.astype(mx.float32)
        mean = xf.mean(axis=-1, keepdims=True)
        var = ((xf - mean) ** 2).mean(axis=-1, keepdims=True)
        return ((xf - mean) / mx.sqrt(var + self.eps) * self.weight + self.bias).astype(x.dtype)


def _conv(is_3d: bool, cin: int, cout: int, k, stride=1, padding=0, dilation=1, bias=True):
    cls = nn.Conv3d if is_3d else nn.Conv2d
    return cls(cin, cout, kernel_size=k, stride=stride, padding=padding, dilation=dilation, bias=bias)


class ConvModule(nn.Module):
    """Conv → Norm → ReLU (mmcv names: conv / bn|gn / activate)."""

    def __init__(self, cin, cout, k, stride=1, padding=0, bias=True, conv_3d=False, norm="BN3d", act=True):
        super().__init__()
        self.conv = _conv(conv_3d, cin, cout, k, stride, padding, bias=bias)
        self.norm_name = None
        if norm is not None:
            if norm.startswith("BN"):
                self.norm_name, layer = "bn", BatchNormEval(cout)
            else:
                self.norm_name, layer = "gn", GroupNorm(32, cout)
            setattr(self, self.norm_name, layer)
        self.activate = ReLU() if act else Identity()

    def __call__(self, x):
        x = self.conv(x)
        if self.norm_name is not None:
            x = getattr(self, self.norm_name)(x)
        return self.activate(x)


class BasicBlock(nn.Module):
    """mmdet resnet BasicBlock (GroupNorm 32, named gn1/gn2)."""

    def __init__(self, inplanes: int, planes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=1, padding=1, bias=False)
        self.gn1 = GroupNorm(32, planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.gn2 = GroupNorm(32, planes)

    def __call__(self, x):
        out = nn.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return nn.relu(out + x)


class FFN(nn.Module):
    """mmcv FFN; keys ``layers.0.0`` (Linear) · ``layers.1`` (Linear)."""

    def __init__(self, embed_dims: int = 256, feedforward_channels: int = 512):
        super().__init__()
        self.layers = [[nn.Linear(embed_dims, feedforward_channels), ReLU(), Identity()], nn.Linear(feedforward_channels, embed_dims), Identity()]

    def __call__(self, x, identity=None):
        out = self.layers[1](run_seq(self.layers[0], x))
        return (x if identity is None else identity) + out


class MultiheadAttention(nn.Module):
    """The mmcv layer wrapping torch ``nn.MultiheadAttention`` (in_proj_weight/in_proj_bias/out_proj). Input is batch_first=False."""

    def __init__(self, embed_dims: int = 256, num_heads: int = 8):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.attn = _TorchMHA(embed_dims, num_heads)

    def __call__(self, query, key=None, value=None, identity=None, query_pos=None, key_pos=None, **kwargs):
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
            key_pos = query_pos
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos
        return identity + self.attn(query, key, value)


class _TorchMHA(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.in_proj_weight = mx.zeros((3 * embed_dims, embed_dims))
        self.in_proj_bias = mx.zeros((3 * embed_dims,))
        self.out_proj = nn.Linear(embed_dims, embed_dims)

    def __call__(self, query, key, value):
        """[L, bs, E] input (batch_first=False)."""
        l, bs, e = query.shape
        s = key.shape[0]
        hd = e // self.num_heads
        w_q, w_k, w_v = mx.split(self.in_proj_weight, 3, axis=0)
        b_q, b_k, b_v = mx.split(self.in_proj_bias, 3, axis=0)
        q = (query @ w_q.T.astype(query.dtype) + b_q.astype(query.dtype)).transpose(1, 0, 2).reshape(bs, l, self.num_heads, hd).transpose(0, 2, 1, 3)
        k = (key @ w_k.T.astype(key.dtype) + b_k.astype(key.dtype)).transpose(1, 0, 2).reshape(bs, s, self.num_heads, hd).transpose(0, 2, 1, 3)
        v = (value @ w_v.T.astype(value.dtype) + b_v.astype(value.dtype)).transpose(1, 0, 2).reshape(bs, s, self.num_heads, hd).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)     # [bs, heads, L, hd]
        out = out.transpose(0, 2, 1, 3).reshape(bs, l, e).transpose(1, 0, 2)
        return self.out_proj(out)


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, num_feats: int, row_num_embed: int, col_num_embed: int):
        super().__init__()
        self.row_embed = nn.Embedding(row_num_embed, num_feats)
        self.col_embed = nn.Embedding(col_num_embed, num_feats)

    def __call__(self, h: int, w: int) -> mx.array:
        """[h*w, 2*num_feats]; cell (y, x) holds cat(col_embed[x], row_embed[y])."""
        x_embed = self.col_embed.weight[:w]
        y_embed = self.row_embed.weight[:h]
        pos = mx.concatenate([mx.broadcast_to(x_embed[None], (h, w, x_embed.shape[-1])),
                              mx.broadcast_to(y_embed[:, None], (h, w, y_embed.shape[-1]))], axis=-1)
        return pos.reshape(h * w, -1)


class SimpleFPN(nn.Module):
    """ViTDet SimpleFPN. Input [N, H, W, dim] → [N, H', W', out] per stage."""

    def __init__(self, dim: int, out_channels: int = 256, scale_factors=(4.0, 2.0, 1.0, 0.5)):
        super().__init__()
        self.scale_factors = scale_factors
        stages = []
        for scale in scale_factors:
            layers = []
            out_dim = dim
            if scale == 4.0:
                layers += [nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2), LayerNorm2d(dim // 2), GELU(),
                           nn.ConvTranspose2d(dim // 2, dim // 4, kernel_size=2, stride=2)]
                out_dim = dim // 4
            elif scale == 2.0:
                layers.append(nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2))
                out_dim = dim // 2
            elif scale == 0.5:
                layers.append(MaxPool2d(2, 2))
            layers += [nn.Conv2d(out_dim, out_channels, kernel_size=1, bias=False), LayerNorm2d(out_channels),
                       nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False), LayerNorm2d(out_channels)]
            stages.append(layers)
        self.stages = stages

    def __call__(self, x):
        return tuple(run_seq(stage, x) for stage in self.stages)


def upsample_align_corners(x: mx.array, scale: int) -> mx.array:
    """``nn.Upsample(scale_factor, bilinear, align_corners=True)`` — [N, H, W, C]."""
    n, h, w, c = x.shape
    x = apply_matrix(x, mx.array(interp_matrix_align_corners(h, h * scale)), 1)
    return apply_matrix(x, mx.array(interp_matrix_align_corners(w, w * scale)), 2)
