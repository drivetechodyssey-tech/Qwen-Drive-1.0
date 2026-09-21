"""torch 판 ``layers.py``·``fpn.py`` 의 기본 층을 MLX 로.

모듈 속성 이름과 리스트 번호를 torch 판과 똑같이 맞춰 두었다 — 그래야 체크포인트 키(``adaptor.stages.0.0.weight`` 등)를
이름 그대로 ``load_weights`` 할 수 있다. torch ``nn.Sequential`` 자리는 파이썬 리스트로 두고 ``run_seq`` 로 돈다
(MLX ``nn.Sequential`` 은 경로에 ``layers.`` 를 끼워 넣어 키가 달라진다). ReLU·Dropout 같은 무게 없는 층도
번호를 지키려고 빈 모듈로 둔다.

텐서는 채널 마지막. Conv 가중치는 로더에서 torch 배치([O, I, k...])를 MLX 배치([O, k..., I])로 바꾼다.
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
    """torch ``nn.GELU()`` 기본값 = erf 정확식."""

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
    """추론 전용 BatchNorm — 실행 통계를 접어 채널 아핀으로. 키는 torch 와 같다(weight·bias·running_mean·running_var)."""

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
    """torch ``nn.GroupNorm`` — 채널을 연속 묶음으로 나눠 (공간 × 묶음) 위에서 정규화. 계산은 fp32."""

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
    """ViTDet 의 채널 LayerNorm(eps 1e-6). 채널 마지막이라 그냥 마지막 축 LayerNorm."""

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
    """Conv → Norm → ReLU (mmcv 이름: conv / bn|gn / activate)."""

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
    """mmdet resnet BasicBlock (GroupNorm 32, 이름 gn1/gn2)."""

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
    """mmcv FFN — 키 ``layers.0.0`` (Linear) · ``layers.1`` (Linear)."""

    def __init__(self, embed_dims: int = 256, feedforward_channels: int = 512):
        super().__init__()
        self.layers = [[nn.Linear(embed_dims, feedforward_channels), ReLU(), Identity()], nn.Linear(feedforward_channels, embed_dims), Identity()]

    def __call__(self, x, identity=None):
        out = self.layers[1](run_seq(self.layers[0], x))
        return (x if identity is None else identity) + out


class MultiheadAttention(nn.Module):
    """torch ``nn.MultiheadAttention`` (in_proj_weight/in_proj_bias/out_proj) 를 감싼 mmcv 층. batch_first=False 입력."""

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
        """[L, bs, E] 입력(batch_first=False)."""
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
        """[h*w, 2*num_feats] — 칸 (y, x) 의 값은 cat(col_embed[x], row_embed[y])."""
        x_embed = self.col_embed.weight[:w]
        y_embed = self.row_embed.weight[:h]
        pos = mx.concatenate([mx.broadcast_to(x_embed[None], (h, w, x_embed.shape[-1])),
                              mx.broadcast_to(y_embed[:, None], (h, w, y_embed.shape[-1]))], axis=-1)
        return pos.reshape(h * w, -1)


class SimpleFPN(nn.Module):
    """ViTDet SimpleFPN. 입력 [N, H, W, dim] → 단계별 [N, H', W', out]."""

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


class GemmConv3d(nn.Conv3d):
    """nn.Conv3d 와 같은 파라미터(weight [Co, kD, kH, kW, Ci]·bias)를 쓰되, 3×3×3 이고 입력 채널이 ``min_ci`` 이상이면
    kd 마다 (kh, kw) 9개 이동 슬라이스를 채널 축으로 이어 붙여 [N, 9·Ci] @ [9·Ci, Co] 를 ``mx.addmm`` 으로 누적한다(2026-09-17).

    이유: M5 Max 에서 mx.conv3d 가 행렬곱 피크의 1/4 밖에 못 낸다(뷰 변환 3층 229→123 ms, 점유 U-Net 385→328 ms).
    채널이 작은(≤64) 큰 볼륨 합성곱은 im2col 메모리 트래픽이 커서 오히려 느려지므로 mx.conv3d 로 둔다.
    수학은 같다 — 진짜 fp32(apple9) 대조 최대차 1e-4(누산 순서). 한 장짜리 [N, 27·Ci] 는 K 가 길어서인지 0.3 어긋나 안 쓴다.
    ``enabled=False`` 면 전부 mx.conv3d (A/B·회귀 검사용)."""

    enabled = True
    min_ci = 128

    def __call__(self, x):
        wt = self.weight
        co, kd_, kh_, kw_, ci = wt.shape
        if not self.enabled or (kd_, kh_, kw_) != (3, 3, 3) or ci < self.min_ci:
            return super().__call__(x)
        b = getattr(self, "bias", None)
        st_ = self.stride if isinstance(self.stride, tuple) else (self.stride,) * 3
        pd = self.padding if isinstance(self.padding, tuple) else (self.padding,) * 3
        n, d, h, w, _ = x.shape
        assert n == 1, "배치 1 전제"
        do, ho, wo = [(m + 2 * p - 3) // s + 1 for m, p, s in zip((d, h, w), pd, st_)]
        xp = mx.pad(x, [(0, 0), (pd[0], pd[0]), (pd[1], pd[1]), (pd[2], pd[2]), (0, 0)]) if any(pd) else x
        sd, sh, sw = st_
        out = None
        for kd in range(3):
            cols = mx.concatenate([xp[:, kd:kd + sd * do:sd, kh:kh + sh * ho:sh, kw:kw + sw * wo:sw, :]
                                   for kh in range(3) for kw in range(3)], axis=-1).reshape(-1, 9 * ci)
            wm = wt[:, kd].transpose(1, 2, 3, 0).reshape(9 * ci, co)         # (kh, kw, ci) 순서 = cols 의 채널 순서
            acc = out if out is not None else (b if b is not None else mx.zeros((co,), dtype=cols.dtype))
            out = mx.addmm(acc, cols, wm)
        return out.reshape(1, do, ho, wo, co)
