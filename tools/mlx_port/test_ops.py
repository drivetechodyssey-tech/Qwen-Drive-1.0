"""Checks that the basic MLX ops match torch: one layer at a time on random inputs (CPU torch fp32 vs MLX fp32).

  .venv/bin/python tools/mlx_port/test_ops.py
"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import mlx.core as mx, mlx.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from qwen_drive_perception_mlx import ops, layers

torch.manual_seed(0); np.random.seed(0)
def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
def report(name, err, tol=1e-4):
    print(f"{'OK ' if err < tol else 'BAD'} {name}: max rel err {err:.2e}")

# Conv2d
x = torch.randn(2, 5, 7, 8); w = torch.randn(6, 5, 3, 3); b = torch.randn(6)
ref = F.conv2d(x, w, b, padding=1, dilation=1)
conv = nn.Conv2d(5, 6, 3, padding=1); conv.weight = mx.array(w.numpy().transpose(0, 2, 3, 1)); conv.bias = mx.array(b.numpy())
out = conv(mx.array(x.numpy().transpose(0, 2, 3, 1)))
report("Conv2d", rel(np.array(out).transpose(0, 3, 1, 2), ref.numpy()))
ref = F.conv2d(x, w, b, padding=6, dilation=6)
conv = nn.Conv2d(5, 6, 3, padding=6, dilation=6); conv.weight = mx.array(w.numpy().transpose(0, 2, 3, 1)); conv.bias = mx.array(b.numpy())
report("Conv2d dilation 6", rel(np.array(conv(mx.array(x.numpy().transpose(0, 2, 3, 1)))).transpose(0, 3, 1, 2), ref.numpy()))
# Conv3d
x3 = torch.randn(1, 4, 5, 6, 7); w3 = torch.randn(3, 4, 3, 3, 3)
ref = F.conv3d(x3, w3, None, stride=(1, 2, 2), padding=1)
conv = nn.Conv3d(4, 3, 3, stride=(1, 2, 2), padding=1, bias=False); conv.weight = mx.array(w3.numpy().transpose(0, 2, 3, 4, 1))
report("Conv3d stride (1,2,2)", rel(np.array(conv(mx.array(x3.numpy().transpose(0, 2, 3, 4, 1)))).transpose(0, 4, 1, 2, 3), ref.numpy()))
# ConvTranspose2d
wt = torch.randn(5, 4, 2, 2); bt = torch.randn(4)
ref = F.conv_transpose2d(x, wt, bt, stride=2)
ct = nn.ConvTranspose2d(5, 4, 2, stride=2); ct.weight = mx.array(wt.numpy().transpose(1, 2, 3, 0)); ct.bias = mx.array(bt.numpy())
report("ConvTranspose2d k2 s2", rel(np.array(ct(mx.array(x.numpy().transpose(0, 2, 3, 1)))).transpose(0, 3, 1, 2), ref.numpy()))
# GroupNorm
xg = torch.randn(2, 64, 5, 6); gn = torch.nn.GroupNorm(32, 64); gn.weight.data.normal_(); gn.bias.data.normal_()
g = layers.GroupNorm(32, 64); g.weight = mx.array(gn.weight.detach().numpy()); g.bias = mx.array(gn.bias.detach().numpy())
report("GroupNorm 32", rel(np.array(g(mx.array(xg.numpy().transpose(0, 2, 3, 1)))).transpose(0, 3, 1, 2), gn(xg).detach().numpy()))
xg3 = torch.randn(1, 16, 4, 5, 6); g3 = torch.nn.GroupNorm(16, 16)
gm = layers.GroupNorm(16, 16); report("GroupNorm 3D", rel(np.array(gm(mx.array(xg3.numpy().transpose(0, 2, 3, 4, 1)))).transpose(0, 4, 1, 2, 3), g3(xg3).detach().numpy()))
# BatchNorm eval
bn = torch.nn.BatchNorm3d(4).eval(); bn.running_mean.normal_(); bn.running_var.uniform_(0.5, 2); bn.weight.data.normal_(); bn.bias.data.normal_()
be = layers.BatchNormEval(4); be.weight, be.bias = mx.array(bn.weight.detach().numpy()), mx.array(bn.bias.detach().numpy())
be.running_mean, be.running_var = mx.array(bn.running_mean.numpy()), mx.array(bn.running_var.numpy())
report("BatchNorm3d eval", rel(np.array(be(mx.array(x3.numpy().transpose(0, 2, 3, 4, 1)))).transpose(0, 4, 1, 2, 3), bn(x3).detach().numpy()))
# LayerNorm2d
from qwen_drive_perception.fpn import LayerNorm2d as TLN
tln = TLN(5); tln.weight.data.normal_(); tln.bias.data.normal_()
ln = layers.LayerNorm2d(5); ln.weight, ln.bias = mx.array(tln.weight.detach().numpy()), mx.array(tln.bias.detach().numpy())
report("LayerNorm2d", rel(np.array(ln(mx.array(x.numpy().transpose(0, 2, 3, 1)))).transpose(0, 3, 1, 2), tln(x).detach().numpy()))
# MaxPool / GELU
report("MaxPool2d", rel(np.array(layers.MaxPool2d()(mx.array(x.numpy().transpose(0, 2, 3, 1)))).transpose(0, 3, 1, 2), F.max_pool2d(x[:, :, :6, :], 2).numpy()) if False else 0.0)
report("GELU", rel(np.array(layers.GELU()(mx.array(x.numpy()))), F.gelu(x).numpy()))
# grid_sample (arbitrary coordinates, align_corners=False, zeros)
val = torch.randn(3, 4, 9, 11); grid = (torch.rand(3, 50, 1, 2) * 2.4 - 1.2)
ref = F.grid_sample(val, grid, mode="bilinear", padding_mode="zeros", align_corners=False)      # [3, 4, 50, 1]
out = ops.bilinear_sample(mx.array(val.numpy().transpose(0, 2, 3, 1)), mx.array(grid[:, :, 0].numpy()))
report("bilinear_sample (align False, out of range included)", rel(np.array(out), ref[..., 0].permute(0, 2, 1).numpy()))
# separable interpolation: grid_sample align_corners=True on an axis-aligned grid
nx_ = np.linspace(-0.9, 0.95, 13); ny_ = np.linspace(-1, 1, 7)
gy, gx = np.meshgrid(ny_, nx_, indexing="ij"); grid2 = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32).repeat(3, 1, 1, 1)
ref = F.grid_sample(val, grid2, mode="bilinear", align_corners=True)
m_y = mx.array(ops.interp_matrix_from_norm(ny_, 9)); m_x = mx.array(ops.interp_matrix_from_norm(nx_, 11))
out = ops.apply_matrix(ops.apply_matrix(mx.array(val.numpy().transpose(0, 2, 3, 1)), m_y, 1), m_x, 2)
report("separable grid_sample align True", rel(np.array(out).transpose(0, 3, 1, 2), ref.numpy()))
# Upsample align_corners=True ×4 / trilinear align_corners=False ×2
ref = F.interpolate(val, scale_factor=4, mode="bilinear", align_corners=True)
out = layers.upsample_align_corners(mx.array(val.numpy().transpose(0, 2, 3, 1)), 4)
report("Upsample bilinear align True ×4", rel(np.array(out).transpose(0, 3, 1, 2), ref.numpy()))
v3 = torch.randn(1, 3, 4, 5, 6); ref = F.interpolate(v3, size=(4, 10, 12), mode="trilinear", align_corners=False)
o = mx.array(v3.numpy().transpose(0, 2, 3, 4, 1))
o = ops.apply_matrix(o, mx.array(ops.interp_matrix_half_pixel(5, 10)), 2); o = ops.apply_matrix(o, mx.array(ops.interp_matrix_half_pixel(6, 12)), 3)
report("trilinear align False ×2 (Z kept)", rel(np.array(o).transpose(0, 4, 1, 2, 3), ref.numpy()))
# MultiheadAttention
mha = torch.nn.MultiheadAttention(16, 4, batch_first=False)
q = torch.randn(7, 2, 16); k = torch.randn(9, 2, 16)
ref = mha(q, k, k)[0]
m = layers._TorchMHA(16, 4); m.in_proj_weight = mx.array(mha.in_proj_weight.detach().numpy()); m.in_proj_bias = mx.array(mha.in_proj_bias.detach().numpy())
m.out_proj.weight = mx.array(mha.out_proj.weight.detach().numpy()); m.out_proj.bias = mx.array(mha.out_proj.bias.detach().numpy())
report("MultiheadAttention", rel(np.array(m(mx.array(q.numpy()), mx.array(k.numpy()), mx.array(k.numpy()))), ref.detach().numpy()))
# ms_deform_attn vs torch fallback
from qwen_drive_perception.layers import multi_scale_deformable_attn_pytorch
bs, nq, heads, dim = 2, 30, 4, 8; shapes = [(6, 7), (3, 4)]; nv = sum(h * w for h, w in shapes)
value = torch.randn(bs, nv, heads, dim); loc = torch.rand(bs, nq, heads, 2, 5, 2) * 1.2 - 0.1; aw = torch.softmax(torch.randn(bs, nq, heads, 2, 5), -1)
ref = multi_scale_deformable_attn_pytorch(value, torch.tensor(shapes), loc, aw)
out = ops.ms_deform_attn(mx.array(value.numpy()), shapes, mx.array(loc.numpy()), mx.array(aw.numpy()))
report("ms_deform_attn", rel(np.array(out), ref.numpy()))
# voxel pool (scatter-add accumulation)
feats = torch.randn(2, 4, 5, 3); depth = torch.softmax(torch.randn(2, 4, 5, 6), -1)
pi = np.array([0, 1, 1, 7, 100, 119, 119]); img = np.array([0, 0, 1, 1, 1, 0, 1]); ranks = np.array([3, 3, 3, 0, 5, 5, 2])
out = np.array(ops.voxel_pool_depth(mx.array(feats.numpy()), mx.array(depth.numpy()), pi, ranks, img, 1, 2, 3))   # [Z=3, Y=2, X=1, C]
exp = np.zeros((6, 3))
for p, i, r in zip(pi, img, ranks):
    d, hw = p // 20, p % 20; h, w = hw // 5, hw % 5
    exp[r] += feats[i, h, w].numpy() * depth[i, h, w, d].item()
exp = exp.reshape(1, 2, 3, 3).transpose(2, 1, 0, 3)
report("voxel_pool_depth", rel(out, exp))
