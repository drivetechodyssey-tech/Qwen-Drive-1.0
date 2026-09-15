"""Cross-checks the MLX perception head stage by stage against the torch reference values (the npz of capture_ref.py).

  MLX_METAL_GPU_ARCH=apple9 .venv/bin/python tools/mlx_port/compare_ref.py <ref.npz> [--dtype float32|bfloat16] [--crop]

On M5 the default MLX path runs fp32 matmuls at bf16 precision (relative error ~1e-3). An exact fp32 cross-check needs apple9 forced.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qwen_drive_perception_mlx import load_model, decode_boxes
from qwen_drive_perception_mlx.layers import run_seq

ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("--dtype", default="float32"); ap.add_argument("--crop", action="store_true")
ap.add_argument("--skip-occ", action="store_true")
args = ap.parse_args()
dtype = getattr(mx, args.dtype)
ref = np.load(args.ref)
meta = json.loads(str(ref["meta.json"]))
img_meta = {"lidar2img": ref["meta.lidar2img"], "lidar2ego": ref["meta.lidar2ego"], "img_shape": [tuple(s) for s in meta["img_shape"]],
            "dataset_type": meta["dataset_type"], "cam_order": meta["cam_order"], "box_coord_system": meta["box_coord_system"]}

def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
def cl2cf(x):   # channel-last → channel-first (numpy)
    x = np.array(x.astype(mx.float32)); return np.moveaxis(x, -1, 1)
def check(name, mine, key, transform=None):
    r = ref[key]; m = np.asarray(mine, np.float32)
    if transform: m = transform(m)
    if m.shape != r.shape:
        print(f"SHAPE {name}: mine {m.shape} vs ref {r.shape}"); return
    e = rel(m, r); print(f"{'OK ' if e < 3e-2 else 'BAD'} {name:44s} rel err {e:.2e}   {m.shape}")

t0 = time.time()
model = load_model(ROOT / "Qwen-Drive-1.0-4B/perception", dtype=dtype)
model.view_trans.crop_frustum = args.crop
model.head.transformer.skip_occ = args.skip_occ
print(f"load {time.time()-t0:.1f}s dtype={args.dtype} crop={args.crop}")

vit_in = mx.array(ref["in.vit"]).astype(dtype); llm_in = mx.array(ref["in.llm"]).astype(dtype)

# ---- per stage (BEVFormerModelV2.__call__ written out)
n = llm_in.shape[0]
mlvl_cl = model.adaptor(llm_in)
for i, f in enumerate(mlvl_cl):
    check(f"adaptor.{i}", cl2cf(f), f"fp32.adaptor.{i}")
vit = model.vit_neck(vit_in)[0]; check("vit_neck.0", cl2cf(vit), "fp32.vit_neck.0")
dlog = model.depth_net(vit); check("depth_net", cl2cf(dlog), "fp32.depth_net")
depth = mx.softmax(dlog.astype(mx.float32), axis=-1).astype(vit.dtype)
lidar2img = img_meta["lidar2img"].astype(np.float32); lidar2ego0 = img_meta["lidar2ego"][0].astype(np.float32)
geom = model.view_trans.prepare(lidar2img, lidar2ego0)
print(f"   valid frustum points {len(geom['ranks'])}  bounds lo={geom['lo']} hi={geom['hi']}")
mx.eval(depth); t0 = time.time()
voxel = model.view_trans(vit, depth, geom); mx.eval(voxel); print(f"   view_trans {time.time()-t0:.2f}s")
check("view_trans (B,C,Z,Y,X)", np.array(voxel.astype(mx.float32)).transpose(0, 4, 1, 2, 3), "fp32.view_trans")
b, z, y, x, c = voxel.shape
bev_tokens = model.uvtr_query_proj(voxel.transpose(0, 2, 3, 4, 1).reshape(b, y, x, c * z))
check("uvtr_query_proj", cl2cf(bev_tokens), "fp32.uvtr_query_proj")
bev_tokens = bev_tokens.reshape(y * x, c)
head = model.head; tr = head.transformer
mlvl = [f.reshape((1, n) + f.shape[1:]) for f in mlvl_cl]
enc_geom = tr.encoder.geometry(head.bev_h, head.bev_w, lidar2img, lidar2ego0, tuple(img_meta["img_shape"][0]))
print(f"   cross attention max_len {enc_geom['rebatch']['indices'].shape}")
bev_pos = head.positional_encoding(head.bev_h, head.bev_w).astype(dtype)
check("positional_encoding", np.array(bev_pos.astype(mx.float32)).reshape(1, head.bev_h, head.bev_w, -1).transpose(0, 3, 1, 2), "fp32.head.positional_encoding")
object_query_embeds = head.query_embedding.weight.astype(dtype)
bev_queries = head.bev_embedding.weight.astype(dtype) + bev_tokens.astype(dtype)

feats, spatial_shapes = [], []
for lvl, feat in enumerate(mlvl):
    _, nn_, h, w, cc = feat.shape
    feats.append(feat.reshape(1, nn_, h * w, cc).transpose(1, 0, 2, 3) + tr.level_embeds[lvl].astype(dtype)); spatial_shapes.append((h, w))
key_value = mx.concatenate(feats, axis=2).transpose(0, 2, 1, 3)
bev_query = bev_queries[None]; bev_pos_b = bev_pos[None]
enc = tr.encoder
ref_2d = mx.array(enc_geom["ref_2d"]).astype(dtype)[None, :, None, :]
hybrid_ref_2d = mx.broadcast_to(ref_2d, (2, ref_2d.shape[1], 1, 2))
ref_cam = mx.array(enc_geom["ref_cam"])[:, None].astype(dtype)
t0 = time.time()
q = bev_query
for i, layer in enumerate(enc.layers):
    if i == 0:
        a0 = layer.attentions[0](q, bev_pos_b, hybrid_ref_2d, [(head.bev_h, head.bev_w)]); check("enc.layer0.attn0 (temporal)", np.array(a0.astype(mx.float32)), "fp32.head.transformer.encoder.layers.0.attentions.0")
        a0n = layer.norms[0](a0)
        a1 = layer.attentions[1](a0n, key_value, None, ref_cam, enc_geom["rebatch"], spatial_shapes); check("enc.layer0.attn1 (spatial)", np.array(a1.astype(mx.float32)), "fp32.head.transformer.encoder.layers.0.attentions.1")
        f0 = layer.ffns[0](layer.norms[1](a1)); check("enc.layer0.ffn", np.array(f0.astype(mx.float32)), "fp32.head.transformer.encoder.layers.0.ffns.0")
    q = layer(q, key_value, bev_pos_b, hybrid_ref_2d, ref_cam, enc_geom["rebatch"], [(head.bev_h, head.bev_w)], spatial_shapes)
    check(f"enc.layer{i}", np.array(q.astype(mx.float32)), f"fp32.head.transformer.encoder.layers.{i}")
mx.eval(q); print(f"   encoder, 6 layers {time.time()-t0:.2f}s")
bev_embed = q
bev_feat_ego = bev_embed.reshape(1, head.bev_h, head.bev_w, -1)
query_pos, query = mx.split(object_query_embeds, 2, axis=1)
query_pos = query_pos[None]; query = query[None]
reference_points = mx.sigmoid(tr.reference_points(query_pos))
check("init_reference", np.array(reference_points.astype(mx.float32)), "fp32.head.transformer.2")
t0 = time.time()
states, refs = tr.decoder(query.transpose(1, 0, 2), bev_embed.transpose(1, 0, 2), query_pos.transpose(1, 0, 2), reference_points, head.reg_branches, [(head.bev_h, head.bev_w)])
mx.eval(states); print(f"   decoder {time.time()-t0:.2f}s")
check("decoder.states", np.array(states.astype(mx.float32)), "fp32.head.transformer.decoder.0")
check("decoder.refs", np.array(refs.astype(mx.float32)), "fp32.head.transformer.decoder.1")
if not args.skip_occ:
    t0 = time.time()
    mats = tr.occ_matrices(head.bev_h, head.bev_w, img_meta["dataset_type"])
    vol = bev_feat_ego.reshape(1, head.bev_h, head.bev_w, tr.middle_dims, tr.occ_pillar_h).transpose(0, 4, 1, 2, 3)
    bev_feat = tr._adapt_volume(vol, mats)
    uvtr = tr.uvtr_occ_proj(tr._adapt_volume(voxel.astype(bev_feat.dtype), mats)); check("uvtr_occ_proj", np.array(uvtr.astype(mx.float32)).transpose(0, 4, 1, 2, 3), "fp32.head.transformer.uvtr_occ_proj")
    fuse = tr.uvtr_occ_fuse(mx.concatenate([bev_feat, uvtr], axis=-1)); check("uvtr_occ_fuse", np.array(fuse.astype(mx.float32)).transpose(0, 4, 1, 2, 3), "fp32.head.transformer.uvtr_occ_fuse")
    bev_feat = bev_feat + fuse
    occ_feat = tr.occ_decoder(bev_feat); check("occ_decoder", np.array(occ_feat.astype(mx.float32)).transpose(0, 4, 1, 2, 3), "fp32.head.transformer.occ_decoder")
    occ_pred = run_seq(tr.occ_pred_head, occ_feat.transpose(0, 3, 2, 1, 4)); mx.eval(occ_pred); print(f"   occupancy branch {time.time()-t0:.2f}s")
    check("occ_pred", np.array(occ_pred.astype(mx.float32)), "fp32.head.transformer.4")
crop = head.feat_cropper(bev_feat_ego); check("feat_cropper", cl2cf(crop), "fp32.head.feat_cropper")
seg = head.seg_decoder(crop); check("seg_decoder", cl2cf(seg), "fp32.head.seg_decoder")

# ---- whole forward at once + final results
mx.eval(seg)
for i in range(3):
    t0 = time.time(); outs = model(vit_in, llm_in, img_meta); mx.eval(outs["all_cls_scores"], outs["seg_preds"], outs["occ_pred"] if outs["occ_pred"] is not None else outs["seg_preds"]); dt = time.time() - t0
print(f"full forward (3rd run) {dt:.2f}s  [{args.dtype}, crop={args.crop}, skip_occ={args.skip_occ}]")
check("all_cls_scores", np.array(outs["all_cls_scores"].astype(mx.float32)), "fp32.head.all_cls_scores")
check("all_bbox_preds", np.array(outs["all_bbox_preds"].astype(mx.float32)), "fp32.head.all_bbox_preds")
det = decode_boxes(np.array(outs["all_cls_scores"].astype(mx.float32)), np.array(outs["all_bbox_preds"].astype(mx.float32)), head.pc_range, head.post_center_range,
                   lidar2ego0 if img_meta["box_coord_system"] == "ego" else None)
occ_cls = np.array(mx.argmax(outs["occ_pred"], axis=-1))[0] if outs["occ_pred"] is not None else None
map_cls = np.array(mx.argmax(outs["seg_preds"], axis=-1))[0]
for tag in ("fp32", "bf16"):
    rb, rs = ref[f"{tag}.final.boxes"], ref[f"{tag}.final.scores"]
    nb = min(len(det["boxes"]), len(rb))
    d = np.linalg.norm(det["boxes"][:nb, :2] - rb[:nb, :2], axis=1)
    print(f"[vs torch {tag}] boxes {len(det['boxes'])} (ref {len(rb)}) · top 20 center distance median {np.median(d[:20]):.3f} m max {d[:20].max():.3f} m · top 20 score diff max {np.abs(det['scores'][:20]-rs[:20]).max():.4f}")
    if occ_cls is not None:
        ro = ref[f"{tag}.final.occ"].astype(np.int64); print(f"   occupancy class agreement {(occ_cls == ro).mean()*100:.2f}% · of {(ro != 9).sum()} non-empty voxels {((occ_cls == ro) & (ro != 9)).sum()} agree")
    rm = ref[f"{tag}.final.map"].astype(np.int64); print(f"   map class agreement {(map_cls == rm).mean()*100:.2f}%")
