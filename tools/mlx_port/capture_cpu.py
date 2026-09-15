"""Builds the per-stage reference values by re-running only the torch perception head on CPU fp32, with the VLM taps of capture_ref.py as input.
(On MPS with torch 2.13 a reduction over a non-leading axis is silently wrong past 2^27 elements; the 6-camera spatial attention hits it.)
  .venv/bin/python tools/mlx_port/capture_cpu.py <ref.npz> <out.npz>
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from qwen_drive_perception import QwenDrivePerception
src, dst = sys.argv[1], sys.argv[2]
cams = [int(c) for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else None     # camera subset (e.g. 0 = front only)
ref = np.load(src); meta = json.loads(str(ref["meta.json"]))
sel = slice(None) if cams is None else cams
meta0 = {"lidar2img": ref["meta.lidar2img"][sel], "lidar2ego": ref["meta.lidar2ego"][sel], "img_shape": [tuple(s) for s in meta["img_shape"]][:len(ref["meta.lidar2img"][sel])],
         "dataset_type": meta["dataset_type"], "cam_order": list(np.array(meta["cam_order"])[sel]), "box_coord_system": meta["box_coord_system"]}
meta["img_shape"] = meta0["img_shape"]; meta["cam_order"] = meta0["cam_order"]
in_vit, in_llm = ref["in.vit"][sel], ref["in.llm"][sel]
model = QwenDrivePerception.from_pretrained(ROOT / "Qwen-Drive-1.0-4B/perception", dtype=torch.float32).eval()
bev = model.bev_modeling
store = {}
def put(name, obj):
    if obj is None: return
    if torch.is_tensor(obj): store[name] = obj.detach().float().cpu().numpy()
    elif isinstance(obj, (tuple, list)):
        for i, o in enumerate(obj): put(f"{name}.{i}", o)
    elif isinstance(obj, dict):
        for k, o in obj.items(): put(f"{name}.{k}", o)
names = ["adaptor", "vit_neck", "depth_net", "view_trans", "uvtr_query_proj", "head.positional_encoding", "head.transformer.uvtr_occ_proj", "head.transformer.uvtr_occ_fuse", "head.transformer.encoder", "head.transformer.decoder", "head.transformer", "head.transformer.occ_decoder", "head.feat_cropper", "head.seg_decoder", "head"] \
      + [f"head.transformer.encoder.layers.{i}" for i in range(6)] + [f"head.transformer.encoder.layers.0.attentions.{i}" for i in range(2)] + ["head.transformer.encoder.layers.0.ffns.0"]
hs = [bev.get_submodule(n).register_forward_hook(lambda m, a, o, n=n: put("fp32." + n, o)) for n in names]
torch.set_num_threads(12)
t0 = time.time()
with torch.no_grad():
    outs = bev(torch.tensor(in_vit), torch.tensor(in_llm), [dict(meta0)])
    det = bev.head.get_bboxes(outs, [dict(meta0)])[0]; occ = bev.head.get_occ(outs, [dict(meta0)]); seg = bev.head.get_map_seg(outs, [dict(meta0)])
print(f"CPU fp32 head {time.time()-t0:.1f}s")
for h in hs: h.remove()
put("fp32.final", {"boxes": torch.as_tensor(det["boxes"]), "scores": torch.as_tensor(det["scores"]), "labels": torch.as_tensor(det["labels"]), "occ": occ[0], "map": seg[0]})
# also print the difference against the MPS reference values
def rel(a, b): a, b = np.asarray(a, np.float64), np.asarray(b, np.float64); return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
for k in ([] if cams is not None else ["fp32.head.transformer.encoder.layers.0.attentions.0", "fp32.head.transformer.encoder.layers.0.attentions.1", "fp32.head.transformer.encoder.layers.5",
          "fp32.head.transformer.decoder.0", "fp32.head.transformer.4", "fp32.head.seg_decoder", "fp32.head.all_bbox_preds"]):
    print(f"  MPS vs CPU {k}: {rel(ref[k], store[k]):.2e}")
if cams is None:
    for k in ("bf16.final.boxes", "bf16.final.scores", "bf16.final.labels", "bf16.final.occ", "bf16.final.map"):
        store[k] = ref[k]
store["in.vit"], store["in.llm"] = in_vit, in_llm
store["meta.lidar2img"], store["meta.lidar2ego"] = meta0["lidar2img"], meta0["lidar2ego"]
store["meta.json"] = np.array(json.dumps(meta))
if cams is None:
    for k in ref.files:
        if k.startswith(("fp32.adaptor", "fp32.vit_neck", "fp32.depth_net", "fp32.view_trans", "fp32.uvtr_query_proj", "fp32.head.positional", "fp32.head.transformer.uvtr")): store[k] = ref[k]
else:
    names2 = ["adaptor", "vit_neck", "depth_net", "view_trans", "uvtr_query_proj", "head.positional_encoding", "head.transformer.uvtr_occ_proj", "head.transformer.uvtr_occ_fuse"]
np.savez(dst, **store); print("saved", dst)
