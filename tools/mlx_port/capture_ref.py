"""Captures the reference values used to verify the MLX port.

For one demo frame, saves to npz (1) the two VLM taps (img_vit_feats · img_llm_feats, computed in bf16) and img_metas,
(2) the per-stage outputs of the torch perception head run in fp32, (3) the final outputs of the bf16 run.
The MLX version takes (1) as its input and is compared stage by stage against (2) and on the final outputs against (3).

  .venv/bin/python tools/mlx_port/capture_ref.py <frame_token> <out.npz> [--cams front]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qwen_drive import QwenDriveForPlanning
from qwen_drive_perception import QwenDrivePerception
from qwen_drive_perception.dataset import PerceptionFrame, PerceptionProcessor
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("token"); ap.add_argument("out"); ap.add_argument("--device", default="mps")
args = ap.parse_args()
dev = args.device
t0 = time.time()
holder = QwenDriveForPlanning.from_pretrained(ROOT / "Qwen-Drive-1.0-4B", dtype=torch.bfloat16, attn_implementation="sdpa")
vlm = holder.vlm; del holder.planning_expert
model = QwenDrivePerception.from_pretrained(ROOT / "Qwen-Drive-1.0-4B/perception", dtype=torch.bfloat16).to(dev).eval()
processor = PerceptionProcessor(AutoTokenizer.from_pretrained(ROOT / "Qwen-Drive-1.0-4B"))
model.attach(vlm.to(dev), processor)
print(f"load {time.time()-t0:.1f}s", flush=True)

frame = PerceptionFrame(ROOT / "data/demo/perception" / args.token)
inputs, img_metas = processor(frame, device=dev)
meta0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in img_metas.items()}

store = {}
def put(name, obj):
    if obj is None: return
    if torch.is_tensor(obj): store[name] = obj.detach().float().cpu().numpy()
    elif isinstance(obj, (tuple, list)):
        for i, o in enumerate(obj): put(f"{name}.{i}", o)
    elif isinstance(obj, dict):
        for k, o in obj.items(): put(f"{name}.{k}", o)

# (1) VLM taps: intercept the input of bev_modeling
taps = {}
def pre_hook(mod, args_, kwargs_):
    taps["vit"], taps["llm"] = kwargs_["img_vit_feats"], kwargs_["img_llm_feats"]
h = model.bev_modeling.register_forward_pre_hook(pre_hook, with_kwargs=True)
t0 = time.time()
with torch.no_grad():
    res_bf16 = model.infer(inputs, img_metas)
torch.mps.synchronize() if dev == "mps" else None
print(f"bf16 infer (VLM included) {time.time()-t0:.1f}s, boxes {len(res_bf16['boxes'])}", flush=True)
h.remove()
put("in.vit", taps["vit"]); put("in.llm", taps["llm"])
put("bf16.final", {k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v) for k, v in res_bf16.items()})

# time of the bf16 head alone
bev = model.bev_modeling
with torch.no_grad():
    for _ in range(2):
        torch.mps.synchronize(); t0 = time.time()
        outs = bev(taps["vit"], taps["llm"], [dict(meta0)])
        torch.mps.synchronize(); print(f"bf16 head (no crop) {time.time()-t0:.2f}s", flush=True)
put("bf16.outs", outs)

# (2) fp32, per stage
bev = bev.float()
names = ["adaptor", "vit_neck", "depth_net", "view_trans", "uvtr_query_proj",
         "head.positional_encoding", "head.transformer.encoder", "head.transformer.decoder",
         "head.transformer", "head.transformer.occ_decoder", "head.transformer.uvtr_occ_proj", "head.transformer.uvtr_occ_fuse",
         "head.feat_cropper", "head.seg_decoder", "head"] + [f"head.transformer.encoder.layers.{i}" for i in range(6)] \
        + [f"head.transformer.encoder.layers.0.attentions.{i}" for i in range(2)] + ["head.transformer.encoder.layers.0.ffns.0"] \
        + [f"head.transformer.decoder.layers.{i}" for i in range(6)]
handles = []
for n in names:
    mod = bev.get_submodule(n)
    handles.append(mod.register_forward_hook(lambda m, a, o, n=n: put("fp32." + n, o)))
with torch.no_grad():
    torch.mps.synchronize(); t0 = time.time()
    outs32 = bev(taps["vit"].float(), taps["llm"].float(), [dict(meta0)])
    torch.mps.synchronize(); print(f"fp32 head {time.time()-t0:.2f}s", flush=True)
    det = bev.head.get_bboxes(outs32, [dict(meta0)])[0]
    occ = bev.head.get_occ(outs32, [dict(meta0)])
    seg = bev.head.get_map_seg(outs32, [dict(meta0)])
for hh in handles: hh.remove()
put("fp32.final", {"boxes": torch.as_tensor(det["boxes"]), "scores": torch.as_tensor(det["scores"]),
                   "labels": torch.as_tensor(det["labels"]), "occ": occ[0], "map": seg[0]})

meta_np = {"lidar2img": meta0["lidar2img"], "lidar2ego": meta0["lidar2ego"]}
meta_json = {"img_shape": [list(s) for s in meta0["img_shape"]], "cam_order": list(meta0["cam_order"]),
             "dataset_type": meta0["dataset_type"], "box_coord_system": meta0["box_coord_system"], "token": args.token}
store["meta.lidar2img"] = meta_np["lidar2img"]; store["meta.lidar2ego"] = meta_np["lidar2ego"]
store["meta.json"] = np.array(json.dumps(meta_json))
np.savez(args.out, **store)
print("saved:", args.out, len(store), "entries", f"{Path(args.out).stat().st_size/1e6:.0f}MB")
for k in sorted(store):
    if k.startswith(("in.", "fp32.head.transformer.", "fp32.view_trans", "fp32.final", "bf16.final")) and store[k].ndim > 0:
        print(f"  {k}: {store[k].shape}")
