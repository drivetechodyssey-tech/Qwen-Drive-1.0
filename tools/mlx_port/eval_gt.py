"""Scores the perception head runners against the demo frames' ground truth (gt.npz): torch bf16 (MPS, what the app runs now) · torch fp32 (CPU, reference) · MLX.

  .venv/bin/python tools/mlx_port/eval_gt.py --backends torch-mps,mlx            # default GPU path (MLX bf16)
  MLX_METAL_GPU_ARCH=apple9 .venv/bin/python tools/mlx_port/eval_gt.py --backends torch-cpu,mlx --mlx-dtype float32

The VLM taps are taken once per frame and stored in scratch (--taps-dir). Metrics:
  detection  over predictions with score >= thr: recall of the gt boxes (fraction with a prediction within 2 m of the center) · precision · center error of the matched boxes
  occupancy  agreement over all voxels · agreement over the non-empty gt voxels · mean per-class IoU (classes present in the gt, empty excluded)
  map        agreement over all cells · mean per-class IoU (background excluded)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--frames", default=str(ROOT / "data/demo/perception"))
ap.add_argument("--taps-dir", required=True)
ap.add_argument("--backends", default="torch-mps,mlx")
ap.add_argument("--mlx-dtype", default="bfloat16")
ap.add_argument("--thr", type=float, default=0.25)
ap.add_argument("--repeat", type=int, default=1, help="run the same frame several times and take the median time")
args = ap.parse_args()
backends = args.backends.split(",")
taps_dir = Path(args.taps_dir); taps_dir.mkdir(parents=True, exist_ok=True)
frame_dirs = sorted(p for p in Path(args.frames).iterdir() if p.is_dir())

import torch
from qwen_drive_perception import QwenDrivePerception
from qwen_drive_perception.dataset import PerceptionFrame, PerceptionProcessor

# ---------------------------------------------------------------- taps (the VLM is loaded only when needed)
def ensure_taps():
    missing = [d for d in frame_dirs if not (taps_dir / f"{d.name}.npz").exists()]
    if not missing:
        return
    from transformers import AutoTokenizer
    from qwen_drive import QwenDriveForPlanning
    holder = QwenDriveForPlanning.from_pretrained(ROOT / "Qwen-Drive-1.0-4B", dtype=torch.bfloat16, attn_implementation="sdpa")
    vlm = holder.vlm; del holder.planning_expert
    model = QwenDrivePerception.from_pretrained(ROOT / "Qwen-Drive-1.0-4B/perception", dtype=torch.bfloat16).eval()
    processor = PerceptionProcessor(AutoTokenizer.from_pretrained(ROOT / "Qwen-Drive-1.0-4B"))
    model.attach(vlm.to("mps"), processor)
    for d in missing:
        frame = PerceptionFrame(d)
        inputs, metas = processor(frame, device="mps")
        with torch.no_grad():
            vit, llm = model.taps(inputs, metas)
        np.savez(taps_dir / f"{d.name}.npz", vit=vit.float().cpu().numpy(), llm=llm.float().cpu().numpy(),
                 lidar2img=metas["lidar2img"], lidar2ego=metas["lidar2ego"],
                 meta=json.dumps({"img_shape": [list(s) for s in metas["img_shape"]], "cam_order": list(metas["cam_order"]),
                                  "dataset_type": metas["dataset_type"], "box_coord_system": metas["box_coord_system"]}))
        print(f"taps saved {d.name} ({metas['dataset_type']}, {len(metas['cam_order'])} cameras)", flush=True)
    del vlm, holder, model
    torch.mps.empty_cache()

ensure_taps()

def load_taps(d):
    z = np.load(taps_dir / f"{d.name}.npz"); m = json.loads(str(z["meta"]))
    metas = {"lidar2img": z["lidar2img"], "lidar2ego": z["lidar2ego"], "img_shape": [tuple(s) for s in m["img_shape"]],
             "cam_order": m["cam_order"], "dataset_type": m["dataset_type"], "box_coord_system": m["box_coord_system"]}
    return z["vit"], z["llm"], metas

# ---------------------------------------------------------------- runners
class TorchRunner:
    def __init__(self, device, dtype):
        self.device, self.dtype = device, dtype
        self.model = QwenDrivePerception.from_pretrained(ROOT / "Qwen-Drive-1.0-4B/perception", dtype=dtype).to(device).eval()
        self.bev = self.model.bev_modeling
    def __call__(self, vit, llm, metas):
        with torch.no_grad():
            v = torch.tensor(vit, device=self.device, dtype=self.dtype); l = torch.tensor(llm, device=self.device, dtype=self.dtype)
            if self.device == "mps": torch.mps.synchronize()
            t0 = time.perf_counter()
            outs = self.bev(v, l, [dict(metas)])
            det = self.bev.head.get_bboxes(outs, [dict(metas)])[0]
            occ = self.bev.head.get_occ(outs, [dict(metas)]); seg = self.bev.head.get_map_seg(outs, [dict(metas)])
            occ_np = occ[0].cpu().numpy(); seg_np = seg[0].cpu().numpy()
            if self.device == "mps": torch.mps.synchronize()
            dt = time.perf_counter() - t0
        return {"boxes": det["boxes"], "scores": det["scores"], "labels": det["labels"], "occ": occ_np, "map": seg_np}, dt

class MlxRunner:
    def __init__(self, dtype_name):
        import mlx.core as mx
        from qwen_drive_perception_mlx import load_model
        self.mx = mx; self.dtype = getattr(mx, dtype_name)
        self.model = load_model(ROOT / "Qwen-Drive-1.0-4B/perception", dtype=self.dtype)
    def __call__(self, vit, llm, metas):
        mx = self.mx
        from qwen_drive_perception_mlx import decode_boxes
        v = mx.array(vit).astype(self.dtype); l = mx.array(llm).astype(self.dtype); mx.eval(v, l)
        t0 = time.perf_counter()
        outs = self.model(v, l, metas)
        cls, box = outs["all_cls_scores"].astype(mx.float32), outs["all_bbox_preds"].astype(mx.float32)
        occ = mx.argmax(outs["occ_pred"], axis=-1); seg = mx.argmax(outs["seg_preds"], axis=-1)
        mx.eval(cls, box, occ, seg)
        cls_np, box_np, occ_np, seg_np = np.array(cls), np.array(box), np.array(occ)[0], np.array(seg)[0]
        dt = time.perf_counter() - t0
        head = self.model.head
        l2e = np.asarray(metas["lidar2ego"], np.float32); l2e = l2e[0] if l2e.ndim == 3 else l2e
        det = decode_boxes(cls_np, box_np, head.pc_range, head.post_center_range, l2e if metas["box_coord_system"] == "ego" else None)
        return {"boxes": det["boxes"], "scores": det["scores"], "labels": det["labels"], "occ": occ_np, "map": seg_np}, dt

def make(name):
    if name == "torch-mps": return TorchRunner("mps", torch.bfloat16)
    if name == "torch-mps-fp32": return TorchRunner("mps", torch.float32)
    if name == "torch-cpu": return TorchRunner("cpu", torch.float32)
    if name == "mlx": return MlxRunner(args.mlx_dtype)
    raise SystemExit(f"unknown runner {name}")

# ---------------------------------------------------------------- metrics
def det_metrics(pred, gt_boxes, thr):
    keep = pred["scores"] >= thr
    p = pred["boxes"][keep][:, :2]; g = gt_boxes[:, :2]
    if len(g) == 0:
        return {"recall": np.nan, "precision": np.nan, "center_err": np.nan, "n_pred": int(keep.sum())}
    if len(p) == 0:
        return {"recall": 0.0, "precision": np.nan, "center_err": np.nan, "n_pred": 0}
    d = np.linalg.norm(g[:, None] - p[None], axis=-1)       # [G, P]
    gmin = d.min(1); pmin = d.min(0)
    return {"recall": float((gmin <= 2.0).mean()), "precision": float((pmin <= 2.0).mean()),
            "center_err": float(gmin[gmin <= 2.0].mean()) if (gmin <= 2.0).any() else np.nan, "n_pred": int(keep.sum())}

def iou_mean(pred, gt, exclude):
    classes = [c for c in np.unique(gt) if c not in exclude]
    ious = []
    for c in classes:
        inter = ((pred == c) & (gt == c)).sum(); union = ((pred == c) | (gt == c)).sum()
        ious.append(inter / union if union else np.nan)
    return float(np.nanmean(ious)) if ious else np.nan

def evaluate(pred, gt):
    gocc, gmap = gt["occ"].astype(np.int64), gt["map"].astype(np.int64)
    pocc, pmap = pred["occ"].astype(np.int64), pred["map"].astype(np.int64)
    m = det_metrics(pred, gt["boxes"], args.thr)
    nonempty = gocc != 9
    m.update({"occ_agree": float((pocc == gocc).mean()), "occ_agree_nonempty": float((pocc[nonempty] == gocc[nonempty]).mean()) if nonempty.any() else np.nan,
              "occ_miou": iou_mean(pocc, gocc, {9}), "map_agree": float((pmap == gmap).mean()), "map_miou": iou_mean(pmap, gmap, {0})})
    return m

# ---------------------------------------------------------------- run
rows = {}
for name in backends:
    runner = make(name)
    tag = f"{name}({args.mlx_dtype})" if name == "mlx" else name
    for d in frame_dirs:
        vit, llm, metas = load_taps(d)
        gt = np.load(d / "gt.npz")
        times = []
        for _ in range(max(1, args.repeat)):
            pred, dt = runner(vit, llm, metas); times.append(dt)
        m = evaluate(pred, gt); m["time"] = float(np.median(times)); m["cams"] = len(metas["cam_order"]); m["dataset"] = metas["dataset_type"]
        rows.setdefault(tag, {})[d.name[:8]] = m
        print(f"[{tag}] {d.name[:8]} {metas['dataset_type']:8s} cams={m['cams']} {m['time']:.2f}s  det recall {m['recall']:.2f} prec {m['precision']:.2f} err {m['center_err']:.2f}m n={m['n_pred']}  "
              f"occ agree {m['occ_agree']*100:.2f}% non-empty {m['occ_agree_nonempty']*100:.1f}% mIoU {m['occ_miou']:.3f}  map agree {m['map_agree']*100:.2f}% mIoU {m['map_miou']:.3f}", flush=True)
    del runner
print("\n=== frame average ===")
keys = ["time", "recall", "precision", "center_err", "occ_agree", "occ_agree_nonempty", "occ_miou", "map_agree", "map_miou"]
print(f"{'runner':22s} " + " ".join(f"{k:>10s}" for k in keys))
for tag, per in rows.items():
    vals = [np.nanmean([per[f][k] for f in per]) for k in keys]
    print(f"{tag:22s} " + " ".join(f"{v:10.3f}" for v in vals))
