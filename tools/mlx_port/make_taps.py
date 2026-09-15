"""Builds the perception taps of the demo frames with the MLX VLM (bf16 or 8bit) and saves them in the --taps-dir format of eval_gt.py.
  .venv/bin/python tools/mlx_port/make_taps.py --vlm Qwen-Drive-VLM-hf --out <dir> [--ref-taps <torch taps dir>]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
ap = argparse.ArgumentParser(); ap.add_argument("--vlm", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ref-taps", default=None)
ap.add_argument("--frames", default=str(ROOT / "data/demo/perception")); args = ap.parse_args()
from transformers import AutoTokenizer
from qwen_drive_perception.dataset import PerceptionFrame, PerceptionProcessor
from qwen_drive_mlx import QwenDriveVLM
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
t0 = time.time(); vlm = QwenDriveVLM(args.vlm); print(f"VLM load {time.time()-t0:.1f}s {args.vlm}")
pp = PerceptionProcessor(AutoTokenizer.from_pretrained(ROOT / "Qwen-Drive-1.0-4B"))
rel = lambda a, b: float(np.abs(a - b).mean() / np.abs(b).mean())
for d in sorted(p for p in Path(args.frames).iterdir() if p.is_dir()):
    frame = PerceptionFrame(d); inputs, metas = pp(frame, device="cpu")
    t0 = time.time()
    vit, llm = vlm.perception_taps(inputs["input_ids"].numpy(), inputs["pixel_values"].numpy(), inputs["image_grid_thw"].numpy(), len(metas["cam_order"]))
    dt = time.time() - t0
    np.savez(out / f"{d.name}.npz", vit=vit, llm=llm, lidar2img=metas["lidar2img"], lidar2ego=metas["lidar2ego"],
             meta=json.dumps({"img_shape": [list(s) for s in metas["img_shape"]], "cam_order": list(metas["cam_order"]), "dataset_type": metas["dataset_type"], "box_coord_system": metas["box_coord_system"]}))
    line = f"{d.name[:8]} {metas['dataset_type']:8s} cams {len(metas['cam_order'])} taps {dt:.2f}s"
    if args.ref_taps:
        r = np.load(Path(args.ref_taps) / f"{d.name}.npz"); line += f"  vs torch taps mean rel diff vit {rel(vit, r['vit']):.3f} llm {rel(llm, r['llm']):.3f}"
    print(line, flush=True)
