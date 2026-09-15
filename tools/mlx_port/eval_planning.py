"""Compares torch (bf16 MPS) with MLX (VLM bf16/8bit + MLX planner) on the 4 planning demo scenes: ADE and time, plus a planner-only cross-check.

  .venv/bin/python tools/mlx_port/eval_planning.py [--vlm16 Qwen-Drive-VLM-hf] [--vlm8 <8bit dir>] [--samples 6] [--seed 0]

Planner-only cross-check: torch's scene cache, anchor and noise go into the MLX planner, and the trajectory is compared with torch's (port verification).
Full cross-check: every runner reads the prompt (reasoning text included) and produces a trajectory. ADE is given for sample 0 and as minADE (6 samples).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qwen_drive import QwenDriveForPlanning, InferenceMode
from qwen_drive.benchmarks import read_scene_file
from qwen_drive.modeling_qwen_drive import _strip_thinking
from qwen_drive_mlx import QwenDriveVLM, load_planner, normalize_history, denormalize_trajectory

ap = argparse.ArgumentParser()
ap.add_argument("--vlm16", default=str(ROOT / "Qwen-Drive-VLM-hf"))
ap.add_argument("--vlm8", default=str(Path.home() / "Projects/qwen-drive-release/hf/Qwen-Drive-1.0-4B-VLM-mlx-8bit"))
ap.add_argument("--vlm4", default=str(Path.home() / "Projects/qwen-drive-release/hf/Qwen-Drive-1.0-4B-VLM-mlx-4bit"))
ap.add_argument("--variants", default="bf16,8bit", help="which MLX VLMs to run, out of bf16,8bit,4bit")
ap.add_argument("--samples", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--skip-torch", action="store_true")
args = ap.parse_args()
MODEL, PLANNER = ROOT / "Qwen-Drive-1.0-4B", ROOT / "Qwen-Drive-1.0-4B/planner-rl"

samples = list(read_scene_file(ROOT / "data/demo/planning_scenes.jsonl", image_root=ROOT / "data/demo", num_history_points=16))
print(f"{len(samples)} scenes: " + ", ".join(f"{s.token}(nav {s.scene.nav_command})" for s in samples))

def ade(traj, gt):
    d = np.linalg.norm(traj[..., :2] - gt[None, : traj.shape[1], :2], axis=-1)      # [samples, T]
    per = d.mean(-1)
    return float(per[0]), float(per.min())

# ------------------------------------------------------------------ torch reference + scene cache capture
holder = QwenDriveForPlanning.from_pretrained(MODEL, planner=PLANNER, dtype=torch.bfloat16, attn_implementation="sdpa").to("mps").eval()
proc = holder.processor
eos = holder.config.vlm_config.text_config.eos_token_id
terminators = [proc.im_end_id, eos]; closing = [proc.im_end_id] + proc.newline_ids
scale = np.asarray(holder.config.trajectory_scale, np.float32)
cfg = holder.config
rows = {}
torch_caches = {}
if not args.skip_torch:
    for s in samples:
        for mode in (InferenceMode.DIRECT_PLANNING, InferenceMode.REASONING_PLANNING):
            inputs = proc(s.scene, with_reasoning=mode is InferenceMode.REASONING_PLANNING, device="cpu")
            torch.mps.synchronize(); t0 = time.perf_counter()
            out = holder.plan_from_inputs(inputs, mode=mode, num_samples=args.samples, seed=args.seed)
            torch.mps.synchronize(); dt = time.perf_counter() - t0
            a0, amin = ade(out.trajectories, s.future_trajectory)
            rows.setdefault("torch bf16", {})[(s.token, mode.value)] = (a0, amin, dt, out.reasoning)
            print(f"[torch bf16] {s.token} {mode.value:18s} {dt:5.2f}s ADE {a0:.3f} minADE {amin:.3f}" + (f"  「{out.reasoning[:60]}…」" if out.reasoning else ""), flush=True)
            if mode is InferenceMode.DIRECT_PLANNING:
                # for the planner-only cross-check: the scene cache, anchor and noise of torch
                dev_inputs = {k: (v.to("mps") if torch.is_tensor(v) else v) for k, v in inputs.items()}
                with torch.no_grad():
                    cache, anchor = holder._prefill(dev_inputs)
                    noise = cfg.noise_init_std * holder._initial_noise(args.samples, cfg.num_future_points, args.seed, torch.device("mps"))
                    hist = torch.tensor(normalize_history(inputs["history"].numpy(), scale))
                    tile = lambda t: t.repeat_interleave(args.samples, dim=0)
                    normalized = holder.planning_expert.sample(scene_cache=cache, position_anchor=anchor.expand(-1, args.samples), history=tile(hist).to("mps"),
                        history_velocity=tile(dev_inputs["history_velocity"].float()), history_acceleration=tile(dev_inputs["history_acceleration"].float()),
                        nav_command=tile(dev_inputs["nav_command"]), ego_status=tile(dev_inputs["ego_status"].float()), noise=noise,
                        num_steps=cfg.num_inference_steps, min_one_minus_t=cfg.min_one_minus_t)
                torch_caches[s.token] = {"cache": [(k.float().cpu().numpy(), v.float().cpu().numpy()) for k, v in cache], "anchor": anchor.cpu().numpy(),
                                         "noise": noise.cpu().numpy(), "normalized": normalized.float().cpu().numpy(), "inputs": inputs}

# ------------------------------------------------------------------ MLX planner-only cross-check (torch cache as input)
planner = load_planner(MODEL, PLANNER)
def mlx_plan(scene_cache, anchor, inputs, noise):
    n = args.samples
    hist = normalize_history(inputs["history"].numpy(), scale)
    tile = lambda a: np.repeat(np.asarray(a), n, axis=0)
    normalized = planner.sample(scene_cache=[(mx.array(k).astype(mx.bfloat16), mx.array(v).astype(mx.bfloat16)) for k, v in scene_cache],
        position_anchor=mx.array(np.repeat(np.asarray(anchor, np.int64), n, axis=1)), history=mx.array(tile(hist)),
        history_velocity=mx.array(tile(inputs["history_velocity"].numpy().astype(np.float32))), history_acceleration=mx.array(tile(inputs["history_acceleration"].numpy().astype(np.float32))),
        nav_command=mx.array(tile(inputs["nav_command"].numpy())), ego_status=mx.array(tile(inputs["ego_status"].numpy().astype(np.float32))),
        noise=mx.array(noise), num_steps=cfg.num_inference_steps, min_one_minus_t=cfg.min_one_minus_t)
    return np.array(normalized)
if torch_caches:
    print("\n=== planner-only cross-check (torch scene cache and noise → MLX planner vs torch planner) ===")
    for s in samples:
        tc = torch_caches[s.token]
        t0 = time.perf_counter(); norm_mlx = mlx_plan(tc["cache"], tc["anchor"], tc["inputs"], tc["noise"]); dt = time.perf_counter() - t0
        traj_t = denormalize_trajectory(tc["normalized"], scale); traj_m = denormalize_trajectory(norm_mlx, scale)
        diff = np.linalg.norm(traj_t[..., :2] - traj_m[..., :2], axis=-1)
        print(f"  {s.token}: trajectory diff mean {diff.mean():.3f} m max {diff.max():.3f} m · MLX planner {dt:.2f}s · ADE torch {ade(traj_t, s.future_trajectory)[0]:.3f} / MLX {ade(traj_m, s.future_trajectory)[0]:.3f}")

# ------------------------------------------------------------------ full MLX (VLM bf16 / 8bit)
tok = proc.tokenizer
for tag, path in (("MLX bf16", args.vlm16), ("MLX 8bit", args.vlm8), ("MLX 4bit", args.vlm4)):
    if tag.split()[1] not in args.variants.split(","):
        continue
    if not Path(path).exists():
        print(f"{tag}: {path} not found, skipping"); continue
    vlm = QwenDriveVLM(path)
    for s in samples:
        for mode in ("direct_planning", "reasoning_planning"):
            reasoning = mode == "reasoning_planning"
            inputs = proc(s.scene, with_reasoning=reasoning, device="cpu")
            t0 = time.perf_counter()
            pre = vlm.prefill(inputs["input_ids"].numpy(), inputs["pixel_values"].numpy(), inputs["image_grid_thw"].numpy(), want_logits=reasoning)
            text = None; extra = 0
            if reasoning:
                content = vlm.generate_closed_turn(pre, terminators, closing, cfg.max_reasoning_tokens, cfg.min_reasoning_tokens or 0)
                text = _strip_thinking(tok.decode(content, skip_special_tokens=True)); extra = len(content) + len(closing)
            t_pre = time.perf_counter() - t0
            cache = [(np.array(k.astype(mx.float32)), np.array(v.astype(mx.float32))) for k, v in vlm.scene_cache(pre["cache"])]
            anchor = vlm.anchor(pre, extra)
            noise = (cfg.noise_init_std * holder._initial_noise(args.samples, cfg.num_future_points, args.seed, torch.device("mps"))).cpu().numpy()
            traj = denormalize_trajectory(mlx_plan(cache, anchor, inputs, noise), scale)
            dt = time.perf_counter() - t0
            a0, amin = ade(traj, s.future_trajectory)
            rows.setdefault(tag, {})[(s.token, mode)] = (a0, amin, dt, text)
            line = f"[{tag}] {s.token} {mode:18s} {dt:5.2f}s (prefill{'+reasoning' if reasoning else ''} {t_pre:.2f}) ADE {a0:.3f} minADE {amin:.3f}"
            if mode == "direct_planning" and s.token in torch_caches:
                tc = torch_caches[s.token]
                kv_err = np.mean([np.abs(k - tk).mean() / np.abs(tk).mean() for (k, _), (tk, _) in zip(cache, tc["cache"])])
                line += f"  K cache vs torch mean rel diff {kv_err:.3f} anchor {anchor[:, 0].tolist()} vs {tc['anchor'][:, 0].tolist()}"
            if text: line += f"  「{text[:60]}…」"
            print(line, flush=True)
    del vlm

print("\n=== scene average (ADE sample 0 / minADE / time) ===")
for tag, per in rows.items():
    for mode in ("direct_planning", "reasoning_planning"):
        vals = [v for (tk, m), v in per.items() if m == mode]
        if vals:
            print(f"{tag:10s} {mode:18s} ADE {np.mean([v[0] for v in vals]):.3f}  minADE {np.mean([v[1] for v in vals]):.3f}  {np.mean([v[2] for v in vals]):.2f}s")
