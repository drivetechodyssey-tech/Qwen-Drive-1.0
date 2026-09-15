"""MLX port of the Qwen-Drive Planning Expert (1.04B, flow matching trajectory decoder).

Ported from the torch ``qwen_drive/planning_expert.py``. Module names and list indices are as in the torch keys (only the
``planning_expert.`` prefix is stripped). The precision convention follows the torch version as well, since training was
in bf16 and that rounding is baked into the weights:
  * the Fourier frequency table and the rotary inverse frequencies and positions are built in bf16 (down to reproducing
    the coarse rounding of positions beyond 256)
  * the network runs in bf16, the flow integration (waypoint update) in fp32
The scene K/V cache comes from the 8 full attention layers of the VLM (``QwenDriveVLM.scene_cache``), one entry per 4 layers.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

__all__ = ["PlanningExpertMLX", "load_planner", "normalize_history", "denormalize_trajectory"]


# ----------------------------------------------------------------------------- trajectory normalization (numpy, same as the torch trajectory.py)

def _wrap_heading(traj: np.ndarray) -> np.ndarray:
    heading = np.remainder(traj[..., 2:3] + np.pi, 2 * np.pi) - np.pi
    return np.concatenate([traj[..., :2], heading], axis=-1)


def normalize_history(history: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Moves the oldest pose to the origin, drops that row and normalizes: [B, 16, 3] → [B, 15, 3]."""
    history = _wrap_heading(history - history[:, 0:1, :])
    return _wrap_heading(history[:, 1:, :]) / scale.reshape(1, 1, -1)


def denormalize_trajectory(traj: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return _wrap_heading(traj * scale.reshape(1, 1, -1))


# ----------------------------------------------------------------------------- layers

class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


def _mlp(cin: int, hidden: int):
    return [nn.Linear(cin, hidden), nn.SiLU(), nn.Linear(hidden, hidden)]


def run_seq(layers, x):
    for layer in layers:
        x = layer(x)
    return x


def _one_hot(index: mx.array, num_classes: int, dtype) -> mx.array:
    valid = ((index >= 0) & (index < num_classes)).astype(dtype)
    onehot = (mx.arange(num_classes)[None, :] == mx.clip(index, 0, num_classes - 1)[:, None]).astype(dtype)
    return onehot * valid[:, None]


def _rotate_half(x):
    first, second = mx.split(x, 2, axis=-1)
    return mx.concatenate([-second, first], axis=-1)


def _apply_rotary(x, cos, sin):
    """Rotates only the first rotary_dim channels of [B, L, heads, head_dim]."""
    d = cos.shape[-1]
    rot, rest = x[..., :d], x[..., d:]
    rot = rot * cos.astype(x.dtype) + _rotate_half(rot) * sin.astype(x.dtype)
    return mx.concatenate([rot, rest], axis=-1)


class PlanningExpertLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = cfg.hidden_size
        self.num_heads, self.num_kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.heads_per_group = self.num_heads // self.num_kv_heads
        qkv_out = self.num_kv_heads * (self.heads_per_group * 2 + 2) * self.head_dim
        self.input_layernorm = RMSNorm(hidden, cfg.rms_norm_eps)
        self.qkv_proj = nn.Linear(hidden, qkv_out, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)
        self.post_attention_layernorm = RMSNorm(hidden, cfg.rms_norm_eps)
        self.gate_up_proj = nn.Linear(hidden, cfg.intermediate_size * 2, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, hidden, bias=False)
        self.adaln_modulation = [nn.SiLU(), nn.Linear(hidden, 6 * hidden)]

    def _split_qkv(self, fused):
        b, l, _ = fused.shape
        hd, groups, per = self.head_dim, self.num_kv_heads, self.heads_per_group
        fused = fused.reshape(b, l, groups, (per * 2 + 2) * hd)
        gated_query = fused[..., : per * 2 * hd]
        key = fused[..., per * 2 * hd : per * 2 * hd + hd]
        value = fused[..., per * 2 * hd + hd :]
        query, gate = mx.split(gated_query, 2, axis=-1)
        return (query.reshape(b, l, self.num_heads, hd), gate.reshape(b, l, self.num_heads, hd),
                key.reshape(b, l, groups, hd), value.reshape(b, l, groups, hd))

    def __call__(self, h, scene_key, scene_value, cos, sin, condition):
        b, l, _ = h.shape
        mod = mx.split(run_seq(self.adaln_modulation, condition), 6, axis=-1)
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = (m[:, None, :] for m in mod)
        residual = h
        x = self.input_layernorm(h) * (1 + scale_attn) + shift_attn
        query, gate, key, value = self._split_qkv(self.qkv_proj(x))
        query = _apply_rotary(self.q_norm(query), cos, sin)
        key = _apply_rotary(self.k_norm(key), cos, sin)
        k_all = mx.concatenate([scene_key, key], axis=1).transpose(0, 2, 1, 3)          # [B, kv, S+L, D]
        v_all = mx.concatenate([scene_value, value], axis=1).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(query.transpose(0, 2, 1, 3), k_all, v_all, scale=self.head_dim ** -0.5)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, l, -1)
        attn = attn * mx.sigmoid(gate.reshape(b, l, -1))
        h = residual + (1 + gate_attn) * self.o_proj(attn)
        residual = h
        x = self.post_attention_layernorm(h) * (1 + scale_ffn) + shift_ffn
        g, u = mx.split(self.gate_up_proj(x), 2, axis=-1)
        return residual + (1 + gate_ffn) * self.down_proj(nn.silu(g) * u)


class PlanningExpertMLX(nn.Module):
    def __init__(self, cfg, num_future_points: int, num_history_points: int, trajectory_point_dim: int):
        super().__init__()
        self.config = cfg
        self.num_future_points, self.num_history_points, self.trajectory_point_dim = num_future_points, num_history_points, trajectory_point_dim
        hidden = cfg.hidden_size
        self.trajectory_proj = nn.Linear(trajectory_point_dim, hidden)
        self.fourier_encoder = _FourierEncoder(trajectory_point_dim, hidden, cfg.fourier_num_features, cfg.fourier_max_frequency)
        self.waypoint_embed = nn.Embedding(num_future_points, hidden)
        self.time_mlp = _mlp(cfg.time_embed_dim, hidden)
        self.nav_mlp = _mlp(cfg.nav_command_classes, hidden)
        self.ego_mlp = _mlp(cfg.ego_status_dim, hidden)
        history_dim = (num_history_points - 1) * trajectory_point_dim + cfg.nav_command_classes
        dynamics_dim = num_history_points * cfg.history_dynamics_dim
        self.history_encoder = _mlp(history_dim, hidden)
        self.history_velocity_encoder = _mlp(dynamics_dim, hidden)
        self.history_acceleration_encoder = _mlp(dynamics_dim, hidden)
        self.query_fusion = _mlp(hidden * 7, hidden)
        self.layers = [PlanningExpertLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.final_layernorm = RMSNorm(hidden, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(hidden, trajectory_point_dim)
        self.dtype = mx.bfloat16
        # rotary constants (torch WaypointRotaryEmbedding: bf16 inverse frequencies)
        self.rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        self.sections = list(cfg.mrope_section)
        exponents = np.arange(0, self.rotary_dim, 2, dtype=np.float32)
        self._inv_freq = mx.array(1.0 / (cfg.rope_theta ** (exponents / self.rotary_dim))).astype(mx.bfloat16)

    # --- embeddings
    def time_embed(self, t: mx.array) -> mx.array:
        half = self.config.time_embed_dim // 2
        decay = math.log(10000) / (half - 1)
        freqs = mx.exp(mx.arange(half).astype(mx.float32) * -decay)
        angles = self.config.time_embed_scale * t.astype(mx.float32)[:, None] * freqs[None, :]
        return mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)

    def rotary(self, positions: mx.array):
        """positions [3, B, L] → cos/sin [B, L, 1, rotary_dim] (bf16, the same rounding as torch)."""
        angles = positions.astype(self.dtype)[..., None] * self._inv_freq                      # [3, B, L, pairs]
        merged = np.array(angles[0].astype(mx.float32))
        ang_np = np.array(angles.astype(mx.float32))
        for offset, length in enumerate(self.sections[1:], start=1):
            merged[..., offset : length * 3 : 3] = ang_np[offset][..., offset : length * 3 : 3]
        emb = mx.array(merged).astype(self.dtype)
        emb = mx.concatenate([emb, emb], axis=-1)[:, :, None, :]
        return mx.cos(emb), mx.sin(emb)

    def encode_history(self, history, nav_command, velocity, acceleration):
        dt = self.dtype
        b = history.shape[0]
        nav_onehot = _one_hot(nav_command, self.config.nav_command_classes, dt)
        pose = run_seq(self.history_encoder, mx.concatenate([history.astype(dt).reshape(b, -1), nav_onehot], axis=-1))
        vel = run_seq(self.history_velocity_encoder, velocity.astype(dt).reshape(b, -1))
        acc = run_seq(self.history_acceleration_encoder, acceleration.astype(dt).reshape(b, -1))
        return pose, vel, acc

    def predict_endpoint(self, waypoints, flow_time, history_queries, scene_cache, position_anchor, nav_command, ego_status):
        dt = self.dtype
        waypoints = waypoints.astype(dt)
        b, l, _ = waypoints.shape
        pose_q, vel_q, acc_q = history_queries
        time_condition = run_seq(self.time_mlp, self.time_embed(flow_time).astype(dt))
        wp_idx = mx.arange(l)
        parts = [self.trajectory_proj(waypoints), self.fourier_encoder(waypoints),
                 mx.broadcast_to(time_condition[:, None, :], (b, l, time_condition.shape[-1])),
                 mx.broadcast_to(pose_q[:, None, :], (b, l, pose_q.shape[-1])),
                 mx.broadcast_to(self.waypoint_embed(wp_idx)[None].astype(dt), (b, l, pose_q.shape[-1])),
                 mx.broadcast_to(vel_q[:, None, :], (b, l, vel_q.shape[-1])),
                 mx.broadcast_to(acc_q[:, None, :], (b, l, acc_q.shape[-1]))]
        h = run_seq(self.query_fusion, mx.concatenate(parts, axis=-1))
        nav_onehot = _one_hot(nav_command, self.config.nav_command_classes, dt)
        condition = time_condition + run_seq(self.nav_mlp, nav_onehot) + run_seq(self.ego_mlp, ego_status.astype(dt))
        positions = position_anchor[..., None] + mx.arange(1, l + 1)[None, None, :]                     # [3, B, L]
        cos, sin = self.rotary(positions)
        per_kv = self.config.layers_per_kv
        for index, layer in enumerate(self.layers):
            sk, sv = scene_cache[index // per_kv]
            sk = mx.broadcast_to(sk, (b,) + sk.shape[1:]) if sk.shape[0] != b else sk
            sv = mx.broadcast_to(sv, (b,) + sv.shape[1:]) if sv.shape[0] != b else sv
            h = layer(h, sk.astype(dt), sv.astype(dt), cos, sin, condition)
        return self.out_proj(self.final_layernorm(h)).astype(mx.float32)

    def sample(self, scene_cache, position_anchor, history, history_velocity, history_acceleration, nav_command, ego_status,
               noise, num_steps: int, min_one_minus_t: float) -> mx.array:
        """Noise → normalized trajectory. ``num_steps`` Euler steps. Inputs are mx (history [B,15,3] normalized, noise [B,50,3] fp32)."""
        hq = self.encode_history(history, nav_command, history_velocity, history_acceleration)
        waypoints = noise.astype(mx.float32)
        step = 1.0 / num_steps
        for index in range(num_steps):
            flow_time = mx.full((waypoints.shape[0],), index * step, dtype=mx.float32)
            endpoint = self.predict_endpoint(waypoints, flow_time, hq, scene_cache, position_anchor, nav_command, ego_status)
            remaining = max(1.0 - index * step, min_one_minus_t)
            waypoints = waypoints + (endpoint - waypoints) / remaining * step
            mx.eval(waypoints)
        return waypoints


class _FourierEncoder(nn.Module):
    """Per-channel Fourier features + MLP. The frequency table is built in bf16 (training was in bf16)."""

    def __init__(self, point_dim: int, hidden: int, num_features: int, max_frequency: float):
        super().__init__()
        self.num_features, self.max_frequency = num_features, max_frequency
        self.net = _mlp(point_dim * num_features * 2, hidden)
        self._freqs = mx.array(np.logspace(0, math.log10(max_frequency), num_features)).astype(mx.bfloat16).astype(mx.float32)

    def __call__(self, waypoints):
        angles = waypoints.astype(mx.float32)[..., None] * self._freqs * (2 * math.pi)
        feats = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
        feats = feats.reshape(feats.shape[:-2] + (-1,))
        return run_seq(self.net, feats.astype(waypoints.dtype))


# ----------------------------------------------------------------------------- loader

def load_planner(model_dir: Path, planner_dir: Path) -> PlanningExpertMLX:
    """``model_dir`` = Qwen-Drive-1.0-4B (expert_config · trajectory constants), ``planner_dir`` = planner-rl."""
    import json
    cfg_all = json.loads((Path(model_dir) / "config.json").read_text())
    cfg = SimpleNamespace(**cfg_all["expert_config"])
    model = PlanningExpertMLX(cfg, cfg_all["num_future_points"], cfg_all["num_history_points"], cfg_all["trajectory_point_dim"])
    state = mx.load(str(Path(planner_dir) / "model.safetensors"))
    items = [(k[len("planning_expert."):] if k.startswith("planning_expert.") else k, v) for k, v in state.items()]
    model.load_weights(items, strict=True)
    model.eval()
    mx.eval(model.parameters())
    model.top = SimpleNamespace(trajectory_scale=np.asarray(cfg_all["trajectory_scale"], np.float32), noise_init_std=cfg_all["noise_init_std"],
                                noise_seed=cfg_all["noise_seed"], min_one_minus_t=cfg_all["min_one_minus_t"], num_inference_steps=cfg_all["num_inference_steps"],
                                max_reasoning_tokens=cfg_all["max_reasoning_tokens"], min_reasoning_tokens=cfg_all.get("min_reasoning_tokens") or 0)
    return model
