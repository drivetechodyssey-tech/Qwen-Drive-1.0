#!/usr/bin/env python
"""NVIDIA Alpamayo 2 Super(34B) 를 DTO Driver 의 **경로 계획 선택지**로 붙이는 작업자.

`alpamayo_worker.py`(1.5) 와 **같은 /plan · /health** 를 쓴다 — 앱은 포트만 바꾸면 된다.
프레임 디코드·자차 이력 변환도 그쪽 것을 그대로 가져다 쓴다.

1.5 와 달라서 따로 둔 것 넷
    1. **torch 로 모델 전체를 만들 수 없다.** `Alpamayo2Super.__init__` 이 32B VLM 뼈대부터
       만들어 bf16 72GB 다(64GB 에 안 들어간다). 그래서 VLM 은 MLX 4bit 으로, torch 는
       `ExpertModel` 단독(2.42B·717텐서)만 올린다. **즉 이 작업자는 다리가 있어야만 존재한다.**
    2. 프롬프트·이미지는 `helper.prepare_model_inputs` 가 만든다. 직접 `apply_chat_template`
       을 부르면 add_generation_prompt 판단이 틀려 **추론 문장이 빈 문자열**이 된다.
    3. 궤적 토큰은 `build_alpamayo2_super_tokenizer` 로 붙인다(런타임 생성이다).
    4. 카메라 번호는 1.5 와 같다(좌 0 · 전 1 · 우 2). 다만 **A2 의 규격은 6대**이고
       공식 클립은 7대를 싣는다 — 앱의 1~3대는 규격 밖이다. 돌지만 학습 구성과 다르다.

속도(● 실측, 공식 클립 카메라 7대·5,328토큰·표본1): VLM 12.6초 + 전문가 1.7초 = 14.2초.
앱은 1~3대라 프롬프트가 훨씬 짧지만, **1.5 보다 몇 배 느린 건 그대로다.**
메모리도 약 25GB 를 쓴다 — 답변 모델·탑뷰 작업자와 같이 올리면 64GB 를 넘겨 스왑한다.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

import alpamayo_worker as W          # refuse_foreign · _decode · _history_to_pose · VIEW_* · APP_POINTS 재사용

DEFAULT_VLM = os.path.expanduser("~/Projects/alpamayo-mac/a2-mlx-4bit/vlm")
DEFAULT_EXPERT = os.path.expanduser("~/Projects/alpamayo-mac/a2-mlx-4bit/expert/weights.safetensors")


class Alpamayo2Planner:
    def __init__(self, vlm: str = DEFAULT_VLM, expert: str = DEFAULT_EXPERT,
                 config_json: str | None = None, device: str = "mps"):
        import glob

        import hydra.utils as hyu
        from safetensors.torch import load_file

        from alpamayo1_5.mlx_bridge import MlxVlmFront
        from alpamayo2_super import helper
        from alpamayo2_super.config import Alpamayo2SuperConfig, build_alpamayo2_super_tokenizer
        from alpamayo2_super.models.expert import ExpertModel
        from alpamayo2_super.models.utils import fuse_traj_tokens

        self.device = device
        self.helper, self.fuse = helper, fuse_traj_tokens
        t = time.time()

        src = config_json or glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/models--nvidia--Alpamayo2-Super/snapshots/*/config.json"))[0]
        raw = json.load(open(src))
        raw.pop("vlm_name_or_path", None)          # 체크포인트 값은 gated 경로다 — 우리 변환본으로
        self.cfg = Alpamayo2SuperConfig(**raw, vlm_name_or_path=vlm)
        self.tok = build_alpamayo2_super_tokenizer(
            vlm, self.cfg.history_vocab_size, self.cfg.future_vocab_size)
        self.hist_tok = hyu.instantiate(self.cfg.hist_traj_tokenizer_cfg)
        self.fut_tok = hyu.instantiate(self.cfg.future_traj_tokenizer_cfg)
        self.eos_id = self.cfg.traj_ids["future_start"]
        self.ban_start = min(self.cfg.traj_ids["history_id0"], self.cfg.traj_ids["future_id0"])

        self.expert = ExpertModel(self.cfg.expert_config, dtype="bfloat16")
        missing, unexpected = self.expert.load_state_dict(load_file(expert), strict=False)
        if unexpected:
            raise RuntimeError(f"전문가 가중치에 남는 텐서 {len(unexpected)}개: {unexpected[:3]}")
        self.expert = self.expert.to(device).eval()

        # **프로세서는 MLX front 보다 먼저 만들어 붙들어 둔다.**
        # `mlx_vlm.load()` 가 transformers 의 AutoProcessor 등록을 자기 것으로 덮어쓴다
        # (transformers…Qwen3VLProcessor → mlx_vlm…Qwen3VLProcessor). 두 클래스는 __call__
        # 규약이 달라서(앞은 배치, 뒤는 한 장씩) 나중에 부르면 `C, H, W = image.shape` 에서 터진다.
        # 1.5 작업자는 프로세서를 먼저 만들어서 우연히 피하고 있다 — 순서를 바꾸면 안 된다.
        self.processor = helper.get_processor(self.tok, self.cfg)
        # MLX 버퍼 캐시 한도 — 없으면 이 프로세스가 혼자 기계 메모리를 다 붙든다(탑뷰 쪽 실측 2026-09-20).
        # **알파마요 경로는 미검증** — 탑뷰에서만 쟀다.
        import mlx.core as mx
        if W.MLX_CACHE_GB:
            mx.set_cache_limit(W.MLX_CACHE_GB << 30)
        self.front = MlxVlmFront(vlm)

        self.load_seconds = round(time.time() - t, 1)
        print(f"[alpamayo2] 적재 {self.load_seconds}s · 전문가 빠진 것 {len(missing)}(action_space 상수)"
              f" · front 층 {self.front.n_layers} · MPS {torch.mps.driver_allocated_memory()/1e9:.1f} GB",
              flush=True)

    @torch.inference_mode()
    def plan(self, views: dict, speed: float, nav: int, num_samples: int = 1,
             history=None, seed: int = 0, max_generation_length: int = 256) -> dict:
        from alpamayo1_5.mlx_bridge import sample_trajectories_with_front_a2

        t0 = time.perf_counter()
        used, per_cam = [], []
        for v in W.VIEW_ORDER:
            shots = views.get(v)
            if not shots:
                continue                                    # 없는 방향은 채우지 않는다
            used.append(v)
            per_cam.append(torch.stack([W._decode(b) for b in shots[-4:]]))   # (4, 3, H, W)
        if "front" not in used:
            raise ValueError("전방 프레임이 없다")

        xyz, rot = W._history_to_pose(history, speed)
        data = {
            "image_frames": torch.stack(per_cam),           # (N_cam, 4, 3, H, W) uint8
            "camera_indices": torch.tensor([W.VIEW_CAMERA_ID[v] for v in used]),
            "ego_history_xyz": xyz,
            "ego_history_rot": rot,
        }
        # helper.prepare_model_inputs 와 같은 일을 하되 **붙들어 둔 프로세서**를 쓴다
        # (그 함수는 매번 get_processor 를 불러 mlx_vlm 판을 집어 온다 — 위 주석 참고).
        messages = self.helper.create_messages(data, self.cfg)
        has_assistant = messages[-1]["role"] == "assistant" and bool(messages[-1]["content"])
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=not has_assistant,
            add_vision_id=False, continue_final_message=has_assistant)
        images = data["image_frames"].flatten(0, 1)
        images = (images.float() / 255.0) if images.dtype == torch.uint8 else images.float()
        tokenized = dict(self.processor(text=text, images=images, videos=None, padding=False,
                                        return_tensors="pt", do_rescale=False))
        traj_data = {k: data[k].to(self.device) for k in ("ego_history_xyz", "ego_history_rot")}
        td = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in tokenized.items()}
        ids = self.fuse(self.hist_tok, self.fut_tok, td.pop("input_ids"), traj_data, self.cfg.traj_ids)

        n = max(1, int(num_samples))
        torch.manual_seed(seed)
        out = self.front.run(
            ids, td["pixel_values"], td["image_grid_thw"], num_samples=n,
            max_new_tokens=max_generation_length, temperature=0.6, top_p=0.98,
            traj_token_start_idx=self.ban_start, traj_vocab_size=self.cfg.traj_vocab_size,
            eos_token_id=self.eos_id, pad_token_id=self.tok.pad_token_id,
            device=self.device, seed=seed)
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            pred_xyz, _ = sample_trajectories_with_front_a2(
                self.expert, traj_data, out, num_traj_samples=n,
                eos_token_id=self.eos_id, prefix_mask=td.get("attention_mask"))

        traj = pred_xyz.float().cpu().numpy()[0, 0][:, :W.APP_POINTS, :]
        gen = out.sequences[0, ids.shape[1]:].tolist()
        if self.eos_id in gen:                              # EOS 다음 한 토큰이 꼬리로 남는다
            gen = gen[: gen.index(self.eos_id)]
        return {
            "trajectories": np.round(traj, 3).tolist(),
            "reasoning": self.tok.decode(gen, skip_special_tokens=True).strip(),
            "nav": int(nav), "speed": round(float(speed), 2),
            "hist_src": "racebox" if history is not None else "straight",
            "real_views": used, "engine": "alpamayo2-super",
            "distance": round(float(np.linalg.norm(traj[0, -1, :2])), 1),
            "spread": round(float(np.linalg.norm(traj[:, -1, :2] - traj[0, -1, :2], axis=1).max()), 1),
            "latency": round(time.perf_counter() - t0, 2),
        }


def serve(port: int, vlm: str, expert: str, device: str):
    ref: dict = {"status": "loading", "planner": None}
    jobs: "queue.Queue" = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _json(self, code: int, body: dict):
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if W.refuse_foreign(self):
                return
            if self.path.startswith("/health"):
                return self._json(200, {"status": ref["status"], "engine": "alpamayo2-super"})
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            if W.refuse_foreign(self):
                return
            if not self.path.startswith("/plan"):
                return self._json(404, {"error": "not found"})
            if ref["status"] != "ready":
                return self._json(503, {"error": "model not ready: " + ref["status"]})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except Exception as exc:  # noqa: BLE001
                return self._json(200, {"error": f"{type(exc).__name__}: {exc}"})
            box: dict = {}
            done = threading.Event()
            jobs.put((body, box, done))
            if not done.wait(timeout=600):                  # A2 는 느리다 — 1.5 보다 넉넉히
                return self._json(200, {"error": "timeout: 600s"})
            return self._json(200, box.get("out") or {"error": "no result"})

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[alpamayo2] listening on {port}", flush=True)

    # 적재도 추론도 **메인 스레드 하나에서만** 한다 — MLX 를 쓴 스레드가 끝나면
    # thread-local CompilerCache 소멸자에서 SIGSEGV 가 난다(1.5 작업자와 같은 이유).
    try:
        ref["planner"] = Alpamayo2Planner(vlm, expert, device=device)
        ref["status"] = "ready"
        print("[alpamayo2] ready", flush=True)
    except Exception as exc:  # noqa: BLE001
        ref["status"] = f"error: {type(exc).__name__}: {exc}"
        print(f"[alpamayo2] {ref['status']}", flush=True)
    while True:
        body, box, done = jobs.get()
        try:
            box["out"] = ref["planner"].plan(
                views=body.get("views") or {}, speed=float(body.get("speed", 0.0)),
                nav=int(body.get("nav", 0)), num_samples=int(body.get("samples", 1)),
                history=body.get("history"), seed=int(body.get("seed", 0)))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()          # 로그에 남긴다 — 응답만 보면 어디서 났는지 모른다
            box["out"] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            done.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--vlm", default=DEFAULT_VLM, help="MLX 로 변환한 A2 VLM 폴더")
    ap.add_argument("--expert", default=DEFAULT_EXPERT, help="같은 변환본의 expert/weights.safetensors")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    serve(a.port, a.vlm, a.expert, a.device)


if __name__ == "__main__":
    main()
