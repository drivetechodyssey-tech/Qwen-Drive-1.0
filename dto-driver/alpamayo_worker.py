#!/usr/bin/env python
"""NVIDIA Alpamayo 1.5 를 DTO Driver 의 **경로 계획 선택지**로 붙이는 작업자.

bev_worker 의 ``POST /plan`` 과 **같은 요청·같은 응답**을 쓴다. 그래서 앱은 포트만 바꾸면 된다.
탑뷰·점유·지도는 그대로 Qwen-Drive 가 만든다 — Alpamayo 는 궤적과 판단 문장만 낸다.

따로 프로세스를 두는 이유
    Alpamayo 는 torch/MPS 에 24GB 를 쓰는 별개 모델이라 MLX 로 도는 bev_worker 안에 같이
    올릴 수 없다. 고를 때만 띄우고 끄면 내린다.

Qwen-Drive 플래너와 다른 점 셋 — 어댑터가 메우는 부분이다
    1. **프레임 간격**: 이 모델은 0.1초 간격 4장(0.4초 창)을 본다. 앱 기본 버퍼는 0.5초 간격
       4장(1.5초 창)이라 그대로 주면 규격 밖이다. 앱이 이 엔진에는 촘촘한 버퍼를 보낸다.
    2. **카메라 이름**: front/left/right 를 학습 때 쓰던 번호로 옮긴다
       (1=front wide 120°, 0=cross left, 2=cross right).
    3. **자차 자세**: 앱은 위치 16점만 준다. 이 모델은 점마다 3x3 회전도 받으므로
       진행 방향으로 yaw 를 만들어 채운다 (RaceBox 가 자세를 주지 않는다).

궤적은 6.4초 64점으로 나오는데 앱 화면은 5초 50점을 그린다 — **앞 50점만 돌려준다.**
"""
from __future__ import annotations

import argparse
import base64
import io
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
from PIL import Image

# MLX 버퍼 캐시 한도(GB). 0 = 한도 없음(MLX 기본). --mlx-cache-gb 로 바꾼다.
MLX_CACHE_GB = 4

# 학습 때의 카메라 번호. load_physical_aiavdataset 의 표와 같다.
VIEW_CAMERA_ID = {"left": 0, "front": 1, "right": 2}
VIEW_ORDER = ("left", "front", "right")          # 번호 순서대로 넣어야 한다
NAV_TEXT = {0: None, 1: "Turn left at the next intersection", 2: "Turn right at the next intersection"}
APP_POINTS = 50                                  # 앱 화면이 그리는 점 수 (10Hz · 5초)


def refuse_foreign(handler: BaseHTTPRequestHandler) -> bool:
    """앱(app.py)이 부른 요청만 받는다. 아니면 403 을 보내고 True. GET·POST 둘 다 맨 앞에서 부른다.

    브라우저는 이 맥 안에 있어서, 열어 둔 다른 웹페이지가 127.0.0.1 로 요청을 보내 모델을 돌릴 수 있다.
    앱은 urllib 로 부르므로 Origin 이 없다 → Origin 이 있으면 브라우저가 보낸 것이니 전부 거절한다.
    Host 가 이 맥 주소가 아니면 자기 도메인을 127.0.0.1 로 바꿔치기한 것(DNS 리바인딩)이다 → 거절.
    alpamayo2_worker 도 이 함수를 쓴다. bev_worker 는 다른 가상환경이라 같은 검사를 따로 가진다.
    """
    origin = handler.headers.get("Origin")
    host = (handler.headers.get("Host") or "").rsplit(":", 1)[0]
    if origin or (host and host not in ("127.0.0.1", "localhost", "[::1]")):
        handler.send_error(403, "cross-origin request refused")
        return True
    return False


def _decode(b64: str) -> torch.Tensor:
    """JPEG base64 → (3, H, W) uint8"""
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


def _history_to_pose(history, speed: float, n: int = 16, dt: float = 0.1):
    """앱의 위치 16점 → (xyz, rot). 회전은 진행 방향에서 만든다.

    앱이 주는 history 는 현재 자차 좌표계의 (n, 3), 오래된 것부터, 마지막이 원점이다.
    없으면 등속 직진으로 채운다 — bev_worker 가 하던 것과 같은 대체값이다.
    """
    if history is not None and np.shape(history) == (n, 3):
        xyz = np.asarray(history, np.float32).copy()
        xyz[-1] = 0.0
    else:
        t = -np.arange(n)[::-1] * dt                      # -1.5 … 0.0 초
        xyz = np.stack([max(0.0, speed) * t, np.zeros(n), np.zeros(n)], 1).astype(np.float32)

    d = np.diff(xyz[:, :2], axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    yaw = np.concatenate([yaw[:1], yaw])                  # 첫 점은 다음 구간 방향을 쓴다
    still = np.linalg.norm(d, axis=1) < 1e-3              # 멈춰 있으면 방향이 정의되지 않는다
    yaw[1:][still] = 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.zeros((n, 3, 3), np.float32)
    rot[:, 0, 0], rot[:, 0, 1] = c, -s
    rot[:, 1, 0], rot[:, 1, 1] = s, c
    rot[:, 2, 2] = 1.0
    return (torch.from_numpy(xyz).float()[None, None],
            torch.from_numpy(rot).float()[None, None])


def _texts(x) -> list:
    """겹친 것 어디에 있든 문자열만 순서대로 뽑는다.

    모델은 판단 문장을 **numpy 배열**로 담아 돌려준다 (extract_text_tokens 뒤에
    `np.array(...).reshape(B, ns, nj)`). 리스트만 훑으면 한 글자도 못 찾는다.
    """
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, str):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for i in x for t in _texts(i)]
    return []


class AlpamayoPlanner:
    def __init__(self, model_id: str, device: str = "mps", vlm_config: str | None = None,
                 mlx_vlm: str | None = None):
        """``mlx_vlm`` 을 주면 VLM 만 MLX 판으로 갈아 끼운다(다리).

        전문가·action 헤드·확산은 torch 그대로고, VLM 이 만든 층별 KV 만 넘겨받는다.
        torch 가 VLM 을 안 올려도 되므로 24GB → 약 11GB(4bit 기준)로 내려가고,
        공식 클립 표본 6개에서 13.5초 → 4.0초였다(판단 문장은 torch 와 같았다).
        """
        from alpamayo1_5 import helper
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        from alpamayo1_5.models.token_utils import to_special_token

        if vlm_config:                                     # gated 저장소 승인 전이면 공개 동일본으로
            os.environ["ALPAMAYO_VLM_CONFIG"] = vlm_config
        self.helper = helper
        self.device = device
        t = time.time()
        self.model = Alpamayo1_5.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
        self.processor = helper.get_processor(self.model.tokenizer)
        self.front = None
        self.eos_id = self.model.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start"))
        if mlx_vlm:                                        # 안 주면 torch 가 VLM 까지 다 한다 — MLX 는 건드리지 않는다
            import gc

            import mlx.core as mx
            from alpamayo1_5.mlx_bridge import MlxVlmFront

            # MLX 는 놓은 GPU 버퍼를 OS 에 안 돌려주고 캐시에 쌓는다. 한도를 안 주면 기계가 권하는 최대
            # 작업집합(64GB 에서 53GB)까지 붙들어, 같은 기계의 앱·탑뷰 작업자를 스왑으로 민다.
            # 탑뷰 쪽 실측(2026-09-20): 4GB 와 16GB 가 속도 차이가 없다. **여기 알파마요 경로는 미검증.**
            if MLX_CACHE_GB:
                mx.set_cache_limit(MLX_CACHE_GB << 30)

            self.model.vlm = None                          # 다리를 쓰면 torch VLM 은 쓸 일이 없다
            gc.collect(); torch.mps.empty_cache()
            self.front = MlxVlmFront(mlx_vlm)
        self.load_seconds = round(time.time() - t, 1)
        print(f"[alpamayo] 적재 {self.load_seconds}s · attn={self.model.config.attn_implementation} "
              f"· front={'MLX ' + mlx_vlm.rstrip('/').split('/')[-2] if mlx_vlm else 'torch'}"
              f" · MPS {torch.mps.driver_allocated_memory()/1e9:.1f} GB", flush=True)

    @torch.inference_mode()
    def plan(self, views: dict, speed: float, nav: int, num_samples: int = 1,
             history=None, seed: int = 0, max_generation_length: int = 256) -> dict:
        t0 = time.perf_counter()
        used, frames = [], []
        for v in VIEW_ORDER:
            shots = views.get(v)
            if not shots:
                continue                                   # 없는 방향은 **채우지 않는다**
            used.append(v)
            frames.extend(_decode(b) for b in shots[-4:])
        if "front" not in used:
            raise ValueError("전방 프레임이 없다")
        cam_idx = torch.tensor([VIEW_CAMERA_ID[v] for v in used])

        messages = self.helper.create_message(
            frames=torch.stack(frames), camera_indices=cam_idx,
            num_frames_per_camera=4, nav_text=NAV_TEXT.get(int(nav)))
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            continue_final_message=True, return_dict=True, return_tensors="pt")
        xyz, rot = _history_to_pose(history, speed)
        data = self.helper.to_device(
            {"tokenized_data": inputs, "ego_history_xyz": xyz, "ego_history_rot": rot}, self.device)

        n_samples = max(1, int(num_samples))
        torch.manual_seed(seed)
        # autocast 는 mps 로 걸어야 한다 — 안 걸면 fp32 노이즈 × bf16 가중치가
        # PyTorch 예외가 아니라 Metal 단언으로 프로세스를 죽인다.
        if self.front is None:
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                pred_xyz, _, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                    data=data, top_p=0.98, temperature=0.6, num_traj_samples=n_samples,
                    max_generation_length=max_generation_length, return_extra=True)
            # cot 는 [샘플셋][샘플][문장] 으로 겹쳐 나오고 **중간 칸이 비어 있을 수 있다** —
            # 첫 칸만 따라 내려가면 빈 문자열이 된다. 앱 화면은 문자열 한 줄을 그린다.
            texts = _texts(extra.get("cot"))
            reasoning = texts[0] if texts else ""
        else:
            from alpamayo1_5.mlx_bridge import sample_trajectories_with_front

            td = dict(data["tokenized_data"])
            ids = td.pop("input_ids")
            ids = self.model.fuse_traj_tokens(
                ids, {"ego_history_xyz": data["ego_history_xyz"],
                      "ego_history_rot": data["ego_history_rot"]})
            out = self.front.run(
                ids, td["pixel_values"], td["image_grid_thw"], num_samples=n_samples,
                max_new_tokens=max_generation_length, temperature=0.6, top_p=0.98,
                traj_token_start_idx=self.model.config.traj_token_start_idx,
                traj_vocab_size=self.model.config.traj_vocab_size,
                eos_token_id=self.eos_id, pad_token_id=self.model.tokenizer.pad_token_id,
                device=self.device, seed=seed)
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                pred_xyz, _ = sample_trajectories_with_front(
                    self.model, data, out, num_traj_samples=n_samples,
                    eos_token_id=self.eos_id, prefix_mask=td.get("attention_mask"))
            # EOS(<|traj_future_start|>) **다음 한 토큰까지** 돌려야 KV 가 차므로 꼬리가 하나 남는다.
            # 화면에 나가는 문장이라 그 자리에서 자른다 (안 자르면 "…in our lane necess" 처럼 붙는다).
            gen = out.sequences[0, ids.shape[1]:].tolist()
            if self.eos_id in gen:
                gen = gen[: gen.index(self.eos_id)]
            reasoning = self.model.tokenizer.decode(gen, skip_special_tokens=True).strip()

        traj = pred_xyz.float().cpu().numpy()[0, 0][:, :APP_POINTS, :]     # [샘플, 50, 3]
        return {
            "trajectories": np.round(traj, 3).tolist(), "reasoning": reasoning,
            "nav": int(nav), "speed": round(float(speed), 2),
            "hist_src": "racebox" if history is not None else "straight",
            "real_views": used, "engine": "alpamayo-1.5",
            "distance": round(float(np.linalg.norm(traj[0, -1, :2])), 1),
            "spread": round(float(np.linalg.norm(traj[:, -1, :2] - traj[0, -1, :2], axis=1).max()), 1),
            "latency": round(time.perf_counter() - t0, 2),
        }


def serve(port: int, model_id: str, device: str, vlm_config: str | None, mlx_vlm: str | None = None):
    ref: dict = {"status": "loading", "planner": None}
    jobs: "queue.Queue" = queue.Queue()      # HTTP 스레드 → 메인 스레드로 일감을 넘기는 통로

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):        # 접속 로그는 끈다 — 2초마다 부른다
            pass

        def _json(self, code: int, body: dict):
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if refuse_foreign(self):
                return
            if self.path.startswith("/health"):
                return self._json(200, {"status": ref["status"], "engine": "alpamayo-1.5"})
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            if refuse_foreign(self):
                return
            if not self.path.startswith("/plan"):
                return self._json(404, {"error": "not found"})
            if ref["status"] != "ready":
                return self._json(503, {"error": "model not ready: " + ref["status"]})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except Exception as exc:  # noqa: BLE001
                return self._json(200, {"error": f"{type(exc).__name__}: {exc}"})
            # **모델은 이 스레드에서 돌리지 않는다.** 메인 스레드에 일감만 넘기고 기다린다 —
            # 아래 '왜' 를 볼 것. 여기서 돌리면 MLX 를 쓴 요청 스레드가 끝나며 프로세스가 죽는다.
            box: dict = {}
            done = threading.Event()
            jobs.put((body, box, done))
            if not done.wait(timeout=300):
                return self._json(200, {"error": "timeout: 300s"})
            return self._json(200, box.get("out") or {"error": "no result"})

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[alpamayo] listening on {port}", flush=True)

    # 모델 적재와 추론을 **메인 스레드 하나에서만** 한다.
    # 왜: MLX 를 쓴 스레드가 끝나면 thread-local CompilerCache 소멸자에서 SIGSEGV 가 난다
    # (크래시 스택: _pthread_exit → ThreadLocalVariables::finalizeList → CompilerCache::~CompilerCache).
    # ThreadingHTTPServer 는 요청마다 스레드를 만들어 버리므로 거기서 돌리면 한 번 만에 죽는다.
    # torch 만 쓸 때는 안 죽었다 — MLX front 를 붙이면서 드러난 함정이다.
    try:
        ref["planner"] = AlpamayoPlanner(model_id, device, vlm_config, mlx_vlm)
        ref["status"] = "ready"
        print("[alpamayo] ready", flush=True)
    except Exception as exc:  # noqa: BLE001
        ref["status"] = f"error: {type(exc).__name__}: {exc}"
        print(f"[alpamayo] {ref['status']}", flush=True)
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
    global MLX_CACHE_GB
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--model", default="nvidia/Alpamayo-1.5-10B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--vlm-config", default=None,
                    help="gated 인 nvidia/Cosmos-Reason2-8B 대신 쓸 설정 출처 (예: Qwen/Qwen3-VL-8B-Instruct)")
    ap.add_argument("--mlx-cache-gb", type=int, default=MLX_CACHE_GB,
                    help="MLX 버퍼 캐시 한도(GB). 0 = 한도 없음(MLX 기본 — 혼자 50GB 넘게 붙든다)")
    ap.add_argument("--mlx-vlm", default=None,
                    help="VLM 만 MLX 판으로 갈아 끼운다(다리). 예: ~/Projects/alpamayo-mac/a15-mlx-4bit/vlm. "
                         "torch 가 VLM 을 안 올려 24GB → 약 11GB, 공식 클립 표본6 에서 13.5초 → 4.0초")
    a = ap.parse_args()
    MLX_CACHE_GB = a.mlx_cache_gb
    serve(a.port, a.model, a.device, a.vlm_config, a.mlx_vlm)


if __name__ == "__main__":
    main()
