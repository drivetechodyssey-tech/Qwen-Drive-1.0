"""DTO Driver BEV 작업자 — 전방 카메라 프레임 한 장으로 3D 검출·점유·지도를 만들어 탑뷰(BEV) PNG 로 돌려준다.

`.venv`(PyTorch MPS + qwen_drive) 에서 돈다. 앱(.venv-mlx)은 HTTP 로 프레임을 보낸다.

    .venv/bin/python dto-driver/bev_worker.py --port 8791

    POST /infer?thr=0.25&view=bev&occ=1
      본문 JSON {"cams": [{"view": "front|left|right", "jpg": JPEG b64, "fov": 65, "height": 1.5,
                          "forward": 1.7, "pitch": 0, "yaw": 0}, …]}  — 전방이 첫 번째.
      pitch = 카메라 기울기(도, + 가 아래). 대시보드 거치 폰은 몇 도 기울어 있어 안 주면 상자가 뜨거나 파묻힌다.
      yaw = 차 기준 좌우 회전(도, + 가 왼쪽). 좌전·우전 카메라를 얼마나 틀어 달았는지 — 데모 기준 ±55°.
      **카메라를 여러 대 주면 탑뷰가 그만큼 넓게 채워진다**(인식 헤드는 원래 6~8대를 받는다).
      → {"png_b64": 탑뷰, "map_png_b64": 지도 분할, "cam_jpg_b64": 상자를 얹은 카메라 프레임,
         "occ_png_b64": 3D 점유 복셀 그림(view=occ 일 때만), "has_occ": 점유를 계산했나,
         "boxes": N, "objects": {...}, "occ_cells": 복셀 수|null, "latency": s, "frame_size": [w, h]}
      view = 화면이 보고 있는 그림(bev|occ|map|cam). occ=0 이거나 view 가 map/cam 이면 점유 가지(3D U-Net)를 건너뛴다 — 빠른 경로.
    POST /plan   (본문: JSON {"views": {"front": [JPEG b64 4장, 오래된 것부터 0.5초 간격], "left": [...]|null, "right": [...]|null},
                              "speed": m/s, "nav": 0직진|1좌|2우, "samples": 6, "reasoning": true,
                              선택: "history": [16×[x,y,yaw]], "history_velocity": [16×[vx,vy]],
                                    "history_acceleration": [16×[ax,ay]], "ego_acceleration": [ax,ay]
                              — 앱이 RaceBox 로 잰 지난 1.5초 자차 이력. 없으면 등속 직진으로 채운다})
      → {"trajectories": [[x, y, heading] × 50] × samples,  # 10 Hz 로 5초, 자차 좌표계
         "reasoning": 판단 한 문장(영어), "distance": 5초 이동 m, "spread": 후보 끝점 퍼짐 m, "latency": s}
      계획은 다음 /infer 의 탑뷰 그림에 겹쳐 그려진다. 흐리기 기준은 `지금`이 아니라 그 그림이 찍힌
      시각(/infer 본문의 frame_t)이다 — 파이프라인이 느리면 그림도 그만큼 옛것이라, 벽시계로 재면
      같은 시각의 계획을 낡았다고 지운다.
    POST /overlay  (본문: /plan 응답의 {"trajectories": …, "nav": …})
      **다른 프로세스가 그린 궤적**을 받아 같은 자리에 겹친다. Alpamayo 를 플래너로 고르면 궤적은
      alpamayo_worker(다른 포트)에서 나오는데 그리는 코드는 여기뿐이라, 앱이 이 길로 넘겨 준다.
    GET  /health → {"status": "ready"}

경로 계획은 카메라 3방향을 요구하는데 여기 있는 건 한 대라 좌·우전 뷰에 같은 전방 화면을 넣는다 —
직진은 견디고 회전은 5초 끝점이 6 m 까지 벌어진다(데모 4장면 실측, README 표). 앱이 그 경고를 화면에 띄운다.

카메라 한 대뿐이라 전방 부채꼴(화각 안)만 채워진다. 렌즈·설치 위치는 nuScenes 전방 카메라 구조를 빌려
화각·높이·전방 거리만 인자로 받는다 — 근사값이라 거리 축척이 다소 틀릴 수 있다.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")   # 자식 프로세스라 창을 못 띄운다 — 화면 없이 PNG 로만 그린다 (visualize 를 들여오기 전에 정해야 한다)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# MLX 버퍼 캐시 한도(GB). --mlx-cache-gb 로 바꾼다. 0 이면 한도 없음(= MLX 기본, 53GB 까지 붙든다).
CACHE_LIMIT_GB = 4


class MlxRunner:
    """MLX 일은 죽지 않는 스레드 하나에서만 한다.

    ThreadingHTTPServer 는 요청마다 스레드를 만들고 버리는데, MLX 를 쓴 스레드가 끝나면 프로세스가 세그폴트로 죽는다
    (exit 139, 로그 없음). 모델 로드부터 추론까지 전부 이 스레드에 맡기고, 부른 쪽은 결과를 기다린다.
    """

    def __init__(self):
        import queue
        self._q: "queue.Queue" = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="mlx").start()

    def _loop(self):
        while True:
            fn, args, done, box = self._q.get()
            try:
                box["result"] = fn(*args)
            except BaseException as exc:  # noqa: BLE001
                box["error"] = exc
            done.set()

    def call(self, fn, *args):
        done, box = threading.Event(), {}
        self._q.put((fn, args, done, box))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["result"]

# nuScenes 전방 카메라의 자세 (data/demo 의 calib.npz 에서 가져오되, 없으면 아래 반올림값)
_R_FRONT = np.array([[1.0, -0.009, -0.011], [0.011, 0.054, 0.998], [-0.009, -0.998, 0.054]])
_LIDAR2EGO = np.array([[-0.001, 0.999, 0.046, 0.986], [-1.0, 0.0, -0.003, 0.0], [-0.003, -0.046, 0.999, 1.84], [0, 0, 0, 1.0]])
_demo_calib = ROOT / "data/demo/perception/90162f90eceb4ada9e595bc1adb71b5f/calib.npz"
if _demo_calib.exists():
    _c = np.load(_demo_calib)
    _R_FRONT, _LIDAR2EGO = _c["sensor2lidar_rotation"][0], _c["lidar2ego"]


def _rot_x(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_z(deg: float) -> np.ndarray:
    """라이다(차) 수직축 회전 — 카메라를 좌우로 튼다. + 가 왼쪽."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# 뷰 → (모델이 읽는 태그, 카메라 이름). 좌전·우전은 데모(nuplan)에서 정면 기준 ±55° 돌아가 있다.
VIEW_TAG = {"front": "<FRONT VIEW>", "left": "<FRONT LEFT VIEW>", "right": "<FRONT RIGHT VIEW>"}
VIEW_CAM = {"front": "CAM_FRONT", "left": "CAM_FRONT_LEFT", "right": "CAM_FRONT_RIGHT"}
DEFAULT_YAW = {"front": 0.0, "left": 55.0, "right": -55.0}      # + 가 왼쪽 (라이다 z 축 오른손 회전)


class LiveFrame:
    """PerceptionFrame 과 같은 얼굴을 한, 카메라 한 대 이상짜리 프레임.

    ``cams`` 는 [{"view": front|left|right, "pil":, "fov":, "height":, "forward":, "pitch":, "yaw":}] 이고
    전방이 먼저 와야 한다. 카메라마다 K(화각)·R(방향)·t(위치)를 따로 쌓는다 — 인식 헤드는 원래
    6~8대를 받도록 만들어져 있어서, 여러 대를 주면 그만큼 탑뷰가 넓게 채워진다.
    """

    dataset_type = "nuscenes"
    token = "live"

    def __init__(self, cams: list[dict]):
        from qwen_drive_perception import geometry

        self.cams = cams
        self.cam_order = [VIEW_CAM[c["view"]] for c in cams]
        self.content = []
        for c in cams:
            self.content += [{"text": VIEW_TAG[c["view"]]}, {"image": VIEW_CAM[c["view"]]}]
        self.content.append({"text": "Analyze the scene."})
        self.images, self.K, self.R, self.t = {}, [], [], []
        for c in cams:
            pil = c["pil"].convert("RGB")
            self.images[VIEW_CAM[c["view"]]] = pil
            w, h = pil.size
            fx = (w / 2) / np.tan(np.radians(c["fov"]) / 2)
            self.K.append(np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]]))   # 폰·웹캠은 주점이 화면 중앙
            # 자세: 전방 카메라 자세에 기울기(카메라 자기 축)와 yaw(차 기준 좌우 회전)를 더한다.
            # pitch 는 + 가 아래를 향함, yaw 는 + 가 왼쪽. 오른쪽 곱은 카메라 축, 왼쪽 곱은 차 축 기준이다.
            self.R.append(_rot_z(c.get("yaw", DEFAULT_YAW[c["view"]])) @ _R_FRONT @ _rot_x(-c.get("pitch", 0.0)))
            # 위치: 자차 원점에서 앞으로 forward m, 높이 height m (라이다 기준으로 환산).
            # 좌우 카메라도 데모에서는 거의 같은 자리(y 차이 0.17 m)라 옆으로 벌리지 않는다.
            self.t.append(np.array([-0.005, c["forward"] - _LIDAR2EGO[0, 3], c["height"] - _LIDAR2EGO[2, 3]]))
        # 카메라 뷰(상자 투영)는 전방 기준으로 그린다 — 그 한 대의 K·R·t 를 따로 들고 있는다
        self.pil = cams[0]["pil"].convert("RGB")
        self.K0, self.R0, self.t0 = self.K[0], self.R[0], self.t[0]
        self.lidar2ego = _LIDAR2EGO
        self._geometry = geometry

    def image(self, cam: str) -> Image.Image:
        return self.images[cam]

    def img_metas(self, image_size=(896, 512), image_grid=(32, 56)) -> dict:
        target_w, target_h = image_size
        lidar2img = np.stack([
            self._geometry.apply_image_scale(
                self._geometry.build_lidar2img(K, R, t), target_w / self.images[cam].size[0],
                target_h / self.images[cam].size[1])
            for K, R, t, cam in zip(self.K, self.R, self.t, self.cam_order)
        ])
        n = len(self.cam_order)
        return {
            "sample_token": self.token, "dataset_type": self.dataset_type, "cam_order": self.cam_order,
            "lidar2img": lidar2img.astype(np.float32),
            "lidar2ego": np.repeat(self.lidar2ego[None], n, axis=0).astype(np.float32),
            "img_shape": [(target_h, target_w)] * n, "box_coord_system": "ego",
        }


class Worker:
    def __init__(self, model_dir: Path, device: str, backend: str = "mlx", heads_dtype: str = "bfloat16",
                 vlm: str = "mlx-bf16", vlm16: str | None = None, vlm8: str | None = None, vlm4: str | None = None):
        """``backend``: 인식 헤드를 ``mlx``(기본, 3D 합성곱이 torch MPS 의 1/3 시간) 또는 ``torch`` 로.
        ``vlm``: VLM(탭·추론 문장·플래너 캐시)을 ``mlx-bf16``(기본)·``mlx-8bit``·``torch`` 중 무엇으로. mlx 면 torch VLM 은 안 올리고
        플래너도 MLX 판을 쓴다. ``vlm16``/``vlm8`` 은 mlx-vlm 폴더(기본: 앱과 같은 Qwen-Drive-1.0-4B-VLM-mlx-bf16 / 8bit 변환본).
        ``heads_dtype``: MLX 헤드의 정밀도. float32 는 MLX_METAL_GPU_ARCH=apple9 를 같이 줘야 진짜 fp32 다(M5 기본 경로는 bf16 정밀도)."""
        import torch
        from transformers import AutoTokenizer

        from qwen_drive import QwenDriveConfig, QwenDriveProcessor
        from qwen_drive_perception import QwenDrivePerception, configuration_perception as C, geometry
        from qwen_drive_perception.dataset import PerceptionProcessor

        self.torch, self.C, self.geometry, self.device = torch, C, geometry, device
        self.backend, self.vlm_backend = backend, vlm
        self.last_plan = None          # 마지막 경로 계획 — 탑뷰에 겹쳐 그린다
        self.lock = threading.Lock()
        planner_dir = model_dir / "planner-rl"
        self.has_planner = planner_dir.is_dir()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.processor = PerceptionProcessor(tokenizer)
        self.plan_cfg = QwenDriveConfig.from_pretrained(str(model_dir))
        self.plan_processor = QwenDriveProcessor(tokenizer, self.plan_cfg)
        self.planner = None
        self.model = None
        self.transformer = None
        if vlm == "torch":
            from qwen_drive import QwenDriveForPlanning
            # 플래너(1.04B, 2.1GB)는 같은 VLM 위에 얹히는 머리다 — 폴더가 있으면 들고 있다가 /plan 에서 쓴다.
            holder = QwenDriveForPlanning.from_pretrained(
                str(model_dir), planner=str(planner_dir) if self.has_planner else None,
                dtype=torch.bfloat16, attn_implementation="sdpa")
            torch_vlm = holder.vlm
            if self.has_planner:
                holder.planning_expert.to(device)
                self.planner = holder
            else:
                del holder.planning_expert
            self.model = QwenDrivePerception.from_pretrained(str(model_dir / "perception"), dtype=torch.bfloat16).eval()
            if backend == "torch":
                self.model.to(device)
            # backend mlx 면 torch 헤드는 안 쓴다(CPU 에 그대로 둔다) — VLM 탭(taps)만 빌린다
            self.model.attach(torch_vlm.to(device), self.processor)
            self.transformer = self.model.bev_modeling.head.transformer   # skip_occ 플래그를 여기 꽂는다
            # 카메라 한 대는 복셀 볼륨의 전방 부채꼴만 채운다 — 3D 합성곱을 그 둘레에만 돌린다(결과는 전체 계산과 같다, view_transform 참고)
            self.model.bev_modeling.view_trans.crop_frustum = True
        elif backend != "mlx":
            raise ValueError("--vlm mlx-* 는 --backend mlx 와 함께 써야 한다")
        default = {"mlx-bf16": str(ROOT / "Qwen-Drive-1.0-4B-VLM-mlx-bf16"),
                   "mlx-8bit": str(HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-8bit"),
                   "mlx-4bit": str(HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-4bit")}
        given = {"mlx-bf16": vlm16, "mlx-8bit": vlm8, "mlx-4bit": vlm4}
        self.vlm_paths = {k: (given[k] or default[k]) for k in default}      # 화면의 16/8/4비트 스위치가 고를 폴더
        self.vlm_variant = vlm
        if backend == "mlx":
            self.mlx = MlxRunner()
            vlm_path = self.vlm_paths[vlm] if vlm != "torch" else None
            (self.mlx_model, self.mlx_dtype, self.mlx_vlm, self.mlx_planner) = self.mlx.call(
                self._load_mlx, model_dir, heads_dtype, vlm_path, planner_dir if self.has_planner else None)

    def vlm_variants(self) -> dict:
        return {k: Path(v).exists() for k, v in self.vlm_paths.items()}

    def set_vlm(self, variant: str) -> float:
        """MLX VLM 을 다른 정밀도로 갈아 끼운다(1~2초). 플래너·헤드는 그대로. 추론·계획은 lock 으로 기다린다."""
        if self.vlm_backend == "torch":
            raise RuntimeError("작업자가 torch VLM 으로 떠 있다 — 정밀도 전환은 MLX VLM 에서만")
        if variant not in self.vlm_paths:
            raise ValueError(f"모르는 정밀도 {variant}")
        if not Path(self.vlm_paths[variant]).exists():
            raise FileNotFoundError(f"모델 폴더가 없다: {self.vlm_paths[variant]}")
        if variant == self.vlm_variant:
            return 0.0
        with self.lock:
            t0 = time.perf_counter()
            self.mlx_vlm = self.mlx.call(self._reload_vlm, self.vlm_paths[variant])
            self.vlm_variant = variant
            return round(time.perf_counter() - t0, 2)

    def _reload_vlm(self, path: str):
        import mlx.core as mx
        from qwen_drive_mlx import QwenDriveVLM
        self.mlx_vlm = None                    # 옛 가중치를 먼저 놓아야 두 벌이 겹치지 않는다
        mx.clear_cache()
        return QwenDriveVLM(path)

    @staticmethod
    def mem() -> dict:
        """MLX 가 지금 쥐고 있는 GPU 메모리(GB). active = 살아 있는 텐서, cache = 놓았지만 안 돌려준 것."""
        import mlx.core as mx
        g = 1 << 30
        return {"active": round(mx.get_active_memory() / g, 2), "cache": round(mx.get_cache_memory() / g, 2),
                "peak": round(mx.get_peak_memory() / g, 2)}

    @staticmethod
    def _load_mlx(model_dir: Path, heads_dtype: str, vlm_path: str | None, planner_dir: Path | None):
        """MLX 스레드에서 한 번: 인식 헤드(+ VLM, + 플래너)."""
        import mlx.core as mx
        # MLX 는 놓은 버퍼를 OS 에 안 돌려주고 자기 캐시에 쌓아 둔다. 한도를 안 주면 그 한도가 「기계가
        # 권하는 최대 작업집합」(64GB 기계에서 53GB) 이라, 점유 격자 한 번 돌린 뒤 이 프로세스 혼자
        # 53GB 를 쥔 채로 산다. 그러면 같은 기계의 앱(VQA 모델)·다른 모델이 스왑으로 밀려
        # 탑뷰가 0.8초에서 16~32초가 된다 (2026-09-20 실측). 재사용 이득은 몇 GB 면 충분하다.
        if CACHE_LIMIT_GB:
            mx.set_cache_limit(CACHE_LIMIT_GB << 30)
        from qwen_drive_perception_mlx import load_model
        model = load_model(model_dir / "perception", dtype=getattr(mx, heads_dtype))
        model.view_trans.crop_frustum = True
        vlm = planner = None
        if vlm_path is not None:
            from qwen_drive_mlx import QwenDriveVLM, load_planner
            vlm = QwenDriveVLM(vlm_path)
            if planner_dir is not None:
                planner = load_planner(model_dir, planner_dir)
        return model, getattr(mx, heads_dtype), vlm, planner

    def _taps_and_infer_mlx(self, inputs: dict, metas: dict, want_occ: bool) -> dict:
        """MLX 스레드에서: MLX VLM 으로 탭을 뽑고 바로 MLX 헤드로."""
        vit, llm = self.mlx_vlm.perception_taps(inputs["input_ids"], inputs["pixel_values"], inputs["image_grid_thw"], len(metas["cam_order"]))
        return self._infer_mlx(vit, llm, metas, want_occ)

    def _plan_mlx(self, inputs: dict, num_samples: int, reasoning: bool, seed: int) -> tuple[np.ndarray, str]:
        """MLX 스레드에서: 프롬프트 읽기 → (추론 문장) → 장면 캐시 → MLX 플래너. torch ``plan_from_inputs`` 와 같은 절차."""
        import mlx.core as mx
        from qwen_drive.modeling_qwen_drive import _strip_thinking
        from qwen_drive_mlx import denormalize_trajectory, normalize_history
        cfg, pp, vlm, planner = self.plan_cfg, self.plan_processor, self.mlx_vlm, self.mlx_planner
        pre = vlm.prefill(inputs["input_ids"], inputs["pixel_values"], inputs["image_grid_thw"], want_logits=reasoning)
        text, extra = "", 0
        if reasoning:
            terminators = [pp.im_end_id, cfg.vlm_config.text_config.eos_token_id]
            closing = [pp.im_end_id] + pp.newline_ids
            content = vlm.generate_closed_turn(pre, terminators, closing, cfg.max_reasoning_tokens, cfg.min_reasoning_tokens or 0)
            text = _strip_thinking(pp.tokenizer.decode(content, skip_special_tokens=True))
            extra = len(content) + len(closing)
        scene_cache = vlm.scene_cache(pre["cache"])
        anchor = vlm.anchor(pre, extra)
        scale = np.asarray(cfg.trajectory_scale, np.float32)
        n = num_samples
        tile = lambda a: np.repeat(np.asarray(a), n, axis=0)
        rng = [np.random.RandomState(seed + k) for k in range(n)]
        noise = cfg.noise_init_std * np.stack([r.randn(cfg.num_future_points, cfg.trajectory_point_dim) for r in rng]).astype(np.float32)
        normalized = planner.sample(
            scene_cache=scene_cache, position_anchor=mx.array(np.repeat(anchor, n, axis=1)),
            history=mx.array(tile(normalize_history(inputs["history"], scale))),
            history_velocity=mx.array(tile(inputs["history_velocity"].astype(np.float32))),
            history_acceleration=mx.array(tile(inputs["history_acceleration"].astype(np.float32))),
            nav_command=mx.array(tile(inputs["nav_command"])), ego_status=mx.array(tile(inputs["ego_status"].astype(np.float32))),
            noise=mx.array(noise), num_steps=cfg.num_inference_steps, min_one_minus_t=cfg.min_one_minus_t)
        return denormalize_trajectory(np.array(normalized), scale), text

    def _infer_mlx(self, vit, llm, metas: dict, want_occ: bool) -> dict:
        """MLX 스레드에서 돈다. torch ``infer`` 와 같은 모양의 결과(boxes·scores·labels·occ·map)를 돌려준다."""
        import mlx.core as mx
        from qwen_drive_perception_mlx import decode_boxes
        model = self.mlx_model
        model.head.transformer.skip_occ = not want_occ
        outs = model(mx.array(vit).astype(self.mlx_dtype), mx.array(llm).astype(self.mlx_dtype), metas)
        cls, box, seg = outs["all_cls_scores"].astype(mx.float32), outs["all_bbox_preds"].astype(mx.float32), outs["seg_preds"]
        occ = mx.argmax(outs["occ_pred"], axis=-1).astype(mx.uint8) if outs["occ_pred"] is not None else None
        seg = mx.argmax(seg, axis=-1).astype(mx.uint8)
        mx.eval(cls, box, seg, *( [occ] if occ is not None else [] ))
        head = model.head
        lidar2ego = np.asarray(metas["lidar2ego"], np.float32)
        det = decode_boxes(np.array(cls), np.array(box), head.pc_range, head.post_center_range,
                           (lidar2ego[0] if lidar2ego.ndim == 3 else lidar2ego) if metas.get("box_coord_system") == "ego" else None)
        return {"boxes": det["boxes"], "scores": det["scores"], "labels": det["labels"],
                "occ": np.array(occ)[0] if occ is not None else None, "map": np.array(seg)[0]}

    def infer(self, cams: list[dict], thr: float, view: str = "bev", occ: bool = True,
              frame_t: float | None = None) -> dict:
        """``cams`` 는 LiveFrame 이 받는 그대로 — 전방이 첫 번째. 여러 대면 탑뷰가 그만큼 넓게 채워진다."""
        t0 = time.perf_counter()
        frame = LiveFrame(cams)
        fov, forward = cams[0]["fov"], cams[0]["forward"]       # 화각선·거리 눈금은 전방 기준으로 그린다
        want_occ = occ and view in ("bev", "occ")          # 탑뷰의 점유층·3D 점유에만 점유가 필요하다
        with self.lock, self.torch.no_grad():
            if self.vlm_backend != "torch":
                inputs, metas = self.processor(frame, device="cpu")
                result = self.mlx.call(self._taps_and_infer_mlx, {k: v.numpy() for k, v in inputs.items()}, metas, want_occ)
            else:
                self.transformer.skip_occ = not want_occ
                inputs, metas = self.processor(frame, device=self.device)
                if self.backend == "mlx":
                    vit, llm = self.model.taps(inputs, metas)
                    result = self.mlx.call(self._infer_mlx, vit.float().cpu().numpy(), llm.float().cpu().numpy(), metas, want_occ)
                else:
                    result = self.model.infer(inputs, metas)
        keep = result["scores"] > thr
        boxes_lidar = result["boxes"][keep]                # 카메라 투영은 라이다 좌표 그대로
        boxes = boxes_lidar
        if len(boxes):
            boxes = self.geometry.lidar_to_ego_boxes(self.torch.as_tensor(boxes), self.torch.as_tensor(frame.lidar2ego)).numpy()
        labels = result["labels"][keep]
        occ_grid = result["occ"]                           # 건너뛰었으면 None
        png = render_bev(self.C, self.geometry, occ_grid, result["map"], boxes, labels, fov, forward,
                         plan=self.last_plan, frame_t=frame_t)
        map_png = render_map(self.C, result["map"], fov, forward)
        cam_jpg = render_cam(self.C, self.geometry, frame, boxes_lidar, labels,
                             plan=self.last_plan, frame_t=frame_t)
        names = self.C.DET_CLASS_NAMES
        objects: dict[str, int] = {}
        for lab in labels:
            objects[names[int(lab)]] = objects.get(names[int(lab)], 0) + 1
        out = {
            "png_b64": base64.b64encode(png).decode(), "map_png_b64": base64.b64encode(map_png).decode(),
            "cam_jpg_b64": base64.b64encode(cam_jpg).decode(), "has_occ": occ_grid is not None,
            "boxes": int(keep.sum()), "objects": objects, "frame_size": list(frame.pil.size),
            "cams": [c["view"] for c in cams],
            "occ_cells": int((occ_grid != self.C.OCC_EMPTY_LABEL).sum()) if occ_grid is not None else None,
        }
        if occ_grid is not None and view == "occ":          # 3D 복셀 그림은 보고 있을 때만 (0.2~0.45초)
            out["occ_png_b64"] = base64.b64encode(render_occ3d(occ_grid, fov, forward)).decode()
        out["latency"] = round(time.perf_counter() - t0, 2)
        return out


    def plan(self, views: dict, speed: float, nav: int, num_samples: int = 6, reasoning: bool = True,
             seed: int = 0, history=None, history_velocity=None, history_acceleration=None,
             ego_acceleration=None) -> dict:
        """전방·좌전·우전 프레임 4장씩(오래된 것부터, 0.5초 간격)으로 5초 앞 궤적을 그린다.

        ``views`` 는 {"front": [4장], "left": [4장]|None, "right": [4장]|None}.
        **없는 방향은 전방 프레임으로 채운다** — 그 방향 시야가 없다는 뜻이고, 대가는 실측돼 있다
        (데모 4장면, 같은 시드, 5초 ADE):

            좌전·우전 둘 다 없음: 직진 0.36→0.74 · 좌회전 0.24→2.24 · 우회전 0.59→2.87 m
            가는 쪽만 있음:       좌회전 0.38(좌전) · 우회전 0.57(우전) — 3대(0.24·0.59)에 거의 붙는다
            반대쪽만 있음:        좌회전 1.34(우전) · 우회전 2.78(좌전) — 거의 회복이 없다

        회전에서도 판단 문장은 그럴듯하게 나온다(없는 상황을 설명한다) — 글만 보면 속는다.
        자차 히스토리는 앱이 ``history``(RaceBox 실측, 현재 자차 좌표계 16점)를 주면 그걸 쓰고,
        없으면 속도 하나로 '등속 직진' 을 가정해 채운다 — 그 경우 실제 조향·가감속은 안 들어간다.
        """
        from qwen_drive import CameraFrame, DrivingScene, InferenceMode
        from qwen_drive.scene import CAMERA_VIEWS

        if not self.has_planner:
            raise RuntimeError("planner-rl 폴더가 없어 경로 계획을 쓸 수 없다")
        t0 = time.perf_counter()
        n = self.plan_cfg.num_history_points                # 16점 · 10 Hz = 1.5초
        v = max(0.0, float(speed))
        hist_src = "straight"
        if history is not None and np.shape(history) == (n, 3):
            # 앱이 RaceBox 로 잰 진짜 이력 (현재 자차 좌표계, 오래된 것부터, 마지막 (0,0,0)). 속도·가속도는 차체 기준.
            hist = np.asarray(history, np.float32)
            hist[-1] = 0.0
            vel = (np.asarray(history_velocity, np.float32) if np.shape(history_velocity) == (n, 2)
                   else np.tile(np.array([[v, 0.0]], np.float32), (n, 1)))
            acc = (np.asarray(history_acceleration, np.float32) if np.shape(history_acceleration) == (n, 2)
                   else np.zeros((n, 2), np.float32))
            v = max(0.0, float(vel[-1, 0]))
            hist_src = "racebox"
        else:
            hist = np.array([[-(n - 1 - i) * 0.1 * v, 0.0, 0.0] for i in range(n)], np.float32)
            vel = np.tile(np.array([[v, 0.0]], np.float32), (n, 1))
            acc = np.zeros((n, 2), np.float32)
        ego_acc = [float(a) for a in ego_acceleration] if hist_src == "racebox" and np.shape(ego_acceleration) == (2,) else [0.0, 0.0]
        # driving_command 는 nav_command 와 순서가 다르다 — 데모 파일에서 확인한 [좌, 직진, 우, -]
        cmd = {0: [0, 1, 0, 0], 1: [1, 0, 0, 0], 2: [0, 0, 1, 0]}[int(nav)]
        front = views.get("front") or []
        if not front:
            raise ValueError("전방 프레임이 없다")
        # 과거 프레임은 작게, 현재 프레임만 크게 — 학습 때의 프레임 예산(320p 셋 + 720p 하나)을 16:9 로 옮긴 것
        sizes = [(384, 216)] * (len(front) - 1) + [(720, 404)]

        def shots(frames):
            return [CameraFrame(image=f.convert("RGB"), target_size=sz) for f, sz in zip(frames, sizes)]

        real = {"front": True}
        scene_views = {}
        for key, tag in (("front", CAMERA_VIEWS[0]), ("left", CAMERA_VIEWS[1]), ("right", CAMERA_VIEWS[2])):
            frames = views.get(key)
            if key != "front":
                real[key] = bool(frames) and len(frames) == len(front)
                if not real[key]:
                    frames = front          # 그 방향 카메라가 없다 — 전방 화면을 넣는다(대가는 위 docstring)
            scene_views[tag] = shots(frames)
        scene = DrivingScene(
            views=scene_views,
            history=hist, history_velocity=vel, history_acceleration=acc,
            ego_velocity=[v, 0.0], ego_acceleration=ego_acc, driving_command=cmd, nav_command=int(nav))
        with self.lock, self.torch.no_grad():
            if self.vlm_backend != "torch":
                inputs = self.plan_processor(scene, with_reasoning=reasoning, device="cpu")
                traj, reasoning_text = self.mlx.call(self._plan_mlx, {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in inputs.items()},
                                                     num_samples, reasoning, seed)
            else:
                out = self.planner.generate_trajectory(
                    scene,
                    mode=InferenceMode.REASONING_PLANNING if reasoning else InferenceMode.DIRECT_PLANNING,
                    num_samples=num_samples, seed=seed)
                traj, reasoning_text = out.trajectories, out.reasoning or ""
        traj = np.asarray(traj, np.float32)                  # [샘플, 50, 3] — 10 Hz 로 5초
        self.last_plan = {"traj": traj, "nav": int(nav), "t": time.time()}
        return {
            "trajectories": traj.round(3).tolist(), "reasoning": reasoning_text,
            "nav": int(nav), "speed": round(v, 2), "hist_src": hist_src,
            "real_views": [k for k, v in real.items() if v],
            "distance": round(float(np.linalg.norm(traj[0, -1, :2])), 1),
            "spread": round(float(np.linalg.norm(traj[:, -1, :2] - traj[0, -1, :2], axis=1).max()), 1),
            "latency": round(time.perf_counter() - t0, 2),
        }

# ----------------------------------------------------------------------------- 탑뷰 그리기
PX_PER_M = 16
X_RANGE = (-10.0, 50.0)     # 앞(+x) 위쪽으로 50 m, 뒤로 10 m
Y_RANGE = (-20.0, 20.0)     # 왼쪽(+y) 이 화면 왼쪽
W_PX, H_PX = int((Y_RANGE[1] - Y_RANGE[0]) * PX_PER_M), int((X_RANGE[1] - X_RANGE[0]) * PX_PER_M)


# 이보다 오래된 계획은 아예 안 그린다. **일부러 크게 잡았다** — 떠난 엔진의 선을 지우는 건
# 시간이 아니라 앱이 보내는 /overlay 지우기(엔진 교체·계획 끄기)가 한다. 나이로 자르면 추측이 된다:
# 알파마요 + 인식 + 답변 루프가 한 GPU 를 나눠 쓰면 탑뷰가 40초에 한 장인데(9/19 실측 38.8초),
# 그때 12초로 잘랐더니 그릴 때마다 이미 만료라 궤적이 영영 안 나왔다. 게다가 그 그림 자체가
# 38초 전 프레임이라, 같은 나이의 계획을 얹는 건 앞뒤가 맞는 쪽이다.
PLAN_MAX_AGE_S = 120.0


def _to_px(x, y):
    """자차 좌표(x 앞, y 왼쪽, m) → 화면 픽셀(가로, 세로)."""
    return (Y_RANGE[1] - y) * PX_PER_M, (X_RANGE[1] - x) * PX_PER_M


def _plan_fade(plan: dict | None, ref_t: float | None = None) -> float:
    """계획이 **그리고 있는 프레임보다 얼마나 낡았나** → 진하기(0 이면 그리지 말 것).

    기준은 `지금`이 아니라 `ref_t`(그 그림이 찍힌 시각)다. 벽시계로 재면 파이프라인이 느릴 때
    맞는 것을 지운다: 알파마요가 올라오면 탑뷰 한 장이 40초 걸리는데(9/19 실측 5.8 → 40초),
    그때 마지막 계획은 늘 「한 사이클 전」이라 6초짜리 곡선은 언제나 바닥이었다. 그런데 그 그림도
    40초 전 프레임이다 — 같은 시각의 계획을 낡았다고 흐리게 그리고 있던 셈이다.
    계획이 프레임보다 새것이면 나이는 0 으로 본다(계획은 늘 탑뷰보다 늦게 도착한다).
    탑뷰와 카메라가 같은 규칙을 써야 해서 함수로 뺐다 — 전에는 같은 식이 두 군데 복사돼 있었다.

    떠난 엔진의 선이 남는 문제는 **앱이 /overlay 로 지워서** 푼다(엔진을 바꾸거나 계획을 끌 때).
    예전에는 그 길이 없어서, 플래너를 Alpamayo 로 바꿔도 여기 남은 Qwen 의 마지막 선이 그 자리에
    계속 있었다 — 화면만 보면 새 엔진이 그린 줄 알았다
    (2026-09-19 실측: 알파마요 44.2 m 인데 화면 선은 56.8 m 짜리 옛것).
    """
    if plan is None:
        return 0.0
    age = max(0.0, (time.time() if ref_t is None else ref_t) - plan["t"])
    if age >= PLAN_MAX_AGE_S:
        return 0.0
    return 1.0 if age < 3 else max(0.25, 1.0 - (age - 3) / 6)


def render_bev(C, geometry, occ, map_raster, boxes, labels, fov: float, forward: float,
               plan: dict | None = None, frame_t: float | None = None) -> bytes:
    canvas = np.full((H_PX, W_PX, 3), (16, 18, 22), np.uint8)

    def paint(xs, ys, colors, size_m):
        px, py = _to_px(xs, ys)
        half = max(1, int(np.ceil(size_m * PX_PER_M / 2)))   # 셀 사이 틈이 안 생기게 올림
        for cx, cy, col in zip(px.astype(int), py.astype(int), colors):
            x0, y0 = max(cx - half, 0), max(cy - half, 0)
            x1, y1 = min(cx + half, W_PX), min(cy + half, H_PX)
            if x1 > x0 and y1 > y0:
                canvas[y0:y1, x0:x1] = col

    # 1) 지도 래스터 (200 y-셀 × 400 x-셀, 0.15 m): 주행가능면·차선·도로 가장자리·횡단보도·보도
    my, mx = np.nonzero(map_raster > 0)
    if len(mx):
        xs = C.MAP_XBOUND[0] + (mx + 0.5) * C.MAP_XBOUND[2]
        ys = C.MAP_YBOUND[0] + (my + 0.5) * C.MAP_YBOUND[2]
        cols = np.array(C.MAP_PALETTE, np.uint8)[map_raster[my, mx]]
        # 지도는 어둡게 깔아 점유·상자가 위에 보이게
        paint(xs, ys, (cols * 0.55).astype(np.uint8), C.MAP_XBOUND[2] * 1.4)
    # 2) 점유 격자 (200×200×16): 셀마다 물체 > 주행가능 > 배경 순으로 대표 클래스.
    #    범위는 nuScenes 규격 ±40 m·0.4 m 복셀 (LiveFrame.dataset_type 이 nuscenes 라 perception_transformer 가 이 범위를 쓴다).
    #    검출 범위(±51.2 m) 로 나누면 점유층만 28% 크게 그려져 상자·지도와 어긋난다.
    nonempty = occ != C.OCC_EMPTY_LABEL if occ is not None else np.zeros((0, 0, 0), bool)   # 점유를 건너뛴 프레임은 층을 비운다
    top = np.where(nonempty, occ, 99).min(axis=2) if occ is not None else np.full((0, 0), 99)   # 값이 작은 클래스(물체 0~6) 우선
    ix, iy = np.nonzero(top < 99)
    if len(ix):
        cell = (C.NUSCENES_OCC_PC_RANGE[3] - C.NUSCENES_OCC_PC_RANGE[0]) / occ.shape[0]
        xs = C.NUSCENES_OCC_PC_RANGE[0] + (ix + 0.5) * cell
        ys = C.NUSCENES_OCC_PC_RANGE[1] + (iy + 0.5) * cell
        cls = top[ix, iy]
        cols = np.array(C.OCC_PALETTE, np.uint8)[cls]
        ground = cls >= C.OCC_ROAD_LABEL
        paint(xs[ground], ys[ground], (cols[ground] * 0.8).astype(np.uint8), cell)
        paint(xs[~ground], ys[~ground], cols[~ground], cell)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img, "RGBA")
    # 3) 거리 고리 (10 m 마다) 와 카메라 화각
    ox, oy = _to_px(0.0, 0.0)
    for r in (10, 20, 30, 40):
        draw.ellipse([ox - r * PX_PER_M, oy - r * PX_PER_M, ox + r * PX_PER_M, oy + r * PX_PER_M], outline=(255, 255, 255, 28))
    cx, cy = _to_px(forward, 0.0)
    half = np.radians(fov) / 2
    for s in (-1, 1):
        ex, ey = _to_px(forward + 60 * np.cos(half), s * 60 * np.sin(half))
        draw.line([(cx, cy), (ex, ey)], fill=(255, 255, 255, 60), width=1)
    # 4) 검출 상자 (바닥면 네 모서리)
    if len(boxes):
        corners = geometry.box_corners(boxes)[:, :4, :2]
        for quad, lab in zip(corners, labels):
            col = tuple(C.DET_BOX_COLORS.get(C.DET_CLASS_NAMES[int(lab)], (255, 140, 0)))
            pts = [tuple(_to_px(x, y)) for x, y in quad]
            draw.polygon(pts, outline=col + (255,), width=2)
            draw.polygon(pts, fill=col + (70,))
    # 5) 경로 계획 (있으면): 후보 궤적을 옅게, 채택된 것을 굵게. 계획은 탑뷰보다 늦게 오므로 나이를 표시한다.
    fade = _plan_fade(plan, frame_t)
    if fade > 0:
        traj = np.asarray(plan["traj"], np.float32)
        for cand in traj[1:]:
            pts = [tuple(_to_px(x, y)) for x, y, _ in cand]
            draw.line(pts, fill=(120, 190, 255, int(70 * fade)), width=2)
        pts = [tuple(_to_px(x, y)) for x, y, _ in traj[0]]
        draw.line(pts, fill=(90, 230, 210, int(235 * fade)), width=4)
        for sec in (1, 3, 5):                                          # 10 Hz 출력이라 1초 = 10점
            i = min(sec * 10 - 1, len(traj[0]) - 1)
            px, py = _to_px(traj[0][i][0], traj[0][i][1])
            r = 5 if sec == 5 else 4
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(255, 255, 255, int(235 * fade)))
            draw.text((px + 8, py - 7), f"{sec}s", fill=(255, 255, 255, int(200 * fade)))
    # 6) 자차
    draw.polygon([_to_px(2.0, 0.0), _to_px(-1.0, 0.9), _to_px(-1.0, -0.9)], fill=(255, 255, 255, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ----------------------------------------------------------------------------- 카메라 프레임에 상자·계획 얹기
NEAR_CLIP_M = 1.5      # 자차 앞 이만큼은 그리지 않는다 — 차체에 가려 정보가 없는 자리다.
                       # 짧게 잡는 이유: 정차·저속에서는 5초 궤적 전체가 몇 m 라, 크게 자르면 선이 통째로 사라진다.


def _project_ground(lidar2img, ego2lidar, xy: np.ndarray):
    """자차 좌표(x 앞, y 왼쪽, 지면 z=0) 점들을 이미지 픽셀로. 카메라 뒤(깊이 ≤ 0)는 무효로 돌려준다.

    ego→lidar 를 먼저 거치는 이유: 탑뷰는 자차 좌표로 그리고(``_to_px``) 카메라 투영 행렬은 라이다 좌표를 받는다.
    같은 이유로 인식 상자도 ``boxes``(자차) / ``boxes_lidar``(라이다) 두 벌을 쓴다 — 궤적은 자차 쪽이다.
    이렇게 두면 지면은 자차 좌표에서 z=0 이라 카메라 높이와 무관하게 늘 맞는다.

    ``project_to_image`` 를 쓰지 않는 이유: 그쪽은 상자용이라 코너 하나라도 뒤에 있으면 상자째 버린다.
    궤적은 앞부분이 늘 카메라 뒤(자차 발밑)라 그 규칙을 쓰면 전부 사라진다 — 점마다 따로 판정한다.
    """
    ego = np.column_stack([xy[:, 0], xy[:, 1], np.zeros(len(xy)), np.ones(len(xy))])
    proj = ego @ np.asarray(ego2lidar, np.float64).T @ np.asarray(lidar2img, np.float64).T
    depth = proj[:, 2]
    ok = depth > 0.1
    uv = np.zeros((len(xy), 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        uv[ok] = proj[ok, :2] / depth[ok, None]
    return np.clip(uv, -1e4, 1e4), ok      # 지평선 근처는 좌표가 발산한다 — PIL 에 넘기기 전에 자른다


def _draw_plan_on_cam(draw, lidar2img, ego2lidar, plan, frame_t: float | None = None):
    """모델이 계획한 5초 경로를 카메라 프레임 지면에 그린다 — 탑뷰에 겹쳐 그리던 그 자료.

    채택 궤적은 자차 폭(1.8 m)만큼 벌린 리본으로 그린다. 선 한 줄로 그리면 먼 쪽이 몇 픽셀로 뭉치는데,
    폭을 주면 원근이 폭으로 드러나 거리감이 생긴다(그리고 차가 지나갈 자리를 그대로 덮는다).
    """
    fade = _plan_fade(plan, frame_t)
    if fade <= 0:
        return
    traj = np.asarray(plan["traj"], np.float64)
    # 1) 후보 궤적 — 모델이 함께 뽑은 나머지 표본. 얼마나 흔들리는지가 보인다.
    for cand in traj[1:]:
        uv, ok = _project_ground(lidar2img, ego2lidar, cand[:, :2])
        ok &= cand[:, 0] >= NEAR_CLIP_M
        for i in range(len(uv) - 1):
            if ok[i] and ok[i + 1]:
                draw.line([tuple(uv[i]), tuple(uv[i + 1])], fill=(120, 190, 255, int(85 * fade)), width=2)
    # 2) 채택 궤적 — 진행 방향의 법선으로 좌우 0.9 m 를 벌린다. heading 열 대신 차분을 쓰는 건
    #    heading 의 기준축 규약에 기대지 않기 위해서다(궤적 자체가 방향을 이미 담고 있다).
    xy = traj[0][:, :2]
    step = np.gradient(xy, axis=0)
    normal = np.stack([-step[:, 1], step[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
    uv_l, ok_l = _project_ground(lidar2img, ego2lidar, xy + normal * 0.9)
    uv_r, ok_r = _project_ground(lidar2img, ego2lidar, xy - normal * 0.9)
    near = xy[:, 0] >= NEAR_CLIP_M          # 보닛·대시보드에 가려 어차피 안 보이는 구간
    ok_l &= near
    ok_r &= near
    n = len(xy)
    for i in range(n - 1):
        if not (ok_l[i] and ok_l[i + 1] and ok_r[i] and ok_r[i + 1]):
            continue
        far = max(0.3, 1.0 - i / n)                              # 멀수록 옅게 — 가까운 1~2초가 눈에 먼저 든다
        draw.polygon([tuple(uv_l[i]), tuple(uv_l[i + 1]), tuple(uv_r[i + 1]), tuple(uv_r[i])],
                     fill=(60, 150, 255, int(85 * fade * far)))
        draw.line([tuple(uv_l[i]), tuple(uv_l[i + 1])], fill=(150, 205, 255, int(185 * fade * far)), width=2)
        draw.line([tuple(uv_r[i]), tuple(uv_r[i + 1])], fill=(150, 205, 255, int(185 * fade * far)), width=2)
    # 3) 초 눈금 — 10 Hz 출력이라 1초 = 10점. 카메라에서는 먼 쪽이 뭉쳐 3초까지만 찍는다.
    uv_c, ok_c = _project_ground(lidar2img, ego2lidar, xy)
    ok_c &= near
    for sec in (1, 2, 3):
        i = min(sec * 10 - 1, n - 1)
        if not ok_c[i]:
            continue
        px, py = uv_c[i]
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255, int(220 * fade)))


def render_cam(C, geometry, frame: "LiveFrame", boxes_lidar, labels, quality: int = 80,
               plan: dict | None = None, frame_t: float | None = None) -> bytes:
    """작업자가 분석한 그 프레임 위에 3D 상자와 계획 궤적을 투영해 그린다(모델 카드의 'Multi-view (pred.)').

    투영 행렬은 원본 해상도로 새로 짠다(모델용 lidar2img 는 896×512 로 접혀 있다). 카메라 자세가 화각·높이 근사값이라
    상자가 차 위에 앉으면 값이 맞고, 떠 있거나 파묻히면 화면의 화각·높이를 돌려 맞출 수 있다 — 보정 도구이기도 하다.
    라이브 영상이 아니라 분석 프레임에 그리는 이유: 인식이 몇 초 늦어 라이브에 얹으면 차가 지나간 자리에 상자가 뜬다.
    """
    img = frame.pil.copy()
    w, h = img.size
    draw = ImageDraw.Draw(img, "RGBA")          # 궤적 리본이 반투명이라 RGBA 합성이 필요하다
    lidar2img = geometry.build_lidar2img(frame.K0, frame.R0, frame.t0)
    if plan is not None:
        _draw_plan_on_cam(draw, lidar2img, np.linalg.inv(np.asarray(frame.lidar2ego, np.float64)), plan, frame_t)
    if len(boxes_lidar):
        uv, valid = geometry.project_to_image(geometry.box_corners(np.asarray(boxes_lidar)), lidar2img, w, h)
        for i in np.where(valid)[0]:
            col = tuple(C.DET_BOX_COLORS.get(C.DET_CLASS_NAMES[int(labels[i])], (255, 140, 0)))
            pts = [tuple(p) for p in uv[i]]
            for k in range(4):                                   # 모서리 0~3 바닥면, 4~7 윗면
                draw.line([pts[k], pts[(k + 1) % 4]], fill=col, width=3)
                draw.line([pts[k + 4], pts[(k + 1) % 4 + 4]], fill=col, width=2)
                draw.line([pts[k], pts[k + 4]], fill=col, width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# ----------------------------------------------------------------------------- 지도 분할 그리기
def render_map(C, map_raster, fov: float, forward: float) -> bytes:
    """모델 카드의 'Map segmentation' 그림 — 지도 래스터(200 y-셀 × 400 x-셀, 0.15 m, 앞뒤 30 m × 좌우 15 m)를 원래 팔레트로.

    visualize._map_rgb 와 같은 회전(앞이 위, 왼쪽이 왼쪽). 다른 점 하나 — 배경(0, '표시 없음')은 흰색 대신 화면 판색으로,
    어두운 화면에서 흰 판이 눈부시고 뜻도 없어서다. 탑뷰와 같은 축척(16 px/m)·자차·화각선·거리 고리를 얹어 눈으로 맞춰 볼 수 있게 한다.
    """
    palette = np.array(C.MAP_PALETTE, np.uint8).copy()
    palette[0] = (16, 18, 22)
    labels = np.clip(np.asarray(map_raster, np.int64), 0, len(palette) - 1)
    rgb = np.ascontiguousarray(palette[labels].transpose(1, 0, 2)[::-1, ::-1])   # (400 x-행, 200 y-열)
    xb, yb = C.MAP_XBOUND, C.MAP_YBOUND
    w, h = int((yb[1] - yb[0]) * PX_PER_M), int((xb[1] - xb[0]) * PX_PER_M)     # 480 × 960
    img = Image.fromarray(rgb).resize((w, h), Image.NEAREST)
    draw = ImageDraw.Draw(img, "RGBA")

    def to_px(x, y):
        return (yb[1] - y) * PX_PER_M, (xb[1] - x) * PX_PER_M

    ox, oy = to_px(0.0, 0.0)
    for r in (10, 20):
        draw.ellipse([ox - r * PX_PER_M, oy - r * PX_PER_M, ox + r * PX_PER_M, oy + r * PX_PER_M], outline=(255, 255, 255, 40))
    cx, cy = to_px(forward, 0.0)
    half = np.radians(fov) / 2
    for s in (-1, 1):
        draw.line([(cx, cy), to_px(forward + 40 * np.cos(half), s * 40 * np.sin(half))], fill=(255, 255, 255, 90), width=1)
    draw.polygon([to_px(2.0, 0.0), to_px(-1.0, 0.9), to_px(-1.0, -0.9)], fill=(255, 255, 255, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ----------------------------------------------------------------------------- 3D 점유(복셀) 그리기
OCC_FIG_PX = (640, 720)          # 탑뷰(640×960)와 나란히 바꿔 보이도록 비슷한 폭
OCC_EGO_IDX = 100                # 자차(x=0, y=0) 의 격자 인덱스 — 범위가 ±40 m 대칭이라 200 칸의 한가운데
_BG = (16 / 255, 18 / 255, 22 / 255)


OCC_CELL = 0.4                   # 복셀 한 변(m) — nuScenes 점유 규격 ±40 m / 200 칸
OCC_Z0 = -1.0                    # z 인덱스 0 의 높이(m) → 지면(0 m)은 인덱스 2.5


def _occ_idx(x_m, y_m, z_m):
    """자차 좌표(m, x 앞·y 왼쪽·z 위) → 점유 격자 인덱스(실수)."""
    return OCC_EGO_IDX + x_m / OCC_CELL, OCC_EGO_IDX + y_m / OCC_CELL, (z_m - OCC_Z0) / OCC_CELL


def _box_faces(x0, x1, y0, y1, z0, z1):
    """직육면체(격자 인덱스) 의 여섯 면 — Poly3DCollection 용. 마지막 면이 앞면(+x)."""
    c = lambda x, y, z: (x, y, z)  # noqa: E731
    return [
        [c(x0, y0, z0), c(x1, y0, z0), c(x1, y1, z0), c(x0, y1, z0)],   # 바닥
        [c(x0, y0, z1), c(x1, y0, z1), c(x1, y1, z1), c(x0, y1, z1)],   # 윗면
        [c(x0, y0, z0), c(x1, y0, z0), c(x1, y0, z1), c(x0, y0, z1)],   # 오른쪽(-y)
        [c(x0, y1, z0), c(x1, y1, z0), c(x1, y1, z1), c(x0, y1, z1)],   # 왼쪽(+y)
        [c(x0, y0, z0), c(x0, y1, z0), c(x0, y1, z1), c(x0, y0, z1)],   # 뒷면(-x)
        [c(x1, y0, z0), c(x1, y1, z0), c(x1, y1, z1), c(x1, y0, z1)],   # 앞면(+x)
    ]


def _draw_ego_car(ax):
    """가상의 내 차 — 실제 크기(길이 4.6 m·폭 1.9 m·높이 1.5 m) 로 자차 원점(뒷차축)에 놓는다.
    캐빈을 뒤쪽에, 헤드라이트를 앞면에 두어 어느 쪽이 앞인지 보이게 한다. 복셀 위에 그린다(zorder 4)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    bx0, by0, bz0 = _occ_idx(-1.0, -0.95, 0.15); bx1, by1, bz1 = _occ_idx(3.6, 0.95, 0.85)
    cx0, cy0, cz0 = _occ_idx(0.3, -0.8, 0.85); cx1, cy1, cz1 = _occ_idx(2.5, 0.8, 1.5)
    body = _box_faces(bx0, bx1, by0, by1, bz0, bz1)
    cabin = _box_faces(cx0, cx1, cy0, cy1, cz0, cz1)
    ax.add_collection3d(Poly3DCollection(body, facecolors=(0.82, 0.87, 0.95, 0.97), edgecolors=(0.1, 0.12, 0.16, 1), linewidths=0.8, zorder=4))
    cab_colors = [(0.72, 0.78, 0.9, 0.97)] * 5 + [(0.16, 0.2, 0.3, 1.0)]        # 앞면(앞유리)만 어둡게
    ax.add_collection3d(Poly3DCollection(cabin, facecolors=cab_colors, edgecolors=(0.1, 0.12, 0.16, 1), linewidths=0.8, zorder=5))
    hx, hy, hz = _occ_idx(3.6, 0.65, 0.6)
    ax.scatter([hx, hx], [hy, 2 * OCC_EGO_IDX - hy], [hz, hz], c="#ffe66d", s=28, marker="o", depthshade=False, zorder=6)   # 헤드라이트


def _draw_ground_marks(ax, window, fov: float, forward: float):
    """바닥(지면 높이)에 10 m 거리선 + 카메라 화각선. 창 밖으로 나가지 않게 자른다."""
    x0, x1, y0, y1 = window
    zg = _occ_idx(0, 0, 0.0)[2]
    for d in (10, 20, 30, 40):
        xi = _occ_idx(d, 0, 0)[0]
        if xi > x1 - 1:
            break
        ax.plot([xi, xi], [y0 + 1, y1 - 1], [zg, zg], color=(1, 1, 1, 0.28), linewidth=0.8, zorder=2)
        ax.text(xi, y1 - 1, zg + 0.3, f"{d} m", color=(1, 1, 1, 0.75), fontsize=8, ha="left", va="bottom", zorder=7)
    half = np.radians(fov) / 2
    for s in (-1, 1):
        # 화각선 길이: 창의 x 끝·y 끝 중 먼저 닿는 곳까지 (최대 40 m)
        d_x = ((x1 - 1 - OCC_EGO_IDX) * OCC_CELL - forward) / max(np.cos(half), 1e-6)
        y_lim = (y1 - 1 - OCC_EGO_IDX) if s > 0 else (OCC_EGO_IDX - y0 - 1)
        d_y = y_lim * OCC_CELL / max(np.sin(half), 1e-6)
        d = max(0.0, min(40.0, d_x, d_y))
        ax_, ay_, _ = _occ_idx(forward, 0, 0); bx_, by_, _ = _occ_idx(forward + d * np.cos(half), s * d * np.sin(half), 0)
        ax.plot([ax_, bx_], [ay_, by_], [zg, zg], color=(1, 1, 1, 0.45), linewidth=0.9, zorder=2)


def render_occ3d(occ, fov: float = 65.0, forward: float = 1.7) -> bytes:
    """모델 카드의 'Semantic Occupancy' 그림 — 점유 격자(200×200×16, 0.4 m 복셀)를 뒤·위에서 비스듬히 본 3D 복셀 뷰.

    저장소의 평가용 그림(visualize._panel_occupancy)과 같은 규칙: 앞이 화면 위(elev 48°·azim 205°), 도로 위에 떠 있는
    배경 복셀(가로등·간판 따위)은 가려서 도로면이 보이게 한다. 다른 점은 둘 — 카메라 한 대라 채워진 전방 부채꼴만
    잘라 크게 그리므로 복셀 점 크기를 창 크기에 맞춰 정하고(원본은 고정 2.4pt², 확대하면 점 사이가 벌어진다),
    pyplot 대신 Figure 객체를 직접 써서 전역 상태를 건드리지 않는다(작업자 스레드에서 돈다).
    """
    from matplotlib.figure import Figure
    from qwen_drive_perception import visualize as V

    grid = np.asarray(occ).reshape(200, 200, 16).astype(np.int32)
    x0, x1, y0, y1 = V._occupancy_window(grid)
    # 자차 자리는 언제나 그림 안에 (전방만 채워지면 창이 자차 앞에서 시작해 버린다)
    x0, x1 = min(x0, OCC_EGO_IDX - 8), max(x1, OCC_EGO_IDX + 8)
    y0, y1 = min(y0, OCC_EGO_IDX - 8), max(y1, OCC_EGO_IDX + 8)
    # 도로 위에 떠 있는 배경 복셀은 뺀다 (위에서 보면 도로면을 가린다) — visualize 와 같은 규칙
    heights = np.arange(16)
    road_top = np.where(grid == V.OCC_ROAD_LABEL, heights, -1).max(axis=2)
    over_road = (road_top >= 0)[..., None] & (heights > road_top[..., None])
    hides_road = (grid == V.OCC_BACKGROUND_LABEL) & over_road
    x, y, z = np.where((grid != V.OCC_EMPTY_LABEL) & ~hides_road)
    labels = np.clip(grid[x, y, z], 0, len(V._OCC_PALETTE) - 1)

    dpi = 100
    fig = Figure(figsize=(OCC_FIG_PX[0] / dpi, OCC_FIG_PX[1] / dpi), dpi=dpi, facecolor=_BG)
    fig.subplots_adjust(0, 0, 1, 1)
    ax = fig.add_subplot(projection="3d", facecolor=_BG)
    # mplot3d 는 컬렉션마다 "가장 가까운 점" 으로 그리는 순서를 정한다 — 자차 옆 도로 복셀 무리가 통째로 자차 위에 덮인다.
    # 순서는 우리가 정한다(복셀 1 → 자차 5). 컬렉션 안의 점끼리는 여전히 깊이순으로 그려진다.
    ax.computed_zorder = False
    # 점 하나가 격자 한 칸을 덮도록: 그림 폭 ÷ 창의 칸 수 ≈ 칸 하나의 픽셀 폭 → pt² 로 (zoom 1.4 로 보이는 몫을 감안해 0.8)
    span = max(x1 - x0, y1 - y0, 1)
    pt = OCC_FIG_PX[0] / span * 72 / dpi * 0.8
    ax.scatter(x, y, z, c=V._OCC_PALETTE[labels] / 255.0, s=pt * pt, marker="s",
               edgecolors=(0.06, 0.07, 0.09, 0.9), linewidths=0.3, alpha=1.0, rasterized=True, zorder=1)
    # 자차: 지면(z 인덱스 ≈ 2.5, 범위가 -1 m 부터라) 위에 띄워야 도로 복셀에 가려지지 않는다
    _draw_ground_marks(ax, (x0, x1, y0, y1), fov, forward)   # 10 m 거리선 · 화각선 (지면)
    _draw_ego_car(ax)                                         # 가상의 내 차 (실제 크기) — 축척·방향의 기준
    ax.view_init(elev=48, azim=205)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), zlim=(0, 16))
    ax.set_box_aspect((x1 - x0, y1 - y0, 16 * 2.75), zoom=1.4)   # 높이 16칸은 과장하지 않으면 종이처럼 납작하다
    ax.set_axis_off()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=_BG)
    return buf.getvalue()


# ----------------------------------------------------------------------------- HTTP
def make_handler(worker_ref: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _refuse_foreign(self) -> bool:
            """앱(app.py)이 부른 요청만 받는다. 아니면 403 을 보내고 True. GET·POST 둘 다 맨 앞에서 부른다.

            브라우저는 이 맥 안에 있어서, 열어 둔 다른 웹페이지가 127.0.0.1 로 요청을 보낼 수 있다 —
            /overlay 로 **탑뷰에 가짜 경로를 그리거나** /plan·/infer 로 GPU 를 붙들 수 있었다(12/24 재현).
            앱은 urllib 로 부르므로 Origin 이 없다 → Origin 이 있으면 브라우저가 보낸 것이니 전부 거절한다.
            Host 가 이 맥 주소가 아니면 자기 도메인을 127.0.0.1 로 바꿔치기한 것(DNS 리바인딩)이다 → 거절.
            """
            origin = self.headers.get("Origin")
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if origin or (host and host not in ("127.0.0.1", "localhost", "[::1]")):
                self.send_error(403, "cross-origin request refused")
                return True
            return False

        def do_GET(self):
            if self._refuse_foreign():
                return
            if self.path.startswith("/health"):
                w = worker_ref.get("worker")
                self._json(200, {"status": worker_ref.get("status", "loading"), "error": worker_ref.get("error", ""),
                                 "vlm": w.vlm_variant if w else None, "vlm_variants": w.vlm_variants() if w else {},
                                 # GPU 메모리 — 느려졌을 때 스왑인지 모델인지 여기서 갈린다
                                 "mem": w.mlx.call(w.mem) if w else {}})
            else:
                self._json(404, {"error": "not found"})

        def _plan(self):
            """POST /plan — 본문 JSON {"frames": [JPEG b64, 오래된 것부터 4장], "speed": m/s, "nav": 0직진|1좌|2우}"""
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                raw = body.get("views") or {"front": body.get("frames", [])}     # 옛 형식(frames)도 받는다
                views = {k: [Image.open(io.BytesIO(base64.b64decode(f))) for f in v] if v else None
                         for k, v in raw.items()}
                out = worker_ref["worker"].plan(
                    views, float(body.get("speed", 0.0)), int(body.get("nav", 0)),
                    num_samples=int(body.get("samples", 6)), reasoning=bool(body.get("reasoning", True)),
                    seed=int(body.get("seed", 0)), history=body.get("history"),
                    history_velocity=body.get("history_velocity"), history_acceleration=body.get("history_acceleration"),
                    ego_acceleration=body.get("ego_acceleration"))
                self._json(200, out)
            except Exception as exc:  # noqa: BLE001 — 오류는 앱 화면에 띄운다
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _overlay(self):
            """POST /overlay — **다른 프로세스가 그린 궤적**을 받아 다음 탑뷰·카메라 그림에 겹친다.

            그리는 자리는 여기 하나뿐이다(`render_bev`·`render_cam`). Qwen 플래너는 이 작업자 안에
            있어 `plan()` 이 `self.last_plan` 을 직접 채우지만, Alpamayo 를 고르면 궤적은 다른 포트의
            작업자에서 나온다 — 그 길이 없어서 알파마요 궤적은 화면 어디에도 안 그려졌다(2026-09-19).

            본문 {"trajectories": [[[x, y, heading] × 점] × 샘플], "nav": 0직진|1좌|2우}
                  — 자차 좌표계(x 앞·y 왼쪽), 10 Hz, 첫 샘플이 채택 궤적. /plan 응답 그대로 넘기면 된다.
                  {"trajectories": null} 이면 지운다(계획을 껐을 때).
            """
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                traj = body.get("trajectories")
                if not traj:
                    worker_ref["worker"].last_plan = None
                    return self._json(200, {"ok": True, "cleared": True})
                arr = np.asarray(traj, np.float32)
                if arr.ndim != 3 or arr.shape[2] < 2:
                    raise ValueError(f"궤적 모양이 [샘플, 점, 3] 이 아니다: {arr.shape}")
                worker_ref["worker"].last_plan = {"traj": arr, "nav": int(body.get("nav", 0)), "t": time.time()}
                return self._json(200, {"ok": True, "samples": int(arr.shape[0]), "points": int(arr.shape[1])})
            except Exception as exc:  # noqa: BLE001
                return self._json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            if self._refuse_foreign():
                return
            if worker_ref.get("status") != "ready":
                return self._json(503, {"error": "model not ready: " + worker_ref.get("status", "")})
            if self.path.startswith("/plan"):
                return self._plan()
            if self.path.startswith("/overlay"):
                return self._overlay()
            if self.path.startswith("/vlm"):           # POST /vlm {"variant": "mlx-bf16"|"mlx-8bit"|"mlx-4bit"}
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    secs = worker_ref["worker"].set_vlm(str(body.get("variant", "")))
                    return self._json(200, {"ok": True, "vlm": worker_ref["worker"].vlm_variant, "seconds": secs})
                except Exception as exc:  # noqa: BLE001
                    return self._json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            if not self.path.startswith("/infer"):
                return self._json(404, {"error": "not found"})
            if worker_ref.get("status") != "ready":
                return self._json(503, {"error": "model not ready: " + worker_ref.get("status", "")})
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            try:
                cams = [dict(c, pil=Image.open(io.BytesIO(base64.b64decode(c.pop("jpg"))))) for c in body["cams"]]
                out = worker_ref["worker"].infer(cams, float(q.get("thr", 0.25)),
                                                 view=q.get("view", "bev"), occ=q.get("occ", "1") not in ("0", "false"),
                                                 frame_t=body.get("frame_t"))
                self._json(200, out)
            except Exception as exc:  # noqa: BLE001 — 오류는 앱 화면에 띄운다
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main():
    global CACHE_LIMIT_GB
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--model", default=str(ROOT / "Qwen-Drive-1.0-4B"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--backend", choices=("mlx", "torch"), default="mlx", help="인식 헤드 실행기 — mlx 가 기본(3D 합성곱이 torch MPS 의 1/3 시간)")
    parser.add_argument("--heads-dtype", choices=("bfloat16", "float32"), default="bfloat16",
                        help="MLX 헤드 정밀도. float32 는 MLX_METAL_GPU_ARCH=apple9 환경변수와 함께(없으면 M5 가 bf16 정밀도로 돌린다)")
    parser.add_argument("--vlm", choices=("mlx-bf16", "mlx-8bit", "mlx-4bit", "torch"), default="mlx-bf16",
                        help="VLM(탭·추론 문장·플래너 캐시) 실행기. mlx-* 면 torch VLM 을 안 올리고 플래너도 MLX")
    parser.add_argument("--vlm16", default=None, help="mlx-vlm bf16 폴더 (기본 Qwen-Drive-1.0-4B-VLM-mlx-bf16)")
    parser.add_argument("--vlm8", default=None, help="mlx-vlm 8bit 폴더 (기본 Qwen-Drive-1.0-4B-VLM-mlx-8bit)")
    parser.add_argument("--vlm4", default=None, help="mlx-vlm 4bit 폴더 (기본 Qwen-Drive-1.0-4B-VLM-mlx-4bit)")
    parser.add_argument("--mlx-cache-gb", type=int, default=CACHE_LIMIT_GB,
                        help="MLX 버퍼 캐시 한도(GB). 0 = 한도 없음(MLX 기본 — 64GB 기계에서 53GB 를 붙든다)")
    args = parser.parse_args()
    CACHE_LIMIT_GB = args.mlx_cache_gb
    ref: dict = {"status": "loading"}

    def load():
        try:
            t0 = time.perf_counter()
            ref["worker"] = Worker(Path(args.model), args.device, backend=args.backend, heads_dtype=args.heads_dtype,
                                   vlm=args.vlm, vlm16=args.vlm16, vlm8=args.vlm8, vlm4=args.vlm4)
            # 첫 프레임이 느리지 않게: GPU 커널 준비와 빈 볼륨 응답 계산을 준비 단계에서 끝낸다
            ref["worker"].infer([{"view": "front", "pil": Image.new("RGB", (1280, 720), (90, 90, 90)),
                                  "fov": 65, "height": 1.5, "forward": 1.7, "pitch": 0.0, "yaw": 0.0}],
                                0.25, view="bev", occ=True)
            ref["status"] = "ready"
            print(f"BEV 작업자 준비 {time.perf_counter() - t0:.1f}초", flush=True)
        except Exception as exc:  # noqa: BLE001
            ref["status"], ref["error"] = "error", f"{type(exc).__name__}: {exc}"
            print("BEV 작업자 로드 실패:", ref["error"], flush=True)

    threading.Thread(target=load, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ref))
    print(f"BEV 작업자 http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
