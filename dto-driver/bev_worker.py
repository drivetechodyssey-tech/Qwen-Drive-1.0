"""DTO Driver BEV 작업자 — 전방 카메라 프레임 한 장으로 3D 검출·점유·지도를 만들어 탑뷰(BEV) PNG 로 돌려준다.

`.venv`(PyTorch MPS + qwen_drive) 에서 돈다. 앱(.venv-mlx)은 HTTP 로 프레임을 보낸다.

    .venv/bin/python dto-driver/bev_worker.py --port 8791

    POST /infer?fov=65&height=1.5&forward=1.7&pitch=0&thr=0.25&view=bev&occ=1   (본문: JPEG)
      pitch = 카메라 기울기(도, + 가 아래를 향함). 대시보드 거치 폰은 보통 몇 도 기울어 있어 이걸 안 주면 상자가 뜨거나 파묻힌다.
      → {"png_b64": 탑뷰, "map_png_b64": 지도 분할, "cam_jpg_b64": 상자를 얹은 카메라 프레임,
         "occ_png_b64": 3D 점유 복셀 그림(view=occ 일 때만), "has_occ": 점유를 계산했나,
         "boxes": N, "objects": {...}, "occ_cells": 복셀 수|null, "latency": s, "frame_size": [w, h]}
      view = 화면이 보고 있는 그림(bev|occ|map|cam). occ=0 이거나 view 가 map/cam 이면 점유 가지(3D U-Net)를 건너뛴다 — 빠른 경로.
    GET  /health → {"status": "ready"}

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


class LiveFrame:
    """PerceptionFrame 과 같은 얼굴을 한, 카메라 한 대짜리 프레임."""

    dataset_type = "nuscenes"
    cam_order = ["CAM_FRONT"]
    content = [{"text": "<FRONT VIEW>"}, {"image": "CAM_FRONT"}, {"text": "Analyze the scene."}]
    token = "live"

    def __init__(self, pil: Image.Image, fov_deg: float, height: float, forward: float, pitch_deg: float = 0.0):
        from qwen_drive_perception import geometry

        self.pil = pil.convert("RGB")
        w, h = self.pil.size
        fx = (w / 2) / np.tan(np.radians(fov_deg) / 2)
        self.K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])      # 폰·노트북 카메라는 주점이 화면 중앙
        # 카메라 자세: nuScenes 전방 카메라 자세에 기울기를 더한다. + 가 아래를 향함(지평선이 화면 위로 올라간다).
        # sensor2lidar 를 오른쪽에서 돌리면 카메라 자기 축 기준 회전이 된다. 부호는 실측으로 맞췄다(아래 검증 스크립트).
        self.R = _R_FRONT @ _rot_x(-pitch_deg)
        # 카메라 위치: 자차 원점에서 앞으로 forward m, 높이 height m (nuScenes 라이다 기준으로 환산)
        self.t = np.array([-0.005, forward - _LIDAR2EGO[0, 3], height - _LIDAR2EGO[2, 3]])
        self.lidar2ego = _LIDAR2EGO
        self._geometry = geometry

    def image(self, cam: str) -> Image.Image:
        return self.pil

    def img_metas(self, image_size=(896, 512), image_grid=(32, 56)) -> dict:
        target_w, target_h = image_size
        w, h = self.pil.size
        lidar2img = self._geometry.apply_image_scale(
            self._geometry.build_lidar2img(self.K, self.R, self.t), target_w / w, target_h / h
        )[None]
        return {
            "sample_token": self.token, "dataset_type": self.dataset_type, "cam_order": self.cam_order,
            "lidar2img": lidar2img.astype(np.float32), "lidar2ego": self.lidar2ego[None].astype(np.float32),
            "img_shape": [(target_h, target_w)], "box_coord_system": "ego",
        }


class Worker:
    def __init__(self, model_dir: Path, device: str):
        import torch
        from transformers import AutoTokenizer

        from qwen_drive import QwenDriveForPlanning
        from qwen_drive_perception import QwenDrivePerception, configuration_perception as C, geometry
        from qwen_drive_perception.dataset import PerceptionProcessor

        self.torch, self.C, self.geometry, self.device = torch, C, geometry, device
        holder = QwenDriveForPlanning.from_pretrained(str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa")
        vlm = holder.vlm
        del holder.planning_expert
        self.model = QwenDrivePerception.from_pretrained(str(model_dir / "perception"), dtype=torch.bfloat16).to(device).eval()
        self.processor = PerceptionProcessor(AutoTokenizer.from_pretrained(str(model_dir)))
        self.model.attach(vlm.to(device), self.processor)
        self.transformer = self.model.bev_modeling.head.transformer   # skip_occ 플래그를 여기 꽂는다
        # 카메라 한 대는 복셀 볼륨의 전방 부채꼴만 채운다 — 3D 합성곱을 그 둘레에만 돌린다(결과는 전체 계산과 같다, view_transform 참고)
        self.model.bev_modeling.view_trans.crop_frustum = True
        self.lock = threading.Lock()

    def infer(self, pil: Image.Image, fov: float, height: float, forward: float, thr: float, view: str = "bev", occ: bool = True,
              pitch: float = 0.0) -> dict:
        t0 = time.perf_counter()
        frame = LiveFrame(pil, fov, height, forward, pitch)
        want_occ = occ and view in ("bev", "occ")          # 탑뷰의 점유층·3D 점유에만 점유가 필요하다
        with self.lock, self.torch.no_grad():
            self.transformer.skip_occ = not want_occ
            inputs, metas = self.processor(frame, device=self.device)
            result = self.model.infer(inputs, metas)
        keep = result["scores"] > thr
        boxes_lidar = result["boxes"][keep]                # 카메라 투영은 라이다 좌표 그대로
        boxes = boxes_lidar
        if len(boxes):
            boxes = self.geometry.lidar_to_ego_boxes(self.torch.as_tensor(boxes), self.torch.as_tensor(frame.lidar2ego)).numpy()
        labels = result["labels"][keep]
        occ_grid = result["occ"]                           # 건너뛰었으면 None
        png = render_bev(self.C, self.geometry, occ_grid, result["map"], boxes, labels, fov, forward)
        map_png = render_map(self.C, result["map"], fov, forward)
        cam_jpg = render_cam(self.C, self.geometry, frame, boxes_lidar, labels)
        names = self.C.DET_CLASS_NAMES
        objects: dict[str, int] = {}
        for lab in labels:
            objects[names[int(lab)]] = objects.get(names[int(lab)], 0) + 1
        out = {
            "png_b64": base64.b64encode(png).decode(), "map_png_b64": base64.b64encode(map_png).decode(),
            "cam_jpg_b64": base64.b64encode(cam_jpg).decode(), "has_occ": occ_grid is not None,
            "boxes": int(keep.sum()), "objects": objects, "frame_size": list(pil.size),
            "occ_cells": int((occ_grid != self.C.OCC_EMPTY_LABEL).sum()) if occ_grid is not None else None,
        }
        if occ_grid is not None and view == "occ":          # 3D 복셀 그림은 보고 있을 때만 (0.2~0.45초)
            out["occ_png_b64"] = base64.b64encode(render_occ3d(occ_grid, fov, forward)).decode()
        out["latency"] = round(time.perf_counter() - t0, 2)
        return out


# ----------------------------------------------------------------------------- 탑뷰 그리기
PX_PER_M = 16
X_RANGE = (-10.0, 50.0)     # 앞(+x) 위쪽으로 50 m, 뒤로 10 m
Y_RANGE = (-20.0, 20.0)     # 왼쪽(+y) 이 화면 왼쪽
W_PX, H_PX = int((Y_RANGE[1] - Y_RANGE[0]) * PX_PER_M), int((X_RANGE[1] - X_RANGE[0]) * PX_PER_M)


def _to_px(x, y):
    """자차 좌표(x 앞, y 왼쪽, m) → 화면 픽셀(가로, 세로)."""
    return (Y_RANGE[1] - y) * PX_PER_M, (X_RANGE[1] - x) * PX_PER_M


def render_bev(C, geometry, occ, map_raster, boxes, labels, fov: float, forward: float) -> bytes:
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
    # 5) 자차
    draw.polygon([_to_px(2.0, 0.0), _to_px(-1.0, 0.9), _to_px(-1.0, -0.9)], fill=(255, 255, 255, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ----------------------------------------------------------------------------- 카메라 프레임에 상자 얹기
def render_cam(C, geometry, frame: "LiveFrame", boxes_lidar, labels, quality: int = 80) -> bytes:
    """작업자가 분석한 그 프레임 위에 3D 상자를 투영해 그린다(모델 카드의 'Multi-view (pred.)').

    투영 행렬은 원본 해상도로 새로 짠다(모델용 lidar2img 는 896×512 로 접혀 있다). 카메라 자세가 화각·높이 근사값이라
    상자가 차 위에 앉으면 값이 맞고, 떠 있거나 파묻히면 화면의 화각·높이를 돌려 맞출 수 있다 — 보정 도구이기도 하다.
    라이브 영상이 아니라 분석 프레임에 그리는 이유: 인식이 몇 초 늦어 라이브에 얹으면 차가 지나간 자리에 상자가 뜬다.
    """
    img = frame.pil.copy()
    if len(boxes_lidar):
        w, h = img.size
        lidar2img = geometry.build_lidar2img(frame.K, frame.R, frame.t)
        uv, valid = geometry.project_to_image(geometry.box_corners(np.asarray(boxes_lidar)), lidar2img, w, h)
        draw = ImageDraw.Draw(img)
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

        def do_GET(self):
            if self.path.startswith("/health"):
                self._json(200, {"status": worker_ref.get("status", "loading"), "error": worker_ref.get("error", "")})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/infer"):
                return self._json(404, {"error": "not found"})
            if worker_ref.get("status") != "ready":
                return self._json(503, {"error": "model not ready: " + worker_ref.get("status", "")})
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            length = int(self.headers.get("Content-Length", 0))
            pil = Image.open(io.BytesIO(self.rfile.read(length)))
            try:
                out = worker_ref["worker"].infer(pil, float(q.get("fov", 65)), float(q.get("height", 1.5)), float(q.get("forward", 1.7)), float(q.get("thr", 0.25)),
                                                 view=q.get("view", "bev"), occ=q.get("occ", "1") not in ("0", "false"),
                                                 pitch=float(q.get("pitch", 0)))
                self._json(200, out)
            except Exception as exc:  # noqa: BLE001 — 오류는 앱 화면에 띄운다
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--model", default=str(ROOT / "Qwen-Drive-1.0-4B"))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    ref: dict = {"status": "loading"}

    def load():
        try:
            t0 = time.perf_counter()
            ref["worker"] = Worker(Path(args.model), args.device)
            # 첫 프레임이 느리지 않게: GPU 커널 준비와 빈 볼륨 응답 계산을 준비 단계에서 끝낸다
            ref["worker"].infer(Image.new("RGB", (1280, 720), (90, 90, 90)), 65, 1.5, 1.7, 0.25, view="bev", occ=True)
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
