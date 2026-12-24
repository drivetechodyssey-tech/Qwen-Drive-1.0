"""DTO Driver — 카메라(아이폰 연속성 카메라·맥북·동영상·화면)를 보며 3D 탑뷰와 한두 문장 답을 띄우는 웹앱.

    .venv-mlx/bin/python dto-driver/app.py                          # 카메라 자동: 아이폰이 보이면 아이폰, 아니면 맥북
    .venv-mlx/bin/python dto-driver/app.py --source camera:1        # 번호로 지정 (목록은 화면 상단 드롭다운 또는 --list-cameras)
    .venv-mlx/bin/python dto-driver/app.py --source file:/path/clip.mov --start 700
    .venv-mlx/bin/python dto-driver/app.py --source screen:0

브라우저에서 http://127.0.0.1:8790. 화면에서 카메라를 바꾸고, "앱 종료" 로 카메라·모델·작업자를 전부 내린다.
답변은 mlx-vlm(Qwen-Drive VLM), 3D 탑뷰는 .venv 의 bev_worker.py(PyTorch 인식 헤드) 가 만든다.
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import math
from contextlib import nullcontext
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import zlib
import urllib.parse
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class QuietHTTPServer(ThreadingHTTPServer):
    """브라우저가 연결을 끊어 생기는 BrokenPipe·ConnectionReset 은 정상 상황이라 트레이스백을 찍지 않는다."""

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
QUESTIONS = {
    "en": "In one or two short sentences: what is the traffic situation ahead, and what is the safest action right now?",
    "ko": "In one or two short sentences: what is the traffic situation ahead, and what is the safest action right now? Answer in Korean.",
}


# ----------------------------------------------------------------------------- 카메라 목록
CALIB_PATH = HERE / "calib.json"      # 카메라 이름별 보정값(렌즈·화각·높이·기울기) — 다음 실행에 자동 적용된다
SETTINGS_PATH = HERE / "settings.json"   # 화면에서 고른 것 중 다음 실행에도 남길 것: 답 언어, 답변 모델 정밀도(16/8비트)


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_PATH.read_text())
    except Exception:  # noqa: BLE001
        return {}


def check_model_dir(p: str) -> str:
    """모델 폴더로 쓸 수 있나 — 쓸 수 있으면 빈 문자열, 아니면 사람이 읽을 이유를 돌려준다."""
    path = Path(p).expanduser()
    if not path.is_dir():
        return f"그런 폴더가 없다: {path}"
    if not (path / "config.json").exists():
        return f"모델 폴더가 아니다 — config.json 이 없다: {path}"
    if not any(path.glob("*.safetensors")):
        return f"가중치(.safetensors)가 없다: {path}"
    return ""


def weights_missing(folder: Path) -> bool:
    """가중치 조각이 하나라도 빠졌나. 받다 만 폴더(목록만 있음)와 끊어진 링크(캐시 본체를 지움)도 「없음」으로 본다."""
    index = folder / "model.safetensors.index.json"
    try:
        names = (set(json.loads(index.read_text())["weight_map"].values()) if index.exists()
                 else {p.name for p in folder.glob("*.safetensors")})
    except (OSError, ValueError, KeyError):
        return True
    return not names or any(not (folder / n).exists() for n in names)


def hf_local_dir(repo: str) -> Path | None:
    """허깅페이스 저장소를 **이미 받아 둔** 폴더. 없으면 None — 여기서 내려받지 않는다. 폴더 경로를 줘도 된다."""
    path = Path(repo).expanduser()
    if path.is_dir():
        return path
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo, local_files_only=True))
    except Exception:  # noqa: BLE001 — 캐시에 없거나, 없는 폴더 경로다
        return None


def alpamayo_missing(engine: str, args) -> list[str]:
    """고른 Alpamayo 를 띄우는 데 없는 파일들. 다 있으면 빈 목록 — 작업자를 띄우기 **전에** 본다.

    왜: 작업자의 from_pretrained 는 모델이 없으면 22GB 를 말없이 내려받는다. 화면에는 「올리는 중」만 떠서
    사용자는 받는 줄도 모른다(12/24 실제로 그랬다).
    """
    need = []

    def folder(path: str, what: str):
        full = Path(path).expanduser()
        if not (full / "config.json").exists() or weights_missing(full):
            need.append(f"{what}: {full}")

    if engine == "alpamayo2":
        folder(args.alpamayo2_vlm, "MLX 변환본 폴더")
        if not Path(args.alpamayo2_expert).expanduser().is_file():
            need.append(f"expert 가중치 파일: {Path(args.alpamayo2_expert).expanduser()}")
        found = hf_local_dir("nvidia/Alpamayo2-Super")
        if found is None or not (found / "config.json").exists():
            need.append("설정 파일 — 받는 명령: hf download nvidia/Alpamayo2-Super config.json")
        return need
    model = args.alpamayo_model
    found = hf_local_dir(model)
    if found is None or not (found / "config.json").exists() or weights_missing(found):
        need.append("원본 모델(약 22GB) — 받는 명령: hf download " + model if model == "nvidia/Alpamayo-1.5-10B"
                    else f"원본 모델: {model}")
    if args.alpamayo_mlx_vlm:
        folder(args.alpamayo_mlx_vlm, "MLX 변환본 폴더")
    if model == "nvidia/Alpamayo-1.5-10B":        # 이 체크포인트가 이름으로 부르는 설정·토크나이저 (수 MB)
        for repo in (args.alpamayo_vlm_config or "nvidia/Cosmos-Reason2-8B", "Qwen/Qwen3-VL-2B-Instruct"):
            if hf_local_dir(repo) is None:
                need.append(f"설정 파일 — 받는 명령: hf download {repo} --exclude '*.safetensors'")
    return need


def save_settings(**kv) -> None:
    d = load_settings()
    d.update(kv)
    SETTINGS_PATH.write_text(json.dumps(d, ensure_ascii=False, indent=1))
# 렌즈 프리셋: 16:9 영상의 수평 화각(도). 아이폰은 35 mm 환산 초점거리에서 계산(4:3 센서 대각 기준, 영상은 가로를 그대로 쓴다).
# 연속성 카메라의 0.5×/1× 는 맥 메뉴막대의 카메라 메뉴에서 고르는 것이라 앱은 "어느 렌즈인지" 만 알려받는다. 값은 근사 — 「카메라」 뷰로 맞춘다.
LENS_PRESETS = [
    ("iphone-0.5x", "아이폰 0.5× 초광각", 106),
    ("iphone-1x", "아이폰 1× 메인", 72),
    ("iphone-28", "아이폰 28 mm", 63),
    ("iphone-35", "아이폰 35 mm", 53),
    ("iphone-2x", "아이폰 2×", 40),
    ("iphone-5x", "아이폰 5× 망원", 16),
    ("macbook", "맥북", 65),
    # Insta360 One RS 웹캠 모드는 어안(등거리 투영) 그대로 나온다 — 앱이 펴서 90° 핀홀로 만든다(아래 Dewarper).
    # 원본 화각 100° 는 2026-09-16 주행 프레임의 굴뚝 세로선 곡률로 잰 값(HANDOFF.md 「어안 펴기」).
    ("insta360-rs", "Insta360 One RS 웹캠 (어안 펴기)", 90),
    ("custom", "직접 입력", None),
]
LENS_FOV = {k: f for k, _, f in LENS_PRESETS if f}
DEWARP_LENSES = {"insta360-rs"}          # 고르면 어안 펴기를 함께 켜는 렌즈
DEFAULT_RAW_FOV = 100.0                  # 어안 원본의 수평 화각(등거리 모델), 도


class Dewarper:
    """어안(등거리 투영) 프레임을 핀홀(직선이 직선으로 찍히는) 프레임으로 편다.

    탑뷰 인식·속도 추정·상자 투영은 전부 「화각 하나짜리 핀홀」을 가정한다. Insta360 같은 액션캠은
    직선이 활처럼 휘는 어안이라 숫자 하나로는 중앙과 가장자리를 동시에 못 맞춘다 — 그래서 먼저 편다.
    raw_fov: 원본의 수평 화각(등거리 모델 r = f·θ). out_fov: 펴진 그림의 수평 화각 — 이 값이 곧
    화면의 「화각°」이고, 우리가 정한 값이라 정확하다. 원본이 out_fov 보다 좁으면 가장자리가 검게 남는다.
    지도는 프레임 크기마다 한 번만 만든다(1280×720 remap 은 프레임당 1~2 ms).
    """

    def __init__(self, raw_fov: float, out_fov: float):
        self.raw_fov, self.out_fov = float(raw_fov), float(out_fov)
        self._maps = None
        self._shape = None

    def __call__(self, frame):
        h, w = frame.shape[:2]
        if self._shape != (h, w):
            cx, cy = w / 2, h / 2
            f_fish = (w / 2) / math.radians(self.raw_fov / 2)          # 등거리: 가장자리 픽셀이 반화각
            f_out = (w / 2) / math.tan(math.radians(self.out_fov / 2))  # 핀홀: 같은 폭에 out_fov
            K = np.array([[f_fish, 0, cx], [0, f_fish, cy], [0, 0, 1]], np.float64)
            P = np.array([[f_out, 0, cx], [0, f_out, cy], [0, 0, 1]], np.float64)
            self._maps = cv2.fisheye.initUndistortRectifyMap(K, np.zeros(4), np.eye(3), P, (w, h), cv2.CV_16SC2)
            self._shape = (h, w)
        return cv2.remap(frame, self._maps[0], self._maps[1], cv2.INTER_LINEAR)


class VirtualRig:
    """넓은 카메라 **한 대**에서 좌전·전방·우전 세 장을 만든다 — 광학 중심이 같은 가상 3대 리그.

    왜 되나: 세 장이 같은 점에서 **방향만 다르게** 본 그림이면 시차가 0이라 기하가 정확히 맞는다.
    진짜 3대와 다른 건 (1) 베이스라인이 없어 깊이 단서가 안 늘고 (2) 렌즈가 담는 각도 밖은 못 본다는 것뿐이다.
    그 둘을 빼면, 같은 프레임을 좌·우 칸에 복사해 넣던 것(지금 Qwen 플래너가 하는 일)보다
    **기하적으로 말이 된다** — 복사본은 「좌전 카메라가 전방과 똑같이 본다」는 불가능한 장면이다.

    **자르는 게 아니라 다시 렌더한다.** 잘라 쓰면 광축이 화면 밖으로 나가 원근이 틀어진다.
    가상 카메라마다 회전 R 을 주고 remap 하면 가장자리에서도 직선이 직선으로 남는다.

    src_fov: 들어오는 그림의 수평 화각(도). fisheye=True 면 등거리 어안 원본, False 면 이미 핀홀.
    out_fov: 만들어 낼 가상 카메라 각각의 수평 화각. yaw: 좌·우를 몇 도 틀지 (+ 가 왼쪽, 앱 규약).

    담기는 범위는 `yaw + out_fov/2 ≤ src_fov/2` 여야 검은 데가 안 생긴다.
    Insta360 One RS 웹캠(원본 100°)이면 out_fov 60 · yaw 20 이 딱 ±50° 를 채운다.
    """

    VIEWS = ("left", "front", "right")

    def __init__(self, src_fov: float, out_fov: float, yaw: float, fisheye: bool):
        self.src_fov, self.out_fov, self.yaw, self.fisheye = float(src_fov), float(out_fov), float(yaw), bool(fisheye)
        self._maps: dict = {}
        self._shape = None

    def covers(self) -> bool:
        """렌즈가 담는 각도 안에 세 뷰가 다 들어오나 — 아니면 가장자리가 검게 남는다."""
        return self.yaw + self.out_fov / 2 <= self.src_fov / 2 + 1e-6

    def _build(self, w: int, h: int):
        cx, cy = w / 2, h / 2
        # 들어오는 그림의 내부 파라미터: 어안은 등거리(r = f·θ), 핀홀은 tan
        f_src = ((w / 2) / math.radians(self.src_fov / 2) if self.fisheye
                 else (w / 2) / math.tan(math.radians(self.src_fov / 2)))
        f_out = (w / 2) / math.tan(math.radians(self.out_fov / 2))
        K = np.array([[f_src, 0, cx], [0, f_src, cy], [0, 0, 1]], np.float64)
        P = np.array([[f_out, 0, cx], [0, f_out, cy], [0, 0, 1]], np.float64)
        maps = {}
        for view in self.VIEWS:
            deg = {"left": self.yaw, "front": 0.0, "right": -self.yaw}[view]
            # OpenCV 카메라 좌표(x 오른쪽·y 아래·z 앞)에서 좌우 회전은 y 축 돌리기.
            # initUndistortRectifyMap 의 R 은 「출력 → 원본」 방향이라, 왼쪽을 보려면 +deg 를 그대로 쓴다.
            # (부호는 실제 프레임으로 확인했다 — 반대로 넣으면 좌·우 그림이 서로 바뀐다.)
            t = math.radians(deg)
            R = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]], np.float64)
            if self.fisheye:
                maps[view] = cv2.fisheye.initUndistortRectifyMap(K, np.zeros(4), R, P, (w, h), cv2.CV_16SC2)
            else:
                maps[view] = cv2.initUndistortRectifyMap(K, np.zeros(5), R, P, (w, h), cv2.CV_16SC2)
        self._maps, self._shape = maps, (h, w)

    def __call__(self, frame) -> dict:
        """한 장 → {"left": …, "front": …, "right": …}. remap 셋이라 1280×720 에서 3~5 ms."""
        h, w = frame.shape[:2]
        if self._shape != (h, w):
            self._build(w, h)
        return {v: cv2.remap(frame, self._maps[v][0], self._maps[v][1], cv2.INTER_LINEAR) for v in self.VIEWS}


def load_calib() -> dict:
    try:
        return json.loads(CALIB_PATH.read_text())
    except Exception:  # noqa: BLE001 — 없거나 깨졌으면 빈 것으로
        return {}


def save_calib(name: str, entry: dict) -> None:
    d = load_calib()
    d[name] = entry
    CALIB_PATH.write_text(json.dumps(d, ensure_ascii=False, indent=1))


def default_lens(source_name: str) -> str:
    n = source_name.lower()
    return "insta360-rs" if "insta360" in n else "iphone-1x" if "iphone" in n else "macbook"


def sync_dewarp(state: "State", source) -> None:
    """화면의 어안 펴기 설정을 이 입력원에 건다. 카메라를 바꾸거나 다시 열 때마다 불러야 한다 —
    펴기는 Source 에 붙어 있어서 새 Source 는 빈손으로 태어난다."""
    if source is None:
        return
    b = state.bev
    if b.get("dewarp"):
        d = source.dewarp
        if d is None or (d.raw_fov, d.out_fov) != (float(b["raw_fov"]), float(b["fov"])):
            source.dewarp = Dewarper(b["raw_fov"], b["fov"])
    else:
        source.dewarp = None


def sync_rig(state: "State", source) -> None:
    """가상 3대 리그가 원본을 필요로 하면 Source 에게 담으라고 알린다. 끄면 안 담는다(메모리).

    어안 펴기가 꺼진 카메라(아이폰 등)는 이미 핀홀이라 `frame` 자체가 원본이다 — 그때는
    `keep_raw` 가 필요 없고, 리그가 `fisheye=False` 로 그 프레임을 직접 쓴다.
    """
    if source is None:
        return
    source.keep_raw = bool(state.rig["on"]) and source.dewarp is not None


def make_rig(state: "State", source) -> "VirtualRig | None":
    """지금 설정으로 쓸 리그. 꺼져 있거나 쓸 수 없으면 None."""
    if not state.rig["on"] or source is None:
        return None
    fisheye = source.dewarp is not None
    src_fov = float(state.bev["raw_fov"] if fisheye else state.bev["fov"])
    return VirtualRig(src_fov, float(state.rig["fov"]), float(state.rig["yaw"]), fisheye)


def apply_camera_calib(state: "State", source) -> None:
    """카메라를 열거나 바꿀 때: 이 카메라 이름으로 저장된 보정값이 있으면 그걸, 없으면 장치 종류별 렌즈 기본값을 화각에 넣는다.
    파일·화면 입력은 건드리지 않는다(사용자가 준 값 유지)."""
    if getattr(source, "kind", "") != "camera":
        return
    saved = load_calib().get(source.name)
    with state.lock:
        if saved:
            state.bev.update({k: saved[k] for k in ("lens", "fov", "height", "pitch", "dewarp", "raw_fov") if k in saved})
            if "dewarp" not in saved:                     # 옛 보정 파일: 렌즈 종류로 정한다
                state.bev["dewarp"] = saved.get("lens") in DEWARP_LENSES
            state.bev["calib_from"] = "saved"
        else:
            lens = default_lens(source.name)
            state.bev.update(lens=lens, fov=LENS_FOV[lens], pitch=0.0,   # 기울기는 거치대마다 다르니 0 부터; 높이는 유지
                             dewarp=lens in DEWARP_LENSES, raw_fov=DEFAULT_RAW_FOV)
            state.bev["calib_from"] = "default"
        sync_dewarp(state, source)
        sync_rig(state, source)


# ----------------------------------------------------------------------------- 주소 내비
# 키도 설치도 필요 없는 두 공개 서비스만 쓴다(서버가 대신 받아온다 — 화면은 밖으로 안 나간다).
#   Nominatim  주소 → 좌표.  초당 1회·User-Agent 필수가 이용 규칙이다.
#   OSRM 데모  좌표 → 경로·회전 목록.  개인용은 괜찮지만 상업적 사용은 금지다.
# 둘 다 인터넷이 있어야 한다 — 경로를 한 번 받아두면 그 뒤 안내는 오프라인에서도 돈다.
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_URL = "https://router.project-osrm.org/route/v1/driving/"
NET_UA = "DTO-Driver/1.0 (+https://github.com/drivetechodyssey-tech/Qwen-Drive-1.0)"   # 연락처(이메일)는 넣지 않는다 — 요청마다 바깥 서버로 나간다

# OSRM 의 회전 표현 → 한국어. modifier 가 좌·우를 가르고, type 이 무슨 동작인지 말한다.
TURN_KO = {"left": "좌회전", "slight left": "왼쪽", "sharp left": "급좌회전",
           "right": "우회전", "slight right": "오른쪽", "sharp right": "급우회전",
           "straight": "직진", "uturn": "유턴"}
TYPE_KO = {"depart": "출발", "arrive": "도착", "merge": "합류", "on ramp": "진입로",
           "off ramp": "출구", "fork": "갈림길", "roundabout": "로터리", "rotary": "로터리",
           "end of road": "길 끝", "continue": "계속", "new name": "계속", "turn": ""}


def haversine_m(a: tuple, b: tuple) -> float:
    """두 (위도, 경도) 사이 거리(m). 지구를 공으로 본 근사 — 수백 m 규모에선 오차가 무시된다."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371000 * math.asin(math.sqrt(h))


def _get_json(url: str, timeout: float = 12.0):
    req = urllib.request.Request(url, headers={"User-Agent": NET_UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def geocode(q: str, near: tuple | None = None) -> list[dict]:
    """주소·장소 이름으로 후보를 찾는다. 지금 위치를 주면 그 근처를 먼저 보여준다."""
    params = {"q": q, "format": "json", "limit": "6", "addressdetails": "0"}
    if near:                       # 반경 약 0.7도(≈70 km) 상자 — 같은 이름의 먼 곳을 걸러낸다
        lat, lon = near
        params["viewbox"] = f"{lon - 0.7},{lat + 0.7},{lon + 0.7},{lat - 0.7}"
        params["bounded"] = "0"
    rows = _get_json(NOMINATIM_URL + "?" + urllib.parse.urlencode(params))
    out = []
    for r in rows:
        lat, lon = float(r["lat"]), float(r["lon"])
        out.append({"lat": lat, "lon": lon, "name": r.get("display_name", ""),
                    "dist_km": round(haversine_m(near, (lat, lon)) / 1000, 1) if near else None})
    if near:
        out.sort(key=lambda r: r["dist_km"])
    return out


def osrm_route(src: tuple, dst: tuple) -> dict:
    """출발→도착 경로. 좌표 배열과 회전 목록을 그대로 받는다(폴리라인 디코딩이 필요 없게 geojson)."""
    url = (f"{OSRM_URL}{src[1]},{src[0]};{dst[1]},{dst[0]}"
           "?overview=full&geometries=geojson&steps=true&annotations=false")
    d = _get_json(url)
    if d.get("code") != "Ok" or not d.get("routes"):
        raise RuntimeError(f"경로를 못 찾았다: {d.get('code')} {d.get('message', '')}".strip())
    r = d["routes"][0]
    coords = [[c[1], c[0]] for c in r["geometry"]["coordinates"]]      # [lon,lat] → [lat,lon]
    steps = []
    for s in r["legs"][0]["steps"]:
        m = s["maneuver"]
        mod, typ = m.get("modifier", ""), m.get("type", "")
        if typ == "arrive":
            text = "목적지 도착"
        elif typ == "depart":
            text = "출발"
        else:
            head = TYPE_KO.get(typ, "")
            turn = TURN_KO.get(mod, "")
            text = (f"{head} {turn}".strip() or turn or head or "직진")
        road = s.get("name") or ""
        steps.append({"lat": m["location"][1], "lon": m["location"][0],
                      "text": (f"{text} — {road}" if road else text),
                      "mod": mod, "type": typ, "dist": round(s.get("distance", 0))})
    return {"coords": coords, "steps": steps,
            "distance": round(r["distance"]), "duration": round(r["duration"])}


def nav_from_modifier(mod: str) -> int:
    """회전 방향 → 경로 계획의 내비 값(0 직진 · 1 좌 · 2 우). 모델은 이 셋만 안다."""
    if "left" in mod:
        return 1
    if "right" in mod:
        return 2
    return 0


def advance_route(state: "State", lat: float, lon: float) -> None:
    """새 위치가 올 때마다 「다음 회전은 무엇이고 몇 m 앞인가」를 다시 센다.

    호출하는 쪽이 이미 state.lock 을 잡고 있다.
    지나친 회전은 건너뛴다 — 회전 지점을 25 m 안으로 스쳤다가 멀어지면 지난 것으로 본다.
    """
    r = state.route
    if not r["on"] or not r["steps"]:
        return
    here = (lat, lon)
    i = r["step_i"]
    while i < len(r["steps"]) - 1:
        s = r["steps"][i]
        d = haversine_m(here, (s["lat"], s["lon"]))
        nxt = haversine_m(here, (r["steps"][i + 1]["lat"], r["steps"][i + 1]["lon"]))
        if d < 25 or nxt < d:      # 스쳤거나, 다음 회전이 더 가까우면 이미 지난 것
            i += 1
            continue
        break
    r["step_i"] = i
    s = r["steps"][i]
    r["next_dist"] = round(haversine_m(here, (s["lat"], s["lon"])))
    r["next_text"] = s["text"]
    r["next_mod"] = s["mod"]
    # 남은 거리 — 경로 위에서 가장 가까운 점부터 끝까지
    if r["coords"]:
        j = min(range(len(r["coords"])), key=lambda k: haversine_m(here, tuple(r["coords"][k])))
        r["remain_m"] = round(sum(haversine_m(tuple(r["coords"][k]), tuple(r["coords"][k + 1]))
                                  for k in range(j, len(r["coords"]) - 1)))
        r["arrived"] = r["remain_m"] < 30
    # 경로 따라 내비 버튼을 자동으로 — 회전이 코앞일 때만 바꾸고 지나면 직진으로 되돌린다
    if r["auto_nav"]:
        state.plan["nav"] = nav_from_modifier(s["mod"]) if (r["next_dist"] or 9999) < 80 else 0
    raw = getattr(state, "raw", None)
    if raw is not None:
        raw.route_line("pos")       # 원본 녹화: 위치가 올 때마다(RaceBox 10 Hz) 다음 회전·남은 거리를 시각과 함께


# ----------------------------------------------------------------------------- 지도 타일
TILE_DIR = HERE / "tiles"
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"


def fetch_tile(z: int, x: int, y: int) -> bytes:
    """OSM 타일 한 장. 받은 건 디스크에 남겨 다음엔 인터넷 없이도 그린다.

    이 앱은 외부 리소스를 하나도 안 쓰도록 만들어져 있다(ui.html 에 CDN 한 줄 없다).
    지도만 예외로 두되, 브라우저가 밖으로 나가는 게 아니라 **서버가 받아 캐시**한다 —
    차 안에서 테더링이 끊겨도 한 번 지나간 구간은 계속 보인다.
    OSM 타일 서버는 User-Agent 를 요구하고 과한 요청을 막는다. 캐시가 그 방어이기도 하다.
    """
    if not (0 <= z <= 19 and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
        raise ValueError(f"타일 범위 밖: {z}/{x}/{y}")
    p = TILE_DIR / str(z) / str(x) / f"{y}.png"
    if p.exists():
        return p.read_bytes()
    req = urllib.request.Request(
        TILE_URL.format(z=z, x=x, y=y),
        headers={"User-Agent": NET_UA})
    with urllib.request.urlopen(req, timeout=5) as resp:
        body = resp.read()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    return body


def _avfoundation_cameras() -> list[dict]:
    """OpenCV 가 장치를 여는 그 배열을 Swift 로 물어본다 — 이름은 시스템 것 그대로, 순서는 OpenCV 와 같게.

    OpenCV(cap_avfoundation_mac.mm)는 devicesWithMediaType: 목록을 **uniqueID 순으로 정렬**해서 N번째를 연다.
    Swift 도 같은 정렬을 한다 — 빼먹으면 맥북 카메라에 "Insta360" 이 붙는다(2026-09-11 실측, 네 대를 번호로
    열어 찍은 프레임으로 확인). ffmpeg 의 -list_devices 는 다른 API 라 순서가 어긋난다. Swift 가 없거나
    실패하면 빈 목록을 돌려주고 호출한 쪽이 ffmpeg 로 물러난다. 조회에 약 0.9초.
    """
    script = HERE / "list_cameras.swift"
    if not script.exists():
        return []
    exe = HERE / "list_cameras"      # swiftc 로 한 번 빌드해 둔다 — 스크립트 인터프리터는 앱 번들에서 띄운 환경에서 실패한 적이 있다(9/12)
    try:
        if not exe.exists() or exe.stat().st_mtime < script.stat().st_mtime:
            # arch -arm64: 앱 번들에서 띄운 프로세스는 자식을 x86_64 로 띄워 arm64 전용 xcrun 을 못 읽었다(9/12 실측)
            r = subprocess.run(["/usr/bin/arch", "-arm64", "/usr/bin/swiftc", "-O", str(script), "-o", str(exe)],
                               capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                print(f"카메라 목록: swiftc 빌드 실패(rc={r.returncode}) — {r.stderr.strip()[-400:]}", flush=True)
        cmd = [str(exe)] if exe.exists() else ["/usr/bin/arch", "-arm64", "/usr/bin/swift", str(script)]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            print(f"카메라 목록: {cmd[0]} 실패(rc={out.returncode}) — {out.stderr.strip()[-400:]}", flush=True)
    except Exception as exc:  # noqa: BLE001 — swift 가 없거나 죽으면 ffmpeg 로
        print(f"카메라 목록: AVFoundation 조회 실패 — {type(exc).__name__}: {exc}", flush=True)
        return []
    cams = []
    for line in out.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip().isdigit():
            cams.append({"index": int(parts[0]), "name": parts[1].strip(), "kind": "camera",
                         "uid": parts[2].strip() if len(parts) > 2 else ""})
    if not cams:
        print("카메라 목록: AVFoundation 조회가 비었다 — ffmpeg 목록으로 물러난다(번호가 실제와 어긋날 수 있다)", flush=True)
    return cams


_ffmpeg_cache: dict = {"out": None}


def _ffmpeg_devices(force: bool = False) -> str:
    """ffmpeg 의 장치 목록. **10초쯤 걸린다**(카메라를 하나하나 건드린다) — 화면 캡처 항목을
    얻는 데만 쓰므로 한 번만 부르고 캐시한다. 「새로고침」 을 누르면 다시 받는다."""
    if _ffmpeg_cache["out"] is None or force:
        try:
            _ffmpeg_cache["out"] = subprocess.run(
                ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                capture_output=True, text=True, timeout=30).stderr
        except Exception:  # noqa: BLE001
            _ffmpeg_cache["out"] = ""
    return _ffmpeg_cache["out"]


def list_cameras(refresh: bool = False) -> list[dict]:
    """카메라·화면 목록. 이름은 시스템이 주는 그대로 쓴다(가공하지 않는다).

    카메라는 AVFoundation(OpenCV 와 같은 API, 같은 uniqueID 정렬)에서, 화면 캡처 항목은 거기 없으므로 ffmpeg 목록에서 가져온다.
    같은 API·같은 정렬이라 번호가 그 장치다(2026-09-11 네 대 실측). ffmpeg 목록으로 물러났을 때만 번호가 어긋날 수 있고,
    그래서 화면이 좌전·전방·우전 영상을 나란히 띄운다 — 보고 고르면 어느 경우든 확인된다.
    """
    video = _ffmpeg_devices(refresh).split("audio devices")[0]
    cams = _avfoundation_cameras()
    fallback = not cams
    cv_index = 0
    for m in re.finditer(r"\] \[(\d+)\] (.+)$", video, re.M):
        name = m.group(2).strip()
        low = name.lower()
        if low.startswith("capture screen"):
            cams.append({"index": int(m.group(1)), "name": name, "kind": "screen"})
        elif fallback and "desk view" not in low:
            # AVFoundation 조회가 안 될 때만: ffmpeg 목록에서 Desk View 를 빼고 번호를 매긴다
            cams.append({"index": cv_index, "name": name, "kind": "camera", "ffmpeg_index": int(m.group(1))})
            cv_index += 1
    _last_cams[:] = cams
    return cams


_last_cams: list = []     # 마지막 목록 — 번호로 uid·이름을 찾을 때 (다시 조회하면 0.9초)


def camera_info(index) -> dict:
    """번호 → 목록 항목(uid·이름). 마지막 목록에 없으면 다시 조회한다."""
    for c in _last_cams or list_cameras():
        if c.get("kind") == "camera" and str(c["index"]) == str(index):
            return c
    return {}


def remember_camera(view: str, source) -> None:
    """설정에 이 뷰(front·left·right)의 카메라를 uid·이름으로 남긴다 — 다음 실행 때 번호가 바뀌어도 같은 장치를 연다."""
    if source is None or getattr(source, "kind", "") != "camera":
        save_settings(**{view: None})
        return
    c = camera_info(source.arg)
    save_settings(**{view: {"uid": c.get("uid", ""), "name": source.name}})


def saved_camera_spec(view: str) -> str:
    """설정에 남긴 카메라가 지금 목록에 있으면 'camera:N', 없으면 ''. uid 로 먼저, 없으면 이름으로."""
    saved = load_settings().get(view)
    if not saved:
        return ""
    cams = [c for c in list_cameras() if c.get("kind") == "camera"]
    for key in ("uid", "name"):
        want = saved.get(key)
        if want:
            for c in cams:
                if c.get(key) == want:
                    return f"camera:{c['index']}"
    return ""


def restore_aux(state: "State") -> None:
    """설정에 남긴 좌전·우전 카메라를 다시 연다(3대 모드일 때). 실패는 화면 오류로만 남긴다."""
    if state.cams != 3:
        return
    for view in ("left", "right"):
        spec = saved_camera_spec(view)
        if not spec or spec == state.source.spec:
            continue
        try:
            state.set_aux(view, spec)
        except Exception as exc:  # noqa: BLE001
            with state.lock:
                state.plan["error"] = f"{view}: {exc}"


def resolve_source(spec: str) -> tuple[str, str]:
    """'camera:auto' 를 실제 번호로. 아이폰(연속성 카메라)이 있으면 그것, 아니면 0번. (spec, 이름) 을 돌려준다."""
    kind, _, arg = spec.partition(":")
    cams = list_cameras() if kind == "camera" else []
    if kind == "camera" and arg == "auto":
        iphone = [c for c in cams if c["kind"] == "camera" and "iphone" in c["name"].lower()]
        pick = iphone[0] if iphone else next((c for c in cams if c["kind"] == "camera"), {"index": 0, "name": "camera 0"})
        return f"camera:{pick['index']}", pick["name"]
    if kind == "camera":
        name = next((c["name"] for c in cams if str(c["index"]) == arg), f"camera {arg}")
        return spec, name
    return spec, spec


# ----------------------------------------------------------------------------- 입력원
class Source:
    """카메라·동영상·화면 중 하나에서 프레임을 계속 읽어 '가장 최근 프레임' 하나만 들고 있는다."""

    def __init__(self, spec: str, start: float = 0.0, width: int = 1280, cap=None, name: str = ""):
        self.spec = spec
        self.name = name or spec
        self.kind, _, self.arg = spec.partition(":")
        self.start = start
        self.width = width
        self.cap = cap             # 카메라는 호출한 쪽이 메인 스레드에서 미리 열어 줄 수 있다 (권한 창은 메인 스레드에서만 뜬다)
        self.speed_pair = None     # 속도 추정기가 가져갈 (이전, 현재) 프레임 짝
        self.dewarp = None         # Dewarper | None — 켜져 있으면 모든 소비자(탑뷰·계획·속도·화면)가 펴진 프레임을 본다
        # 가상 3대 리그를 쓰면 **펴기 전 원본**이 필요하다 — 90° 로 편 그림에서 또 틀면 담기는 각도가
        # 그만큼 줄고(100°→90°) 두 번 리샘플된다. 리그를 끄면 담지 않는다(프레임 4장 ≈ 11MB).
        self.keep_raw = False
        self.frame = None          # BGR ndarray
        # 경로 계획은 0.5초 간격 4장(t-1.5s ~ t-0s)을 요구한다. 30fps 를 다 들고 있으면 메모리가 아까워
        # 0.5초마다 한 장씩만 남긴다 (4장 ≈ 11MB).
        self.history: deque = deque(maxlen=4)
        self.last_kept = 0.0
        # Alpamayo 플래너는 같은 4장이라도 **0.1초 간격(0.4초 창)** 을 본다 — 위의 1.5초 창을 그대로
        # 주면 학습 때와 다른 입력이 된다. 엔진을 고를 때만 쓰이지만, 고른 뒤에 채우기 시작하면
        # 첫 계획이 늦어지므로 늘 같이 담는다 (4장 ≈ 11MB).
        self.dense: deque = deque(maxlen=4)
        self.last_kept_dense = 0.0
        # 속도 추정용 기준 프레임. 30fps 인접 프레임은 이동이 0.2 m 남짓이라 픽셀 변위가 작다 —
        # 0.15초쯤 벌어진 짝이 광류에 알맞다.
        self.speed_ref = None
        self.frame_id = 0
        self.frame_time = 0.0
        self.fps_measured = 0.0
        self.error = ""
        self.frozen_since = 0.0    # 같은 그림이 계속 오기 시작한 시각 — 연속성 카메라가 일시정지되면 카운터는 돌고 그림만 멈춘다
        self._sig, self._sig_t = None, 0.0
        # 원본 녹화(RawRecorder) — 녹화기가 0.5초마다 「너는 front/left/right」 라고 붙여 준다.
        # 여기서는 받은 프레임을 넘겨주기만 한다(인코딩·쓰기는 녹화기의 별도 스레드).
        self.recorder = None
        self.rec_view = ""
        self.lock = threading.Lock()
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _publish(self, frame):
        h, w = frame.shape[:2]
        if w > self.width:
            frame = cv2.resize(frame, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
        dewarp = self.dewarp                  # 다른 스레드가 바꿔 끼울 수 있으니 한 번만 읽는다
        raw = frame if (self.keep_raw and dewarp is not None) else None
        if dewarp is not None:
            frame = dewarp(frame)
        now = time.time()
        with self.lock:
            self.frame = frame
            self.frame_id += 1
            self.frame_time = now
            if now - self._sig_t >= 0.5:      # 0.5초마다 축소 샘플을 비교 — 진짜 카메라는 센서 노이즈로 늘 다르다
                sig = zlib.crc32(frame[::32, ::32].tobytes())
                self.frozen_since = (self.frozen_since or self._sig_t) if sig == self._sig else 0.0
                self._sig, self._sig_t = sig, now
            if now - self.last_kept >= 0.5:
                self.history.append((frame, raw, now))
                self.last_kept = now
            if now - self.last_kept_dense >= 0.1:
                self.dense.append((frame, raw, now))
                self.last_kept_dense = now
            if self.speed_ref is None or now - self.speed_ref[1] >= 0.15:
                self.speed_pair = (self.speed_ref, (frame, now)) if self.speed_ref else None
                self.speed_ref = (frame, now)
        # 원본 녹화: **여기 프레임이 모델(답변·탑뷰·계획)이 받는 바로 그 프레임**이다 — 폭 축소(--width) ·
        # 어안 펴기(켜져 있으면)까지 거쳤고, 상자·경로 리본은 아직 안 그려졌다(그건 작업자가 cam_jpg 에 따로 그린다).
        # 소스가 새 프레임을 줄 때만 불리므로 같은 그림을 두 번 저장하지 않는다. now = 앱이 프레임을 받은 시각.
        rec = self.recorder
        if rec is not None:
            rec.offer(self.rec_view, frame, now, dewarp)

    def _run(self):
        try:
            if self.kind == "camera":
                self._run_capture(self.cap or cv2.VideoCapture(int(self.arg), cv2.CAP_AVFOUNDATION), realtime=False)
            elif self.kind == "file":
                self._run_capture(cv2.VideoCapture(self.arg), realtime=True)
            elif self.kind == "screen":
                self._run_screen(self.arg)
            else:
                self.error = f"알 수 없는 입력원: {self.spec}"
        except Exception as exc:  # noqa: BLE001 — 입력원 오류는 화면에 띄우는 게 목적
            self.error = f"{type(exc).__name__}: {exc}"

    def _run_capture(self, cap, realtime: bool):
        if not cap.isOpened():
            self.error = ("카메라를 열 수 없다 — 이 앱을 실행한 프로그램(터미널·Claude 등)에 macOS 카메라 권한이 있어야 한다: "
                          "시스템 설정 → 개인정보 보호 및 보안 → 카메라. 아이폰이면 잠금 해제·근처에 있어야 한다"
                          if self.kind == "camera" else f"파일을 열 수 없다: {self.arg}")
            return
        if self.kind == "camera":
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if realtime and self.start > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start * 1000)
        n, t0 = 0, time.time()
        wall0, pos0 = time.time(), cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if realtime else 0
        try:
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if realtime:  # 파일 끝 → 처음부터
                        cap.set(cv2.CAP_PROP_POS_MSEC, self.start * 1000)
                        wall0, pos0 = time.time(), self.start
                        continue
                    self.error = "프레임을 못 읽는다 (장치가 끊겼나? 아이폰이면 잠겼거나 멀어졌을 수 있다)"
                    return
                self._publish(frame)
                n += 1
                if time.time() - t0 >= 2:
                    self.fps_measured, n, t0 = n / (time.time() - t0), 0, time.time()
                if realtime:  # 동영상은 실제 시간 흐름대로 (라이브 흉내)
                    ahead = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - pos0) - (time.time() - wall0)
                    if ahead > 0:
                        time.sleep(min(ahead, 1 / fps))
        finally:
            cap.release()          # 카메라 표시등이 꺼지는 지점

    def _run_screen(self, index: str):
        # ffmpeg 가 화면을 MJPEG 스트림으로 뿜고, 우리는 JPEG 경계(FFD8…FFD9)로 잘라 읽는다
        cmd = ["ffmpeg", "-v", "error", "-f", "avfoundation", "-framerate", "5", "-capture_cursor", "0",
               "-i", f"{index}:", "-vf", f"scale={self.width}:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "5", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        buf = b""
        n, t0 = 0, time.time()
        import numpy as np
        try:
            while not self.stop.is_set():
                chunk = proc.stdout.read(65536)
                if not chunk:
                    self.error = "화면 캡처 실패 — 화면 기록 권한(시스템 설정 → 개인정보 보호 → 화면 기록)을 확인: " + proc.stderr.read().decode(errors="replace")[:200]
                    return
                buf += chunk
                while True:
                    s, e = buf.find(b"\xff\xd8"), buf.find(b"\xff\xd9")
                    if s < 0 or e < 0 or e < s:
                        break
                    jpg, buf = buf[s:e + 2], buf[e + 2:]
                    frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        self._publish(frame)
                        n += 1
                if time.time() - t0 >= 2:
                    self.fps_measured, n, t0 = n / (time.time() - t0), 0, time.time()
        finally:
            proc.terminate()

    def frozen_s(self) -> float:
        """같은 그림이 몇 초째인가 (0 이면 살아 있는 영상)."""
        return round(time.time() - self.frozen_since, 1) if self.frozen_since else 0.0

    def latest(self):
        with self.lock:
            return self.frame, self.frame_id, self.frame_time

    @staticmethod
    def _four(buf: list, raw: bool):
        """(프레임 4장, 기준 시각). raw=True 인데 원본을 안 담았으면 (None, 0.0)."""
        if not buf:
            return None, 0.0
        while len(buf) < 4:
            buf.insert(0, buf[0])
        picked = [b[1] if raw else b[0] for b in buf]
        if any(f is None for f in picked):
            return None, 0.0
        return picked, buf[-1][2]

    def recent_four(self, raw: bool = False):
        """오래된 것부터 4장. 아직 1.5초가 안 찼으면 가장 오래된 것으로 앞을 채운다(학습 때의 history_padding 과 같은 처리)."""
        with self.lock:
            buf = list(self.history)
        return self._four(buf, raw)

    def recent_four_dense(self, raw: bool = False):
        """0.1초 간격 4장(0.4초 창). Alpamayo 플래너가 학습 때 본 간격이다."""
        with self.lock:
            buf = list(self.dense)
        return self._four(buf, raw)


def probe_camera(index: int, seconds: float = 3.0) -> dict:
    """지금 쓰는 입력은 그대로 두고 다른 카메라를 잠깐 열어본다.

    카메라 두 대를 동시에 잡을 수 있는지 보는 진단이다(경로 계획의 좌전·우전 뷰를 채우려면 그게 전제).
    권한은 이 프로세스를 띄운 앱 번들에 붙어 있으므로, 터미널에서 직접 띄운 앱으로는 못 연다.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return {"ok": False, "index": index, "error": "열리지 않았다 — 카메라 권한이 없거나 다른 앱이 독점 중이거나 장치가 없다"}
    try:
        frames, shape, bright, last, first_at = 0, None, 0.0, None, None
        t0 = time.time()
        while time.time() - t0 < seconds:
            ok, f = cap.read()
            if ok:
                frames += 1
                shape = [int(f.shape[1]), int(f.shape[0])]
                bright = float(f.mean())
                last = f
                if first_at is None:
                    first_at = time.time() - t0     # 연속성 카메라는 붙는 데 2~3초, 내장은 즉시 — 이름표보다 이게 낫다
            elif frames == 0:
                time.sleep(0.1)            # 연속성 카메라는 붙는 데 2~3초 걸린다
        dt = time.time() - t0
        # 이름표는 믿을 게 못 된다(ffmpeg 목록 순서와 OpenCV 가 여는 번호가 어긋난 적이 있다) —
        # 마지막 프레임을 함께 돌려줘서 어느 카메라인지 눈으로 가린다.
        jpg = ""
        if last is not None:
            small = cv2.resize(last, (480, int(last.shape[0] * 480 / last.shape[1])), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok_enc:
                jpg = base64.b64encode(buf.tobytes()).decode()
        return {"ok": frames > 0, "index": index, "frames": frames, "fps": round(frames / dt, 1),
                "size": shape, "brightness": round(bright, 1), "jpg_b64": jpg,
                "first_frame_s": None if first_at is None else round(first_at, 2),
                "guess": "" if first_at is None else ("연속성(아이폰·아이패드)" if first_at > 0.8 else "내장 또는 USB"),
                "error": "" if frames else "열리긴 했는데 프레임이 오지 않았다"}
    finally:
        cap.release()


def open_source(spec: str, start: float, width: int, main_thread: bool) -> Source:
    """입력원을 만든다. 카메라는 메인 스레드에서 미리 열어 첫 실행 때 권한 창이 뜨게 한다."""
    spec, name = resolve_source(spec)
    cap = None
    if spec.startswith("camera:") and main_thread:
        print(f"카메라 여는 중: {name} — 권한 창이 뜨면 '허용'…", flush=True)
        cap = cv2.VideoCapture(int(spec.split(":", 1)[1]), cv2.CAP_AVFOUNDATION)
        print("카메라 열림" if cap.isOpened() else "카메라를 못 열었다 — 권한을 확인한 뒤 다시 실행", flush=True)
    return Source(spec, start=start, width=width, cap=cap, name=name)


# ----------------------------------------------------------------------------- 원본 녹화
# 왜: run 폴더의 cam_N.jpg 는 작업자가 3D 상자·경로 리본을 **그려 넣은** 그림이라 모델 입력으로 다시 못 쓴다
# (2026-12-03, Alpamayo 2 Edge 표본을 실차 기록으로 만들려다 막힘). 그래서 아무것도 안 그린 프레임을
# 10 Hz 로, 실제 받은 시각과 함께 raw/ 에 따로 남긴다. 기존 저장물(cam_N·plan·bev·track)은 그대로다.
RAW_HZ = 10.0
RAW_TOL_S = 0.02          # 카메라 프레임이 0.1초 눈금에 딱 안 떨어진다 — 25~60fps 의 반 프레임쯤 일찍 와도 받는다
RAW_JPEG_Q = 90           # 2026-12-03 실측으로 정함 — HANDOFF 「원본 녹화」 절의 분당 MB
RAW_QUEUE = 30            # 1280×720 BGR 한 장 2.7 MB → 30장 ≈ 83 MB. 넘치면 버리고 센다(조용히 밀리지 않게)
RAW_MIN_FREE_GB = 20.0    # 디스크 여유가 이 아래면 프레임 저장을 자동으로 멈춘다


class RawRecorder:
    """원본 프레임 · RaceBox 표본 · 경로 안내 상태를 run 폴더의 raw/ 에 남긴다.

    raw/front/000001.jpg …   (left/ right/ — 3대면 카메라별 폴더)
    raw/frames.jsonl          한 줄 = 한 장: {"t": 받은 시각(epoch 초), "cam", "file", "seq", "w", "h", "stage", "dewarp"}
    raw/racebox.jsonl         브리지가 미는 위치 표본 한 줄씩(앱이 받은 시각 t) + 연결 상태가 바뀔 때 event 줄
    raw/route.jsonl           경로 안내 상태: 위치가 올 때마다(src=pos) + 1초마다(src=tick). 경로가 없으면 on=false
    raw/events.jsonl          녹화 시작(앱 시작 포함)·끔·켬·디스크 부족 자동 멈춤

    **어느 단계의 프레임인가**: `Source._publish` 에서 폭 축소(--width, 기본 1280) → 어안 펴기(켜져 있으면) 뒤,
    history/dense 버퍼에 들어가는 **그 프레임**이다. 즉 답변·탑뷰·Qwen 계획·Alpamayo 계획이 받는 것과 같다.
    예외: 「한 대를 가상 3대로」(리그)를 켜면 계획은 펴기 **전** 원본을 리그로 다시 렌더해 쓴다 — 그 그림은 안 남긴다.
    stage 칸: "resized"(펴기 없음) | "dewarp"(펴기 뒤, dewarp 칸에 [원본 화각, 펴진 화각]).

    디스크 쓰기(JPEG 인코딩 포함)는 전부 이 클래스의 쓰기 스레드가 한다. 카메라 스레드는 큐에 넣기만 하고,
    큐가 차 있으면 그 프레임을 버리고 dropped 를 센다 — 계획·탑뷰 쪽을 기다리게 하지 않는다.
    """

    def __init__(self, state: "State"):
        self.state = state
        self.dir = state.run_dir / "raw"
        self.enabled = True              # 화면의 「원본 녹화」 — 기본 켬. settings.json 에 안 남긴다(다음 실행도 켬으로 시작)
        self.halted = ""                 # 디스크 부족 등으로 프레임 저장을 스스로 멈춘 이유(사용자가 다시 켜면 지운다)
        self.error = ""
        self.q: queue.Queue = queue.Queue(maxsize=RAW_QUEUE)
        self.lines: queue.Queue = queue.Queue(maxsize=50000)
        self.lock = threading.Lock()
        self.saved: dict = {}            # cam → 저장한 장 수
        self.dropped: dict = {}          # cam → 큐가 차서 버린 장 수
        self.seq: dict = {}
        self.due: dict = {}              # cam → 다음 저장 눈금(받은 시각 기준)
        self.bytes = 0
        self.frame_bytes = 0
        self.active_s = 0.0              # 프레임 저장이 실제로 돈 시간 — 분당 MB 의 분모
        self.free_gb = None
        self._files: dict = {}
        self._made: set = set()
        self._rb_state = None
        threading.Thread(target=self._writer, daemon=True, name="raw-writer").start()
        threading.Thread(target=self._house, daemon=True, name="raw-house").start()
        self.line("events.jsonl", {"t": round(time.time(), 3), "event": "recording_on", "by": "app_start",
                                   "jpeg_q": RAW_JPEG_Q, "hz": RAW_HZ})

    # -- 카메라 스레드에서 (가볍게) -------------------------------------------------------------
    def frames_on(self) -> bool:
        return self.enabled and not self.halted

    def offer(self, view: str, frame, t: float, dewarp) -> None:
        if not view or not self.frames_on():
            return
        due = self.due.get(view, 0.0)
        if t < due - RAW_TOL_S:
            return
        # 다음 눈금: 밀리지 않았으면 0.1초 뒤 눈금, 크게 밀렸으면(소스가 느림·멈췄다 옴) 지금부터 다시
        self.due[view] = due + 1 / RAW_HZ if t - due < 1 / RAW_HZ else t + 1 / RAW_HZ
        stage = ("dewarp", [dewarp.raw_fov, dewarp.out_fov]) if dewarp is not None else ("resized", None)
        try:
            self.q.put_nowait((view, frame, t, stage))
        except queue.Full:
            with self.lock:
                self.dropped[view] = self.dropped.get(view, 0) + 1

    # -- 아무 스레드에서 (줄 기록은 큐로만) -------------------------------------------------------
    def line(self, fname: str, obj: dict) -> None:
        if not self.enabled:
            return
        # 디스크 부족으로 프레임 저장이 멈췄으면 글 기록(racebox · route)도 멈춘다 — 멈춘 사실을 적는 events 만 통과
        if self.halted and fname != "events.jsonl":
            return
        try:
            self.lines.put_nowait((fname, obj))
        except queue.Full:
            with self.lock:
                self.dropped["lines"] = self.dropped.get("lines", 0) + 1

    def racebox_sample(self, data: dict, t: float) -> None:
        """브리지가 /api/plan 으로 민 위치 표본 그대로(앱 속도 모드와 무관). 브리지는 RaceBox 25 Hz 중 최신 것을
        --rate(기본 10 Hz)로 민다 — 앱이 받는 원본 주기는 그 10 Hz 다. itow 는 RaceBox GNSS 시각(주 안의 ms)."""
        rec = {"t": round(t, 3)}
        for k in ("lat", "lon", "speed", "heading", "h_acc", "num_sv", "itow"):
            if data.get(k) is not None:
                rec[k] = data[k]
        self.line("racebox.jsonl", rec)

    def route_line(self, src: str) -> None:
        """경로 안내 상태 한 줄. **state.lock 을 쥔 채로** 부른다(advance_route · 집안일 스레드)."""
        st = self.state
        r = st.route
        rec = {"t": round(time.time(), 3), "src": src, "plan_nav": st.plan["nav"]}
        if r["on"] and r["steps"]:
            rec.update(on=True, mod=r["next_mod"], nav=nav_from_modifier(r["next_mod"] or ""),
                       next_dist=r["next_dist"], next_text=r["next_text"], step_i=r["step_i"],
                       remain_m=r["remain_m"], arrived=r["arrived"], auto_nav=r["auto_nav"],
                       pos_t=round(st.plan_pos_t, 3) if st.plan_pos_t else None)
        else:
            rec.update(on=False, note="경로 없음")
        self.line("route.jsonl", rec)

    def set_enabled(self, on: bool) -> None:
        on = bool(on)
        if not on:
            self.line("events.jsonl", {"t": round(time.time(), 3), "event": "recording_off", "by": "user"})
        self.enabled = on
        if on:
            self.halted = ""             # 사용자가 다시 켰다 — 디스크를 바로 다시 본다
            self.line("events.jsonl", {"t": round(time.time(), 3), "event": "recording_on", "by": "user"})
            self._check_disk()
        self.due.clear()

    def drain(self, timeout: float = 2.0) -> None:
        """종료 직전에 — 큐에 남은 그림·줄을 쓰기 스레드가 마저 쓰게 잠깐 기다린다(os._exit 는 안 기다려 준다)."""
        self.line("events.jsonl", {"t": round(time.time(), 3), "event": "app_quit"})
        end = time.time() + timeout
        while time.time() < end and (not self.q.empty() or not self.lines.empty()):
            time.sleep(0.05)
        time.sleep(0.25)            # 마지막 한 장의 쓰기·flush 가 끝날 틈

    def status(self) -> dict:
        with self.lock:
            mb = self.frame_bytes / 1e6
            return {"enabled": self.enabled, "halted": self.halted, "error": self.error,
                    "recording": self.frames_on(), "dir": str(self.dir),
                    "bytes": self.bytes, "saved": dict(self.saved), "dropped": dict(self.dropped),
                    "dropped_total": sum(v for k, v in self.dropped.items() if k != "lines"),
                    "queue": self.q.qsize(), "free_gb": self.free_gb, "jpeg_q": RAW_JPEG_Q, "hz": RAW_HZ,
                    "mb_per_min": round(mb / (self.active_s / 60), 1) if self.active_s > 5 else None}

    # -- 쓰기 스레드 -------------------------------------------------------------------------
    def _fh(self, fname: str):
        fh = self._files.get(fname)
        if fh is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            fh = self._files[fname] = open(self.dir / fname, "a")
        return fh

    def _flush_lines(self) -> None:
        touched = set()
        while True:
            try:
                fname, obj = self.lines.get_nowait()
            except queue.Empty:
                break
            s = json.dumps(obj, ensure_ascii=False) + "\n"
            self._fh(fname).write(s)
            touched.add(fname)
            with self.lock:
                self.bytes += len(s.encode())
        for f in touched:
            self._files[f].flush()

    def _writer(self):
        while True:
            try:
                item = self.q.get(timeout=0.2)
            except queue.Empty:
                item = None
            try:
                if item is not None:
                    view, frame, t, (stage, dw) = item
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, RAW_JPEG_Q])
                    if ok:
                        n = self.seq[view] = self.seq.get(view, 0) + 1
                        if view not in self._made:
                            (self.dir / view).mkdir(parents=True, exist_ok=True)
                            self._made.add(view)
                        name = f"{view}/{n:06d}.jpg"
                        data = buf.tobytes()
                        (self.dir / name).write_bytes(data)
                        with self.lock:
                            self.saved[view] = self.saved.get(view, 0) + 1
                            self.bytes += len(data)
                            self.frame_bytes += len(data)
                        h, w = frame.shape[:2]
                        try:          # self.line 을 안 쓴다 — 방금 끈 뒤에도 이미 쓴 그림의 줄은 남아야 한다
                            self.lines.put_nowait(("frames.jsonl", {"t": round(t, 4), "cam": view, "file": name, "seq": n,
                                                                    "w": w, "h": h, "stage": stage, "dewarp": dw}))
                        except queue.Full:
                            with self.lock:
                                self.dropped["lines"] = self.dropped.get("lines", 0) + 1
                self._flush_lines()
            except OSError as exc:
                # 디스크가 찼거나 폴더가 사라졌다 — 프레임 저장을 멈추고 이유를 화면에 남긴다
                self.halted = f"쓰기 실패로 멈춤: {exc}"[:200]
                self.error = self.halted
                print(f"원본 녹화 — {self.halted}", flush=True)
                time.sleep(1)

    # -- 집안일 스레드 (0.5초) -------------------------------------------------------------------
    def _check_disk(self) -> None:
        try:
            free = shutil.disk_usage(self.state.run_dir).free / 1e9
        except OSError:
            return
        self.free_gb = round(free, 1)
        if self.enabled and not self.halted and free < RAW_MIN_FREE_GB:
            self.halted = f"디스크 여유 {free:.1f} GB — {RAW_MIN_FREE_GB:.0f} GB 아래라 자동으로 멈춤"
            print(f"원본 녹화 — {self.halted}", flush=True)
            self.line("events.jsonl", {"t": round(time.time(), 3), "event": "frames_halted", "why": self.halted})

    def _house(self):
        last_disk = last_route = 0.0
        last_t = time.time()
        while not self.state.quitting:
            time.sleep(0.5)
            st = self.state
            now = time.time()
            if self.frames_on() and st.running:
                with self.lock:
                    self.active_s += now - last_t
            last_t = now
            # 카메라를 바꾸거나 다시 열면 새 Source 가 생긴다 — 누가 어느 뷰인지 매번 다시 붙인다
            for view, src in [("front", st.source)] + list(st.aux.items()):
                if src is not None and (src.recorder is not self or src.rec_view != view):
                    src.rec_view, src.recorder = view, self
            if now - last_disk >= 2.0:
                last_disk = now
                self._check_disk()
            if not self.enabled:
                continue
            with st.lock:
                link = bool(st.plan_link_t and now - st.plan_link_t < BRIDGE_STALE_S)
                fix = link and bool(st.plan["gps_fix"])
                if now - last_route >= 1.0:
                    last_route = now
                    self.route_line("tick")
            # RaceBox 가 붙었는지 — 바뀔 때만 한 줄(처음 한 줄 포함). 안 붙은 주행이면 「no_link」 한 줄이 남는다
            rb = ("disabled" if not st.args.racebox else "fix" if fix else "link_no_fix" if link else "no_link")
            if rb != self._rb_state:
                self._rb_state = rb
                self.line("racebox.jsonl", {"t": round(now, 3), "event": rb,
                                            "note": {"disabled": "--no-racebox 로 띄워 브리지를 안 쓴다",
                                                     "fix": "브리지 연결 · 위성 잡음",
                                                     "link_no_fix": "브리지는 붙었는데 위성을 못 잡음",
                                                     "no_link": "RaceBox 브리지 소식 없음(10초 넘게)"}[rb]})
                print(f"원본 녹화 — RaceBox 상태: {rb}", flush=True)


# ----------------------------------------------------------------------------- 상태
class State:
    def __init__(self, args, source: Source):
        self.lock = threading.Lock()
        self.args = args
        self.source = source
        self.paused = False
        self.quitting = False      # 완전 종료 (프로세스 끝)
        self.running = True        # 정지/다시 시작 — False 면 카메라·모델·작업자를 내리고 웹 서버만 남는다
        self.last_spec = source.spec
        saved = load_settings()
        self.cams = 3 if saved.get("cams") == 3 else 1     # 카메라 1대 / 3대 — 3대일 때만 좌전·우전이 있다. 화면의 스위치
        self.lang = saved.get("lang", args.lang) if saved.get("lang") in QUESTIONS else args.lang
        self.question = args.question or QUESTIONS[self.lang]
        # 답변 모델 정밀도: bf16(원본) ↔ 8bit(MLX 양자화, 정규화 가중치 복원본). 폴더가 없는 쪽은 화면에서 비활성.
        self.model_paths = {"bf16": str(args.model), "8bit": str(args.model_8bit)}
        for k, v in (saved.get("model_paths") or {}).items():   # 화면에서 지정한 폴더가 기본값을 이긴다 — 설치 위치는 사람마다 다르다
            if k in self.model_paths and v:
                self.model_paths[k] = str(v)
        avail = [k for k, v in self.model_paths.items() if Path(v).exists()]     # 있는 폴더만 후보 (순서: bf16 → 8bit)
        want = saved.get("model_variant", "bf16")
        self.model_variant = want if want in avail else (avail[0] if avail else "bf16")
        self.model_path = self.model_paths[self.model_variant]
        # 작업자(탑뷰·경로 계획) VLM 정밀도 — 화면의 스위치, settings.json 에 남긴다. 작업자를 띄울 때 --vlm 으로 넘긴다
        self.bev_vlm = saved.get("bev_vlm", args.bev_vlm) if args.bev_vlm != "torch" else "torch"
        self.bev_vlm_status = "ready"                  # ready | loading | error: 메시지
        self.bev_vlm_variants: dict = {}                # 작업자가 알려주는 {정밀도: 폴더 있음}
        self.max_tokens = args.max_tokens
        self.interval = args.interval
        self.model_status = "loading"
        self.answer = ""
        self.answer_id = 0
        self.analyzed_jpeg = b""
        self.analyzed_frame_id = 0
        self.latency = 0.0
        self.gen_s = 0.0
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.gen_tps = 0.0
        self.history = []          # 최근 답 20개
        self.cycles = 0
        self.error = ""
        self.run_dir = HERE / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.run_dir / "answers.jsonl", "a")
        # 3D 맵(BEV) — 별도 작업자 프로세스가 만든 탑뷰 PNG 와 요약
        self.bev = {"enabled": args.bev, "status": "off" if not args.bev else "starting", "id": 0, "frame_id": 0,
                    "latency": 0.0, "boxes": 0, "objects": {}, "occ_cells": 0, "error": "",
                    "view": "bev", "occ": True, "has_occ": False, "occ_img": False, "cams": ["front"],   # view: 화면이 보는 그림, occ: 점유 계산 켬
                    "fov": args.camera_fov, "height": args.camera_height, "forward": args.camera_forward, "thr": args.bev_thr,
                    "pitch": args.camera_pitch, "lens": "custom", "calib_from": "",   # lens: 프리셋 id, calib_from: saved|default|""
                    "dewarp": False, "raw_fov": DEFAULT_RAW_FOV,   # 어안 펴기(Dewarper) — 카메라 보정값과 함께 저장된다
                    # 좌전·우전은 화각·기울기·yaw 를 따로 준다(높이·전방거리는 같은 차라 전방 값을 쓴다).
                    # yaw 는 차 기준 좌우 회전, + 가 왼쪽 — 데모(nuplan)의 좌전·우전이 ±55° 다.
                    "aux_cal": {"left": {"fov": args.camera_fov, "pitch": args.camera_pitch, "yaw": 55.0},
                                "right": {"fov": args.camera_fov, "pitch": args.camera_pitch, "yaw": -55.0}}}
        # 경로 계획(Planning Expert). 카메라 한 대라 좌·우회전에서 크게 틀린다 — warn 을 화면에 띄운다.
        # 속도를 어디서 받는지는 다음 실행에도 남긴다 — RaceBox 를 달고 다니면 켤 때마다 다시
        # 고르는 게 일이고, 안 고른 채로 달리면 값이 들어오는데도 안 쓰인다.
        src0 = saved.get("speed_src", "manual")
        self.plan = {"enabled": False, "status": "off", "id": 0, "nav": 0, "speed": 0.0,
                     "speed_src": src0 if src0 in ("manual", "gps", "video") else "manual",
                     "speed_age": None, "interval": args.plan_interval, "samples": args.plan_samples,
                     "reasoning": "", "text": "", "distance": 0.0, "spread": 0.0, "latency": 0.0, "error": "",
                     "speed_n": 0, "speed_spread": 0.0, "real_views": ["front"],
                     # 어느 모델이 궤적을 그리나. qwen = 앱 기본(플래너 1.04B, 탑뷰 작업자에 얹혀 있다),
                     # alpamayo = NVIDIA Alpamayo 1.5 (10B, 별도 프로세스 24GB — 고를 때만 뜬다).
                     # 탑뷰·점유·지도는 어느 쪽을 고르든 Qwen-Drive 가 만든다.
                     # engine_need = 고른 엔진에 없는 모델 파일들. 있으면 engine_status 는 "missing" 이고 화면에 띠로 뜬다
                     "engine": args.planner_engine, "engine_status": "off", "engine_need": [],
                     # 자차 이력을 어디서 만들었나: racebox(지난 1.5초 실측) | straight(등속 직진 가정). note 는 화면 한 줄
                     "hist_src": "straight", "hist_note": "",
                     # 실제 위치 — RaceBox 브리지가 넣는다. 맥북에는 GNSS 칩이 없어 이 경로 말고는 채울 길이 없다.
                     "lat": None, "lon": None, "heading": None, "h_acc": None, "num_sv": 0,
                     # RaceBox 브리지의 상태 — 값이 안 올 때 브리지가 없는 것인지 위성을 못 잡은 것인지 화면이 구분한다
                     "gps_fix": False,
                     # 브리지가 1초마다 미는 상태 — 머리글 RaceBox 칸 (블루투스·수신 빈도·배터리)
                     "racebox": None}
        # 가상 3대 리그 — 넓은 렌즈 한 대에서 좌전·전방·우전을 만들어 **경로 계획에만** 넣는다.
        # 탑뷰(인식)는 건드리지 않는다: 세 장을 인식에 넣으면 ViT 를 세 번 돌아 3배 느려지는데,
        # 얻는 건 담기는 각도 90°→100° 뿐이다. 진짜 좌·우 카메라가 붙어 있으면 그쪽이 우선이다.
        rg = saved.get("rig") or {}
        self.rig = {"on": bool(rg.get("on", False)),
                    "yaw": float(rg.get("yaw", 20.0)),     # + 가 왼쪽 (앱 규약)
                    "fov": float(rg.get("fov", 60.0))}     # 가상 카메라 각각의 수평 화각
        # 좌전·우전 카메라(있으면). 경로 계획에만 쓴다 — 탑뷰(인식)와 답변은 전방 한 대로 돈다.
        self.aux: dict = {"left": None, "right": None}          # view → Source | None
        self.plan_traj = []        # 채택 궤적 [50, 3] — 화면 눈금용
        # 후보 궤적 전부 [샘플, 50, 3]. 인식을 끄면 탑뷰 작업자가 없어 화면이 직접 그린다 — 그 재료.
        # /api/state 에 싣지 않는다(0.5초마다 6 KB): 화면이 계획 번호가 바뀔 때만 /api/traj 로 받아간다.
        self.plan_cands: list = []
        self.plan_gps_t = 0.0
        self.plan_link_t = 0.0      # RaceBox 브리지에게서 마지막으로 소식을 들은 시각 (fix 없어도 온다)
        self.bridge_launch_t = 0.0  # 브리지 앱을 마지막으로 연 시각 — 화면의 「켜는 중…」과 감독의 재시도 간격
        self.plan_pos_t = 0.0       # 위치를 마지막으로 받은 시각 — 속도와 따로 센다(속도만 오는 경로가 있다)
        # RaceBox 위치 기록 (t, lat, lon, heading°|None, speed|None) — 경로 계획의 자차 이력(지난 1.5초) 재료.
        # 10 Hz 로 오니 400개 ≈ 40초. ego_history_from_track 이 읽는다.
        self.ego_track: deque = deque(maxlen=400)
        # 주소 내비 — 목적지까지의 경로와 「다음 회전」. 경로는 한 번 받아 두면 오프라인에서도 안내한다.
        self.route = {"on": False, "dest": None, "dest_name": "", "coords": [], "steps": [],
                      "step_i": 0, "next_dist": None, "next_text": "", "next_mod": "",
                      "remain_m": 0, "duration": 0, "distance": 0, "arrived": False,
                      "auto_nav": False, "error": ""}
        # 지나온 길 — 지도에 선으로 그린다. 5 m 넘게 움직였을 때만 한 점 남긴다(25 Hz 를 다 담으면 금방 수만 점).
        self.track: list = []
        self.bev_png = b""
        self.occ_png = b""         # 3D 점유(복셀) 그림 — 화면이 3D 점유 뷰일 때만 온다
        self.map_png = b""         # 지도 분할 그림 — 같은 프레임
        self.cam_jpg = b""         # 상자를 얹은 카메라 프레임 — 같은 프레임
        self.bev_proc = None
        self.alpamayo_proc = None   # Alpamayo 플래너 작업자 — 엔진으로 고를 때만 산다
        # GPU 순번 — 답변(mlx-vlm)과 탑뷰(PyTorch)가 같은 GPU 를 동시에 쓰면 둘 다 느려진다(탑뷰 지연 6~7초).
        # alternate 면 한 번에 하나만: 각자 혼자일 때 시간으로 끝나고, 프레임은 순번을 얻은 뒤 잡아 지연에 대기가 안 섞인다.
        self.gpu = TurnLock() if args.gpu_share == "alternate" else nullcontext()
        # 원본 녹화 — 맨 끝에 만든다(집안일 스레드가 위의 source·aux·route·plan 을 읽는다)
        self.raw = RawRecorder(self)

    def _rig_src_fov(self) -> float:
        """리그가 보는 원본의 수평 화각. 어안 펴기를 켜 뒀으면 **펴기 전** 원본 화각이다."""
        return float(self.bev["raw_fov"] if self.bev["dewarp"] else self.bev["fov"])

    def _rig_covers(self) -> bool:
        """세 뷰가 렌즈가 담는 각도 안에 들어오나 — 아니면 가장자리가 검게 남는다."""
        return self.rig["yaw"] + self.rig["fov"] / 2 <= self._rig_src_fov() / 2 + 1e-6

    def _fix(self) -> dict:
        """지금 위치 한 줄 — 로그에 박아 둔다. RaceBox 가 없으면 값이 전부 None 이다.

        **왜 로그에 위치가 필요한가**: 두 플래너를 견주는 방법이 「같은 길을 엔진 바꿔 두 번 달리고
        로그를 맞대기」다. 출발 시각도 속도도 다르니 타임스탬프로는 못 맞춘다 — 좌표로 맞춰야 한다.
        `age` 는 그 위치가 몇 초 전 것인지다(오래된 fix 를 지금 것으로 착각하지 않게).
        """
        return {"lat": self.plan["lat"], "lon": self.plan["lon"], "heading": self.plan["heading"],
                "h_acc": self.plan["h_acc"], "num_sv": self.plan["num_sv"],
                "age": round(time.time() - self.plan_pos_t, 1) if self.plan_pos_t else None}

    def _ego_trail(self) -> list:
        """지난 1.5초 자차 자취 [[x, y], …] — 궤적 전용 탑뷰의 점선. 없으면 빈 목록.

        계획이 쓰는 그 재료(`ego_history_from_track`)를 그대로 쓰되 **화면 주기로** 다시 만든다.
        계획은 2초에 한 번이라 거기 실어 보내면 점선이 뚝뚝 끊긴다. 400점 보간이라 값은 싸다.
        `self.lock` 을 쥔 채로 부른다 — `ego_track` 을 읽을 뿐 아무것도 바꾸지 않는다.
        """
        ego, _ = ego_history_from_track(list(self.ego_track))
        return [[round(x, 2), round(y, 2)] for x, y, _ in ego["history"]] if ego else []

    def snapshot(self):
        source = self.source
        _, live_id, live_time = source.latest()
        with self.lock:
            return {
                "model_status": self.model_status, "paused": self.paused, "quitting": self.quitting, "running": self.running,
                "model_variant": self.model_variant, "model_variants": {k: Path(v).exists() for k, v in self.model_paths.items()},
                "model_paths": dict(self.model_paths),
                "bev_vlm": self.bev_vlm, "bev_vlm_status": self.bev_vlm_status, "bev_vlm_variants": self.bev_vlm_variants,
                "lang": self.lang, "question": self.question,
                "max_tokens": self.max_tokens, "interval": self.interval, "answer": self.answer, "answer_id": self.answer_id,
                "analyzed_frame_id": self.analyzed_frame_id, "latency": round(self.latency, 2), "gen_s": round(self.gen_s, 2),
                "prompt_tokens": self.prompt_tokens, "generation_tokens": self.generation_tokens, "gen_tps": round(self.gen_tps, 1),
                "history": self.history[-20:], "cycles": self.cycles, "error": self.error or source.error,
                "source": source.spec, "source_name": source.name, "live_frame_id": live_id, "live_fps": round(source.fps_measured, 1), "live_frozen": source.frozen_s(),
                "live_age": round(time.time() - live_time, 1) if live_time else None, "run_dir": str(self.run_dir),
                "bev": dict(self.bev), "lens_presets": LENS_PRESETS, "cams": self.cams,
                "rig": dict(self.rig, src_fov=self._rig_src_fov(), covers=self._rig_covers()),
                "plan": dict(self.plan, ego_hist=self._ego_trail(),
                             speed_age=round(time.time() - self.plan_gps_t, 1) if self.plan_gps_t else None,
                             gps_link_age=round(time.time() - self.plan_link_t, 1) if self.plan_link_t else None,
                             bridge_launch_age=round(time.time() - self.bridge_launch_t, 1) if self.bridge_launch_t else None,
                             racebox_enabled=bool(self.args.racebox), racebox_app=BRIDGE_APP.is_dir()),
                "raw": self.raw.status(),
                "aux": {v: ({"spec": src.spec, "name": src.name, "fps": round(src.fps_measured, 1),
                             "frame_id": src.frame_id, "error": src.error, "frozen": src.frozen_s()}
                            if src else None) for v, src in self.aux.items()},
            }

    def set_aux(self, view: str, spec: str) -> str:
        """좌전·우전 카메라를 바꾸거나(spec) 끈다(빈 문자열). HTTP 스레드에서 호출."""
        if view not in self.aux:
            raise ValueError(f"모르는 뷰: {view}")
        old = self.aux[view]
        if not spec:
            self.aux[view] = None
            if old:
                old.stop.set()
            return ""
        if spec == self.source.spec:
            raise RuntimeError("전방 카메라와 같은 장치는 쓸 수 없다 — 한 장치는 한 뷰에만")
        for other, src in self.aux.items():
            if other != view and src and src.spec == spec:
                raise RuntimeError(f"이미 {other} 에 쓰고 있는 장치다")
        new = open_source(spec, self.args.start, self.args.width, main_thread=False)
        deadline = time.time() + 6                 # 아이폰·USB 웹캠은 붙는 데 2~3초
        while time.time() < deadline and new.frame is None and not new.error:
            time.sleep(0.1)
        if new.error or new.frame is None:
            new.stop.set()
            raise RuntimeError(new.error or "6초 안에 프레임이 오지 않았다")
        self.aux[view] = new
        if old:
            old.stop.set()
        return new.name

    def switch_source(self, spec: str) -> str:
        """카메라를 바꾼다 (HTTP 스레드에서 호출). 첫 카메라 권한은 시작 때 메인 스레드에서 이미 받았다고 본다."""
        old = self.source
        new = open_source(spec, self.args.start, self.args.width, main_thread=False)
        deadline = time.time() + 5   # 첫 프레임이나 오류가 올 때까지 잠깐 기다린다 (아이폰은 2~3초)
        while time.time() < deadline and new.frame is None and not new.error:
            time.sleep(0.1)
        if new.error or new.frame is None:
            new.stop.set()
            raise RuntimeError(new.error or "5초 안에 프레임이 오지 않았다 — 이전 카메라를 유지")
        for view, src in list(self.aux.items()):     # 새 전방과 겹치는 보조 카메라는 뗀다
            if src and src.spec == new.spec:
                src.stop.set()
                self.aux[view] = None
        self.source = new
        self.last_spec = new.spec
        old.stop.set()
        apply_camera_calib(self, new)      # 이 카메라의 저장값 또는 렌즈 기본값을 화각에
        return new.name


# ----------------------------------------------------------------------------- RaceBox 브리지 수명
# 브리지는 블루투스 권한(TCC) 때문에 `open` 으로 띄우는 별도 앱이다. 그래서 이 앱의 자식이 아니고(부모가
# launchd), 앱이 꺼져도 따라 죽지 않는다 — 2026-09-16 에 앱이 꺼진 뒤 7시간 동안 RaceBox 를 붙잡고 돌았다.
# 켜고 끄는 건 여기서 한다: 시작·다시 시작 → 연다 / 정지·종료 → 내린다 / 상태가 끊기면 → 다시 연다.
# 앱이 kill -9 로 죽어 이걸 못 하면 브리지 쪽이 앱 포트가 닫힌 것을 보고 30초 뒤 스스로 끝낸다.
# 환경변수는 시험용이다 — 가짜 브리지 앱으로 바꿔 끼워, 차에서 돌고 있는 진짜 브리지를 건드리지 않고 시험한다.
BRIDGE_APP = Path(os.environ.get("DTO_BRIDGE_APP", "/Applications/RaceBox Bridge.app"))   # make_bridge_app.sh 가 만든다
BRIDGE_SCRIPT = Path(os.environ.get("DTO_BRIDGE_SCRIPT", str(HERE / "racebox_bridge.py")))  # launcher 가 이 전체 경로로 실행한다
BRIDGE_STALE_S = 10.0     # 브리지 상태는 1초마다 온다 — 이만큼 끊기면 꺼졌거나 멈춘 것이다
BRIDGE_RETRY_S = 15.0     # 다시 띄운 뒤 이만큼은 기다린다. 또 실패하면 두 배씩, 최대 5분
_bridge_lock = threading.RLock()   # 정지·다시 시작·버튼·감독이 겹쳐도 띄우기와 내리기가 섞이지 않게


def bridge_pids() -> list[int]:
    """이 앱 옆의 racebox_bridge.py 를 돌리는 파이썬 프로세스. 전체 경로로 찾아서 다른 사본은 안 건드린다.

    `pgrep -f` 는 명령줄에 그 경로가 들어간 것은 뭐든 잡는다 — `tail -f …/racebox_bridge.py` 나 같은 경로로
    pgrep 을 돌리는 다른 프로세스까지. 그래서 실행 파일이 파이썬인 것만 남긴다 (시험 중 실제로 남의 pgrep 을 잡았다).
    """
    try:
        out = subprocess.run(["pgrep", "-f", str(BRIDGE_SCRIPT)], capture_output=True, text=True, timeout=5).stdout
        pids = []
        for pid in (int(x) for x in out.split()):
            cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout
            argv = cmd.split()
            if len(argv) >= 2 and "python" in Path(argv[0]).name.lower() and str(BRIDGE_SCRIPT) in argv[1:]:
                pids.append(pid)
        return pids
    except Exception:  # noqa: BLE001 — pgrep 이 없거나 느리면 없는 것으로 친다
        return []


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_bridge(state: "State", why: str) -> None:
    """브리지를 내린다. SIGTERM 을 받으면 브리지는 블루투스를 끊고 끝난다 — 4초 안에 안 끝나면 SIGKILL."""
    if not state.args.racebox:
        return
    with _bridge_lock:
        pids = bridge_pids()
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        left, deadline = list(pids), time.time() + 4.0
        while left and time.time() < deadline:
            time.sleep(0.1)
            left = [p for p in left if _pid_alive(p)]
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        print(f"RaceBox 브리지 내림 — {why} (pid {', '.join(map(str, pids))}"
              f"{', SIGKILL ' + ', '.join(map(str, left)) if left else ''})", flush=True)


def start_bridge(state: "State", why: str) -> None:
    """브리지를 (다시) 띄운다. 떠 있던 것은 먼저 내린다.

    멈춘 브리지가 남아 있으면 `open` 은 새로 띄우지 않고 떠 있는 것을 깨우려다 -1712(응답 시간 초과)로
    실패한다 — 2026-09-16 아침 「브리지 켜기」 12번이 전부 이것이었다. 파이썬을 직접 실행하지 않고 앱
    번들을 여는 게 핵심이다. 블루투스 권한은 띄운 주체를 따라가서, 직접 실행하면 조용히 죽는다.
    """
    if not state.args.racebox or not BRIDGE_APP.is_dir():
        return                  # 앱이 없으면 화면이 「브리지 앱이 없다」 로 알린다
    with _bridge_lock:
        if state.quitting or not state.running:
            return              # 정지·종료가 먼저 왔다 — 다시 띄우지 않는다
        state.bridge_launch_t = time.time()   # 먼저 적는다 — 멈춘 브리지를 내리는 몇 초 동안에도 화면이 「켜는 중…」 이게
        stop_bridge(state, f"{why} — 새로 띄우기 전에")
        try:
            r = subprocess.run(["open", "-g", "-a", str(BRIDGE_APP)], capture_output=True, text=True, timeout=20)
            err = "" if r.returncode == 0 else (r.stderr.strip() or f"exit {r.returncode}")
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        print(f"RaceBox 브리지 {'띄움' if not err else '못 띄움 (' + err + ')'} — {why}", flush=True)


def bridge_supervisor(state: "State"):
    """앱이 도는 동안 브리지 상태가 끊기면 다시 띄운다 — 브리지가 죽었거나 멈춘 것이다.
    뜨자마자 죽기를 되풀이하면(블루투스 권한이 빠졌다든가) 간격을 두 배씩 벌린다."""
    retry = BRIDGE_RETRY_S
    while not state.quitting:
        time.sleep(2)
        if not state.running or not state.args.racebox or not BRIDGE_APP.is_dir():
            continue
        now = time.time()
        if state.plan_link_t and now - state.plan_link_t < BRIDGE_STALE_S:
            retry = BRIDGE_RETRY_S      # 잘 돈다 — 다음에 끊기면 다시 짧은 간격부터
            continue
        if now - state.bridge_launch_t < retry:
            continue
        start_bridge(state, f"브리지 상태가 {BRIDGE_STALE_S:.0f}초 넘게 안 와서")
        retry = min(retry * 2, 300.0)


# ----------------------------------------------------------------------------- 정지 / 다시 시작
def stop_app(state: "State"):
    """카메라·모델·탑뷰 작업자·RaceBox 브리지를 내린다. 웹 서버는 남아서 '다시 시작' 을 받는다."""
    state.running = False
    threading.Thread(target=stop_bridge, args=(state, "앱 정지"), daemon=True).start()
    state.source.stop.set()
    state.source.fps_measured = 0.0
    for view, src in list(state.aux.items()):
        if src:
            src.stop.set()
            state.aux[view] = None
    proc = state.bev_proc
    if proc is not None and proc.poll() is None:
        proc.terminate()
    with state.lock:
        state.bev.update(status="stopped" if state.bev["enabled"] else "off", error="")
        state.plan.update(status="stopped" if state.plan["enabled"] else "off", error="")


def start_app(state: "State"):
    """정지 상태에서 카메라·모델·작업자를 다시 올린다 (HTTP 스레드에서 호출)."""
    if state.running:
        return
    state.running = True
    with state.lock:
        state.model_status = "loading"
        state.error = ""
        if state.bev["enabled"]:
            state.bev.update(status="starting", error="")
    state.source = open_source(state.last_spec, state.args.start, state.args.width, main_thread=False)
    sync_dewarp(state, state.source)      # 펴기는 Source 에 붙어 있어 새로 열면 다시 걸어야 한다
    sync_rig(state, state.source)
    restore_aux(state)
    # 답변 스레드는 이미 살아 있다(모델만 다시 올린다). 탑뷰 감독도 살아 있다 —
    # 이제 quitting 까지 사는 구조라(인식을 껐다 켜려면 그래야 한다) 여기서 또 띄우면
    # 작업자가 둘이 되어 같은 포트를 다툰다. 계획 루프는 정지에 끝나므로 새로 띄운다.
    threading.Thread(target=plan_loop, args=(state, state.args.bev_port), daemon=True).start()
    threading.Thread(target=start_bridge, args=(state, "다시 시작"), daemon=True).start()


# ----------------------------------------------------------------------------- 추론 루프 (답변)
def camera_watchdog(state: "State"):
    """끊긴 카메라를 다시 붙인다. 아이폰이 재시작·업데이트·케이블 빠짐으로 사라졌다 돌아오면 설정에 남긴 uid 로 다시 연다.
    정지 화면(프레임은 오는데 그림이 같음)은 장치 쪽 일시정지라 다시 열어도 소용없다 — 화면에만 표시한다."""
    last_try: dict = {}
    while not state.quitting:
        time.sleep(3)
        if not state.running:
            continue
        for view in ("front", "left", "right"):
            src = state.source if view == "front" else state.aux.get(view)
            if view != "front" and src is None:
                if state.cams != 3 or not load_settings().get(view):
                    continue                      # 사용자가 「없음」으로 둔 칸은 건드리지 않는다
            elif src is None or src.kind != "camera":
                continue
            elif not (src.error or (src.frame_time and time.time() - src.frame_time > 5)):
                continue
            if time.time() - last_try.get(view, 0) < 8:
                continue
            last_try[view] = time.time()
            spec = saved_camera_spec(view)         # 번호는 장치가 빠지면 밀리므로 uid 로 다시 찾는다
            if not spec or (view != "front" and spec == state.source.spec):
                continue
            try:
                if view == "front":
                    state.switch_source(spec)
                else:
                    state.set_aux(view, spec)
            except Exception as exc:  # noqa: BLE001
                if src is not None:
                    src.error = src.error or f"{exc}"


def inference_loop(state: State, model_path: str):
    """답변 스레드 — 프로세스가 사는 동안 하나만 돈다.

    정지하면 모델만 내리고(GPU 메모리 반환) 스레드는 살려 둔다: MLX 는 자기를 썼던 스레드가
    끝날 때 스레드 로컬 컴파일 캐시 소멸자에서 세그폴트가 난다(실측 2026-09-11, exit 139).
    """
    from mlx_vlm import apply_chat_template, generate, load
    from mlx_vlm.utils import load_config
    import mlx.core as mx

    # MLX 는 놓은 GPU 버퍼를 OS 에 안 돌려주고 자기 캐시에 쌓는다. 한도를 안 주면 그 한도가 「기계가
    # 권하는 최대 작업집합」이라, 한 프로세스가 혼자 50GB 넘게 쥔 채로 산다. 이 앱은 탑뷰 작업자
    # (+ 알파마요) 와 같은 64GB 를 나눠 쓰므로, 서로 밀어내다 스왑에 빠진다 — 2026-09-20 주행에서
    # 탑뷰 한 장이 0.8초에서 16~32초가 됐다. 재사용 이득은 이 크기면 충분하다(실측: 4↔16GB 차 없음).
    if state.args.mlx_cache_gb:
        mx.set_cache_limit(state.args.mlx_cache_gb << 30)

    model = processor = config = None
    loaded_path = None           # 지금 올라가 있는 모델 폴더 — state.model_path 와 다르면 갈아 끼운다(16↔8비트 스위치)
    last = (None, -1)
    while not state.quitting:
        if not state.running:
            if model is not None:
                model = processor = None
                mx.clear_cache()
                with state.lock:
                    state.model_status = "stopped"
            time.sleep(0.2)
            continue
        with state.lock:
            want_path = state.model_path
        if model is not None and want_path != loaded_path:
            model = processor = None                      # 같은 스레드에서 내리고 다시 올린다 (MLX 는 스레드를 바꾸면 세그폴트)
            mx.clear_cache()
        if model is None:
            t0 = time.time()
            with state.lock:
                state.model_status = "loading"
            try:
                config = load_config(want_path)
                model, processor = load(want_path)
            except Exception as exc:  # noqa: BLE001 — 폴더가 깨졌거나 없으면 화면에 알리고 다른 쪽(있는 폴더)으로 넘어간다
                others = [k for k, v in state.model_paths.items() if v != want_path and Path(v).exists()]
                with state.lock:
                    state.error = f"모델 로드 실패({want_path}): {type(exc).__name__}: {exc}"[:300]
                    if others:
                        state.model_variant, state.model_path = others[0], state.model_paths[others[0]]
                    else:
                        state.model_status = "error"        # 둘 다 없다 — 화면에 오류만 띄우고 천천히 재시도
                model = None
                time.sleep(1 if others else 5)
                continue
            loaded_path = want_path
            last = (None, -1)
            with state.lock:
                state.model_status = f"ready ({time.time() - t0:.1f}s)"
        with state.lock:
            paused, question, max_tokens, interval = state.paused, state.question, state.max_tokens, state.interval
        source = state.source
        if paused:
            time.sleep(0.05)
            continue
        with state.gpu:                                   # GPU 순번 — 탑뷰 작업자와 번갈아 (--gpu-share)
            frame, frame_id, frame_time = source.latest()
            if frame is None or last == (source, frame_id):
                frame = None
            else:
                last = (source, frame_id)
                cycle_start = time.time()
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                frame_path = state.run_dir / f"frame_{state.cycles + 1:06d}.jpg"   # 카메라를 바꿔도 번호가 이어진다
                frame_path.write_bytes(jpeg.tobytes())
                try:
                    # enable_thinking=False: 템플릿이 빈 <think></think> 를 프롬프트에 넣어 모델이 생각 블록을 생성하지 않게 한다
                    prompt = apply_chat_template(processor, config, question, num_images=1, enable_thinking=False)
                    result = generate(model, processor, prompt, image=[str(frame_path)], max_tokens=max_tokens, temperature=0.0, verbose=False)
                    text = re.sub(r"^\s*<think>.*?</think>\s*", "", result.text or "", flags=re.S).strip()
                    err = ""
                except Exception as exc:  # noqa: BLE001
                    text, err = "", f"{type(exc).__name__}: {exc}"
                    result = None
                now = time.time()
        if frame is None:
            time.sleep(0.05)
            continue
        with state.lock:
            state.answer = text
            state.answer_id += 1
            state.analyzed_jpeg = jpeg.tobytes()
            state.analyzed_frame_id = frame_id
            state.latency = now - frame_time
            state.gen_s = now - cycle_start
            state.error = err
            state.cycles += 1
            if result is not None:
                state.prompt_tokens = int(result.prompt_tokens or 0)
                state.generation_tokens = int(result.generation_tokens or 0)
                state.gen_tps = float(result.generation_tps or 0)
            entry = {"t": datetime.now().isoformat(timespec="seconds"), "frame": frame_path.name, "answer": text,
                     "latency": round(state.latency, 2), "gen_s": round(state.gen_s, 2), "tokens": state.generation_tokens, "error": err}
            state.history.append(entry)
            state.history = state.history[-20:]
            state.log.write(json.dumps(entry, ensure_ascii=False) + "\n")
            state.log.flush()
        rest = interval - (time.time() - cycle_start)   # 마지막 답 이후 최소 간격 (0 이면 쉬지 않고 다음 프레임)
        if rest > 0:
            time.sleep(rest)


# ----------------------------------------------------------------------------- GPU 순번 잠금
class TurnLock:
    """먼저 기다린 쪽이 먼저 잡는 잠금(번호표). 파이썬 Lock 은 순서를 보장하지 않아 1.3초마다 다시 잡는 답변 루프가
    4초짜리 탑뷰를 굶길 수 있다. with 문으로 쓴다."""

    def __init__(self):
        self._cv = threading.Condition()
        self._next = 0
        self._serving = 0

    def __enter__(self):
        with self._cv:
            mine = self._next
            self._next += 1
            while mine != self._serving:
                self._cv.wait()

    def __exit__(self, *exc):
        with self._cv:
            self._serving += 1
            self._cv.notify_all()


# ----------------------------------------------------------------------------- 3D 맵 (BEV) 작업자 연결
def free_bev_port(port: int, worker: str = "bev_worker.py") -> bool:
    """남아 있는 옛 작업자가 포트를 잡고 있으면 걷어낸다.

    앱을 kill 로 내리거나 강제 종료하면 자식 작업자가 고아로 남아 이 포트를 계속 잡는다. 그러면 새
    작업자가 server_bind 에서 「Address already in use」 로 죽고, 앱은 멀쩡한데 탑뷰만 조용히
    사라진다 (2026-09-14·15 두 번). 우리 작업자인 것만 내린다 — 남의 포트는 안 건드린다.
    ``worker`` 가 그 판별 이름이다 (Alpamayo 플래너 포트는 alpamayo_worker.py 를 본다).
    """
    def holders() -> list[int]:
        try:
            out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                                 capture_output=True, text=True, timeout=5).stdout.split()
            return [int(x) for x in out]
        except Exception:  # noqa: BLE001 — lsof 가 없거나 느리면 그냥 진행한다
            return []

    for pid in holders():
        try:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)],
                                 capture_output=True, text=True, timeout=5).stdout
        except Exception:  # noqa: BLE001
            continue
        if worker not in cmd:
            print(f"  포트 {port} 를 남이 쓰고 있다 (pid {pid}) — 건드리지 않는다", flush=True)
            continue
        print(f"  옛 작업자(pid {pid}) 가 포트 {port} 를 잡고 있어 내린다", flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            continue
    for _ in range(20):                     # 소켓이 풀릴 때까지 최대 10초
        if not holders():
            return True
        time.sleep(0.5)
    return False


def resolve_port(port: int, worker: str, label: str, avoid: set | None = None) -> int:
    """쓸 수 있는 포트를 정한다. 우리 고아는 걷어내고, **남이 쓰고 있으면 옆 포트로 비킨다.**

    전에는 남의 프로세스가 잡고 있으면 그냥 막혔다 — 다섯 번 재시도하고 포기했고, 화면에는
    「모델이 안 올라온다」로만 보였다 (2026-09-19: 다른 세션이 17시간 전에 띄운
    `python3 -m http.server 8791` 이 탑뷰 포트를 물고 있어 인식 VLM 셋이 통째로 안 떴다).
    남의 포트를 죽이지 않으면서 막히지도 않으려면 비키는 수밖에 없다.
    """
    def free(p: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_:
            s_.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s_.bind(("127.0.0.1", p))
                return True
            except OSError:
                return False

    avoid = avoid or set()                  # 다른 작업자에게 이미 준 포트로 비키면 안 된다
    free_bev_port(port, worker)             # 우리 고아면 여기서 내려간다
    if port not in avoid and free(port):
        return port
    for cand in range(port + 1, port + 21):
        if cand not in avoid and free(cand):
            print(f"  {label} 포트 {port} 를 남이 쓰고 있어 {cand} 로 비킨다", flush=True)
            return cand
    print(f"  {label} 포트 {port}~{port+20} 이 전부 막혔다 — 그대로 시도한다", flush=True)
    return port


def _bev_wanted(state: State) -> bool:
    """인식(탑뷰)을 지금도 원하고 있나. 적재가 20초 넘게 걸려서, 그 사이의 「끄기」도 들어야 한다."""
    with state.lock:
        return bool(state.bev["enabled"]) and state.running and not state.quitting


def bev_supervisor(state: State, port: int):
    """인식을 켜면 작업자를 띄우고, 끄면 내린다. 혼자 죽으면 다시 띄운다.

    작업자는 앱과 다른 프로세스(다른 .venv, PyTorch/MLX)라 혼자 죽을 수 있다. 예전에는 한 번 죽으면
    앱을 통째로 다시 켜는 수밖에 없었는데, 주행 중에 제일 하기 싫은 일이 그것이다.

    **2026-09-19: 화면에서 켜고 끌 수 있게 했다.** 전에는 `--no-bev` 로 띄운 앱만 인식이 없었고
    화면의 「끄기」는 작업자를 살려 둔 채 추론만 멈춰서 **메모리가 그대로였다.** 알파마요를 쓰면
    그 12 GB 가 64GB 를 넘기는 마지막 한 조각이라(실측: 스왑 23.4 GB, 계획 53초), 화면에서
    내릴 수 있어야 뜻이 있다. 구조는 `alpamayo_loop` 과 같다 — 원하는 상태를 보고 올렸다 내린다.
    `--no-bev` 는 이제 「꺼진 상태로 시작」이라는 뜻이다.
    """
    fails = 0
    while not state.quitting:
        with state.lock:
            want = state.bev["enabled"] and state.running
        if not want:
            fails = 0                      # 내가 내린 것은 실패가 아니다
            time.sleep(0.3)
            continue
        started = time.time()
        bev_loop(state, port)
        with state.lock:
            gone_on_purpose = not state.bev["enabled"] or not state.running
        if state.quitting:
            return
        if gone_on_purpose:                # 화면에서 껐거나 앱을 정지했다 — 되살리지 않는다
            continue
        # 30초 넘게 살았으면 「잘 돌던 것이 죽은 것」 — 곧바로 다시 띄운다. 뜨자마자 죽으면 간격을 벌린다
        fails = 1 if time.time() - started > 30 else fails + 1
        if fails > 5:
            with state.lock:
                state.bev.update(status="error", error=(state.bev.get("error") or "")
                                 + " · 다섯 번 다시 띄워도 안 돼 멈춘다 (앱을 다시 켠다)")
            print("탑뷰 작업자를 다섯 번 다시 띄워도 안 된다 — 멈춘다", flush=True)
            with state.lock:                 # 화면에서 다시 켜면 그때 처음부터 시도한다
                state.bev["enabled"] = False
                state.bev["error"] = ((state.bev.get("error") or "")
                                      + " · 인식을 꺼 둔다 — 머리글 「구성」이나 탑뷰 「켜기」로 다시 시도한다")
            fails = 0
            continue
        wait = min(2 ** fails, 30)
        with state.lock:
            state.bev.update(status="starting", error=f"작업자가 멈췄다 — {wait}초 뒤 다시 띄운다 ({fails}번째)")
        print(f"탑뷰 작업자가 멈췄다 — {wait}초 뒤 다시 띄운다 ({fails}번째)", flush=True)
        for _ in range(wait * 2):
            if state.quitting:
                return
            time.sleep(0.5)


def alpamayo_loop(state: State, port: int):
    """엔진으로 Alpamayo 를 고르면 작업자를 띄우고, 다른 걸로 바꾸면 내린다.

    24GB 짜리 별도 모델이라 **늘 띄워두지 않는다** — 고를 때만 올리고, 떠날 때 내려서
    탑뷰·답변이 쓰던 메모리를 돌려준다. 궤적 규약은 bev_worker 의 /plan 과 같아서
    plan_loop 은 포트만 바꿔 부른다.
    """
    venv_python = Path.home() / "Projects/alpamayo-mac/.venv/bin/python"
    # 엔진마다 작업자 스크립트·포트가 다르다. A2 는 34B 라 전문가만 torch 로 올리고
    # VLM 은 MLX 4bit 을 쓴다 — 그래서 --mlx-vlm 이 아니라 아예 다른 스크립트다.
    WORKERS = {"alpamayo": ("alpamayo_worker.py", state.args.alpamayo_port),
               "alpamayo2": ("alpamayo2_worker.py", state.args.alpamayo2_port)}
    proc, started, running_engine = None, 0.0, None
    try:
        while not state.quitting:
            with state.lock:
                eng = state.plan.get("engine")
            want_engine = eng if (eng in WORKERS and state.running) else None
            want = want_engine is not None
            if proc is not None and want_engine != running_engine:
                want = False                      # 엔진이 바뀌었으면 먼저 내린다
            if want and proc is None:
                worker_name, port = WORKERS[want_engine]
                worker = HERE / worker_name
                if not venv_python.exists():
                    with state.lock:
                        state.plan["engine_status"] = f"error: {venv_python} 가 없다 (~/Projects/alpamayo-mac 설치 필요)"
                    time.sleep(2)
                    continue
                # 모델이 없으면 띄우지 않는다 — 띄우면 작업자가 말없이 내려받는다. 파일이 채워지면 다음 바퀴에 저절로 뜬다
                need = alpamayo_missing(want_engine, state.args)
                with state.lock:
                    if state.plan["engine"] != want_engine:   # 보는 사이에 엔진을 바꿨다 — 옛 엔진 얘기를 쓰지 않는다
                        continue
                    state.plan["engine_need"] = need
                    state.plan["engine_status"] = "missing" if need else "loading"
                if need:
                    time.sleep(1)
                    continue
                free_bev_port(port, worker_name)            # 고아가 잡고 있으면 걷어낸다 — bev 와 같은 이유다
                if want_engine == "alpamayo2":
                    cmd = [str(venv_python), str(worker), "--port", str(port),
                           "--vlm", state.args.alpamayo2_vlm, "--expert", state.args.alpamayo2_expert]
                else:
                    cmd = [str(venv_python), str(worker), "--port", str(port),
                           "--model", state.args.alpamayo_model]
                    if state.args.alpamayo_vlm_config:
                        cmd += ["--vlm-config", state.args.alpamayo_vlm_config]
                    if state.args.alpamayo_mlx_vlm:
                        cmd += ["--mlx-vlm", state.args.alpamayo_mlx_vlm]
                env = dict(os.environ)                      # 두 저장소가 PYTHONPATH 에 있어야 한다
                env["PYTHONPATH"] = ":".join(filter(None, [
                    str(Path.home() / "Projects/alpamayo-mac/src"),
                    str(Path.home() / "Projects/alpamayo2-mac/src"), env.get("PYTHONPATH")]))
                # 위 검사가 놓친 것이 있어도 작업자가 스스로 내려받지는 못하게 한다(다 받아 둔 모델의 새 판을
                # 받아 오는 것도 막힌다). 받게 하려면 앱을 HF_HUB_OFFLINE=0 으로 띄운다.
                env.setdefault("HF_HUB_OFFLINE", "1")
                proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.PIPE, text=True, env=env)
                state.alpamayo_proc, started, running_engine = proc, time.time(), want_engine
            elif want and proc is not None and proc.poll() is None:
                # **준비됐는지 매번 다시 묻는다.** 전에는 여기서 한 번만 기다렸는데, 메모리가 빡빡하면
                # 22GB 를 읽는 데 10분을 넘겨 시한이 먼저 끝났다. 그러면 작업자는 멀쩡히 준비돼도
                # 앱은 「올리는 중」에 붙박여 계획이 영영 안 나온다 (9/18 실측, 15분 대기).
                with state.lock:
                    cur = state.plan.get("engine_status")
                if cur != "ready":
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                            st = json.loads(r.read()).get("status", "")
                    except Exception:  # noqa: BLE001 — 아직 소켓이 안 열렸다
                        st = ""
                    with state.lock:
                        if st == "ready":
                            state.plan["engine_status"] = "ready"
                        elif st.startswith("error"):
                            state.plan["engine_status"] = st
                        else:
                            waited = int(time.time() - started)
                            state.plan["engine_status"] = "loading" if waited < 60 else f"loading {waited}s"
            elif not want and proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    proc.kill()
                proc, state.alpamayo_proc, running_engine = None, None, None
                with state.lock:
                    state.plan["engine_status"] = "off"
            elif proc is not None and proc.poll() is not None:     # 혼자 죽었다
                with state.lock:
                    state.plan["engine_status"] = "error: 작업자가 꺼졌다"
                proc, state.alpamayo_proc, running_engine = None, None, None
            time.sleep(0.5)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()


def bev_loop(state: State, port: int):
    """`.venv` 의 bev_worker.py 를 자식 프로세스로 띄우고, 새 프레임을 보내 탑뷰 PNG 를 받아온다."""
    venv_python = HERE.parent / ".venv" / "bin" / "python"
    if not venv_python.exists():
        with state.lock:
            state.bev.update(status="error", error=f"{venv_python} 가 없다 — 인식 헤드용 .venv 를 먼저 만든다 (README)")
        return
    free_bev_port(port)        # 고아가 잡고 있으면 걷어낸다 — 안 그러면 새 작업자가 bind 에서 죽는다
    cmd = [str(venv_python), str(HERE / "bev_worker.py"), "--port", str(port),
           "--backend", state.args.bev_backend, "--heads-dtype", state.args.bev_dtype,
           "--vlm", state.bev_vlm, "--vlm16", str(state.args.model), "--vlm8", str(state.args.model_8bit),
           "--mlx-cache-gb", str(state.args.mlx_cache_gb)]
    env = dict(os.environ)
    if state.args.bev_backend == "mlx" and state.args.bev_dtype == "float32":
        env["MLX_METAL_GPU_ARCH"] = "apple9"     # M5 기본 경로는 fp32 를 bf16 정밀도로 돌린다 — 진짜 fp32 는 이 강제가 필요
    proc = subprocess.Popen(cmd, cwd=HERE.parent, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    state.bev_proc = proc
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 180
    while time.time() < deadline and not state.quitting and state.running and _bev_wanted(state):
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                h = json.loads(r.read())
            if h.get("status") == "ready":
                with state.lock:
                    state.bev_vlm_variants = h.get("vlm_variants") or {}
                    if h.get("vlm"):
                        state.bev_vlm = h["vlm"]
                break
            if h.get("status") == "error":
                with state.lock:
                    state.bev.update(status="error", error=h.get("error", ""))
                return
        except Exception:  # noqa: BLE001 — 아직 안 떴다
            pass
        if proc.poll() is not None:
            with state.lock:
                state.bev.update(status="error", error="작업자 종료: " + (proc.stderr.read() or "")[-400:])
            return
        time.sleep(1)
    else:
        # 적재 도중에 껐을 수도 있다 — 그때 「180초 안에 안 떴다」고 쓰면 거짓말이다
        if state.running and not state.quitting and _bev_wanted(state):
            with state.lock:
                state.bev.update(status="error", error="작업자가 180초 안에 준비되지 않았다")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()
        state.bev_proc = None
        with state.lock:
            if not state.bev["enabled"] or not state.running:
                state.bev["status"] = "off"     # error 는 건드리지 않는다 — 죽은 이유가 거기 적혀 있다
        return
    with state.lock:
        state.bev["status"] = "ready"
        # 작업자를 막 올렸으면 `last_plan` 이 비어 있다. 알파마요 궤적은 앱이 갖고 있으니 곧바로 넘긴다 —
        # 안 그러면 다음 계획이 올 때까지(이 구성에서 최대 35초) 선 없는 탑뷰가 나간다.
        cands = list(state.plan_cands) if state.plan.get("engine") in ("alpamayo", "alpamayo2") else None
        nav = state.plan["nav"]
    if cands:
        push_overlay(state, port, cands, nav)
    last = (None, -1)
    while proc.poll() is None and not state.quitting and state.running:
        with state.lock:
            enabled, fov, height, forward, thr = state.bev["enabled"], state.bev["fov"], state.bev["height"], state.bev["forward"], state.bev["thr"]
            view, occ_on, pitch = state.bev["view"], state.bev["occ"], state.bev["pitch"]
        source = state.source
        if not enabled:
            break              # 화면에서 껐다 — 아래에서 작업자를 내려 메모리를 돌려준다
        with state.gpu:                                       # GPU 순번 — 답변 루프와 번갈아
            frame, frame_id, frame_time = source.latest()
            if frame is None or last == (source, frame_id):
                frame = None
            else:
                last = (source, frame_id)
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                cams = [{"view": "front", "jpg": base64.b64encode(jpeg.tobytes()).decode(),
                         "fov": fov, "height": height, "forward": forward, "pitch": pitch, "yaw": 0.0}]
                # 좌전·우전 카메라가 붙어 있으면 인식에도 넣는다 — 탑뷰가 그만큼 넓게 채워진다(느려진다)
                with state.lock:
                    aux_cal = {k: dict(v) for k, v in state.bev["aux_cal"].items()}
                for v, src in state.aux.items():
                    af = src.latest()[0] if src else None
                    if af is None:
                        continue
                    _, ajpg = cv2.imencode(".jpg", af, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    cal = aux_cal.get(v, {})
                    cams.append({"view": v, "jpg": base64.b64encode(ajpg.tobytes()).decode(),
                                 "fov": cal.get("fov", fov), "height": height, "forward": forward,
                                 "pitch": cal.get("pitch", pitch), "yaw": cal.get("yaw", 0.0)})
                # frame_t = 이 프레임이 찍힌 시각. 작업자가 궤적을 얼마나 흐리게 그릴지 여기에 맞춘다 —
                # 벽시계로 재면 느린 구성에서 같은 시각의 계획을 「낡았다」고 지운다 (bev_worker._plan_fade).
                req = urllib.request.Request(f"{base}/infer?thr={thr}&view={view}&occ={1 if occ_on else 0}",
                                             data=json.dumps({"cams": cams, "frame_t": frame_time}).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        out = json.loads(r.read())
                    err = out.get("error", "")
                except Exception as exc:  # noqa: BLE001
                    out, err = {}, f"{type(exc).__name__}: {exc}"
        if frame is None:
            time.sleep(0.1)
            continue
        with state.lock:
            if not err and out.get("png_b64"):
                state.bev_png = base64.b64decode(out["png_b64"])
                state.occ_png = base64.b64decode(out["occ_png_b64"]) if out.get("occ_png_b64") else b""
                state.map_png = base64.b64decode(out["map_png_b64"]) if out.get("map_png_b64") else b""
                state.cam_jpg = base64.b64decode(out["cam_jpg_b64"]) if out.get("cam_jpg_b64") else b""
                state.bev.update(id=state.bev["id"] + 1, frame_id=frame_id, latency=round(time.time() - frame_time, 2),
                                 boxes=out.get("boxes", 0), objects=out.get("objects", {}), occ_cells=out.get("occ_cells"), error="",
                                 has_occ=bool(out.get("has_occ")), occ_img=bool(state.occ_png),
                                 cams=out.get("cams", ["front"]))
                # 탑뷰 기록: 그림 + 한 줄 요약 + 그때의 카메라 프레임 (나중에 "탑뷰 로그 봐봐" 가 가능하도록)
                n = state.bev["id"]
                (state.run_dir / f"bev_{n:06d}.png").write_bytes(state.bev_png)
                if state.occ_png:
                    (state.run_dir / f"occ_{n:06d}.png").write_bytes(state.occ_png)
                if state.map_png:
                    (state.run_dir / f"map_{n:06d}.png").write_bytes(state.map_png)
                if state.cam_jpg:
                    (state.run_dir / f"cam_{n:06d}.jpg").write_bytes(state.cam_jpg)
                (state.run_dir / f"bev_{n:06d}.jpg").write_bytes(jpeg.tobytes())
                with open(state.run_dir / "bev.jsonl", "a") as f:
                    f.write(json.dumps({"t": datetime.now().isoformat(timespec="seconds"), "id": n, "source": source.name, "boxes": state.bev["boxes"],
                                        "objects": state.bev["objects"], "occ_cells": state.bev["occ_cells"], "latency": state.bev["latency"],
                                        # latency 는 프레임을 집은 뒤 걸린 시간(내 차례 전체), worker_s 는 작업자가 쓴 시간.
                                        # 둘을 같이 남겨야 「모델이 느린가, 기다린 건가」가 로그만으로 갈린다 — 9/20 진단 때 이게 없어
                                        # 작업자를 따로 띄워 재야 했다. 계획 로그(plan.jsonl)는 처음부터 worker_s 를 갖고 있었다.
                                        "worker_s": out.get("latency"),
                                        "fix": state._fix(),
                                        "cams": state.bev.get("cams", ["front"])}, ensure_ascii=False) + "\n")   # 9/17: 3대 주행 로그에 어느 카메라가 인식에 들어갔는지 없었다
            else:
                state.bev["error"] = err
    if proc.poll() is None:            # 껐거나 정지로 빠져나온 경우: 작업자를 내린다
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()
    elif not state.quitting and state.running and _bev_wanted(state):
        with state.lock:
            state.bev.update(status="error", error="작업자 종료: " + (proc.stderr.read() or "")[-400:])
    state.bev_proc = None
    with state.lock:
        if not state.bev["enabled"] or not state.running:
            # 그림을 지운다 — 안 지우면 인식을 껐는데 마지막 탑뷰가 남아 지금 것처럼 보인다.
            state.bev_png = state.occ_png = state.map_png = state.cam_jpg = b""
            state.bev.update(boxes=0, objects={}, occ_cells=None, has_occ=False, occ_img=False)
            if not state.bev["enabled"]:      # 「정지」면 stop_app 이 적은 stopped 를 그대로 둔다
                state.bev["status"] = "off"    # error 는 그대로 — 다섯 번 실패해 스스로 끈 이유가 거기 있다


# ----------------------------------------------------------------------------- 영상으로 속도 재기
# 지면이 평평하다고 보고, 도로면 점이 화면에서 뒤로 흐르는 양을 거리로 되돌려 전진 속도를 얻는다.
# 카메라 화각·높이·기울기는 탑뷰가 쓰는 그 값을 그대로 쓴다 — 그게 틀리면 속도도 같은 비율로 틀린다.
# 검증: 카메라 값을 정확히 아는 합성 장면에서 2/5/8 m/s → 2.01/4.95/7.95 (14 m/s 는 13.3 으로 5% 낮다).
# 실제 주행에서 계기판과 맞춰본 적은 없다.
def _road_mask(w, h, fx, pitch_deg, height, forward, x_range=(5.0, 30.0), half_width=3.0):
    """지면의 '앞 5~30 m × 좌우 3 m' 를 화면에 투영한 사다리꼴 — 갓길에 선 차·쓰레기통을 처음부터 뺀다."""
    th = math.radians(pitch_deg)
    pts = []
    for X, Y in ((x_range[0], half_width), (x_range[1], half_width), (x_range[1], -half_width), (x_range[0], -half_width)):
        d = X - forward
        if d <= 0.1:
            continue
        z2 = d * math.cos(th) + height * math.sin(th)
        y2 = -d * math.sin(th) + height * math.cos(th)
        if z2 <= 0.1:
            continue
        pts.append((w / 2 + fx * (-Y) / z2, h / 2 + fx * y2 / z2))
    mask = np.zeros((h, w), np.uint8)
    if len(pts) == 4:
        cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
    return mask


def estimate_speed(prev, cur, dt: float, fov: float, height: float, pitch: float, forward: float):
    """(속도 m/s, 표본 수, 분포 폭 m/s). 못 재면 (None, 0, 0)."""
    if dt <= 0.01:
        return None, 0, 0.0
    g0, g1 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    h, w = g0.shape
    fx = (w / 2) / math.tan(math.radians(fov) / 2)
    mask = _road_mask(w, h, fx, pitch, height, forward)
    if not mask.any():
        return None, 0, 0.0
    pts = cv2.goodFeaturesToTrack(g0, maxCorners=400, qualityLevel=0.003, minDistance=6, mask=mask)
    if pts is None or len(pts) < 10:
        return None, 0, 0.0
    lk = dict(winSize=(31, 31), maxLevel=5,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, nxt, None, **lk)      # 앞뒤로 추적해 제자리에 돌아오는 것만 믿는다
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - pts, axis=2).ravel() < 1.5)
    if ok.sum() < 8:
        return None, 0, 0.0
    p0, p1 = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
    th = math.radians(pitch)

    def to_ground(p):
        dy, dz = (p[:, 1] - h / 2) / fx, np.ones(len(p))
        yp = dy * math.cos(th) + dz * math.sin(th)
        zp = -dy * math.sin(th) + dz * math.cos(th)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(yp > 1e-6, height / yp, np.nan)   # 지평선 위는 지면을 안 만난다
        return forward + t * zp

    X0, X1 = to_ground(p0), to_ground(p1)
    good = np.isfinite(X0) & np.isfinite(X1) & (X0 > 4) & (X0 < 35)
    if good.sum() < 8:
        return None, 0, 0.0
    v = np.sort((X0[good] - X1[good]) / dt)                # 자차가 앞으로 가면 지면 점은 뒤로 온다
    # 지면 점이면 거리와 무관하게 같은 값을 준다 — 1 m/s 창에 가장 많이 모인 덩어리를 고르고,
    # 남은 표본의 폭(10~90분위)을 함께 돌려준다. 폭이 넓으면 지면이 아닌 것을 보고 있다는 뜻이다.
    best, best_n, best_slice = float(np.median(v)), 0, v
    for i in range(len(v)):
        j = int(np.searchsorted(v, v[i] + 1.0))
        if j - i > best_n:
            best_n, best, best_slice = j - i, float(np.median(v[i:j])), v[i:j]
    spread = float(np.percentile(v, 90) - np.percentile(v, 10))
    return max(0.0, best), int(best_n), round(spread, 2)


def speed_loop(state: State):
    """0.3초마다 속도를 재서 최근 5개의 중앙값을 들고 있는다 (CPU 만 쓴다 — GPU 순번과 무관)."""
    window: deque = deque(maxlen=5)
    while not state.quitting:
        if not state.running:
            window.clear()
            time.sleep(0.5)
            continue
        with state.lock:
            want = state.plan["speed_src"] == "video"
            fov, height, pitch, forward = state.bev["fov"], state.bev["height"], state.bev["pitch"], state.bev["forward"]
        pair = state.source.speed_pair if want else None
        if pair is None:
            time.sleep(0.3)
            continue
        (prev, t_prev), (cur, t_cur) = pair
        try:
            v, n, spread = estimate_speed(prev, cur, t_cur - t_prev, fov, height, pitch, forward)
        except Exception as exc:  # noqa: BLE001
            with state.lock:
                state.plan["error"] = f"속도 추정: {type(exc).__name__}: {exc}"
            time.sleep(1.0)
            continue
        if v is not None:
            window.append(v)
            with state.lock:
                if state.plan["speed_src"] == "video":      # 그 사이 사용자가 바꿨으면 덮어쓰지 않는다
                    state.plan["speed"] = round(float(np.median(window)), 2)
                    state.plan["speed_n"] = n
                    state.plan["speed_spread"] = spread
                    state.plan_gps_t = time.time()
        time.sleep(0.3)


# ----------------------------------------------------------------------------- 경로 계획 루프
def ego_history_from_track(track: list, n: int = 16, dt: float = 0.1, span: float = 1.5, max_age: float = 1.0):
    """RaceBox 위치 기록 → 플래너가 학습 때 본 형식의 자차 이력. (dict, 화면 한 줄) 또는 (None, 못 만든 이유).

    track: [(t, lat, lon, heading°|None, speed|None), ...] 시간순.
    규약(qwen_drive.scene.DrivingScene): 현재 자차 좌표계(x 앞, y 왼쪽, 좌회전이 + 각), 오래된 것부터 10 Hz n점,
    마지막 점이 (0,0,0). 속도·가속도는 각 시점의 차체 기준 [앞, 왼쪽] — 데모 파일(nuPlan)에서 확인:
    회전 중에도 vy≈0, ay≈v·요레이트.
    RaceBox 방위는 북에서 시계방향(도)이라 수학 각(동에서 반시계)으로 바꾼다. 방위는 정지·서행(1 m/s 미만)에서
    아무 값이나 나오므로 그 표본은 이웃 값으로 메운다. 이력의 기준 시각은 마지막 위치 표본이다(프레임과 0.1초쯤 어긋날 수 있다).
    """
    if len(track) < 4:
        return None, "RaceBox 위치 표본이 없다"
    t = np.array([s[0] for s in track], float)
    t_ref = float(t[-1])
    age = time.time() - t_ref
    if age > max_age:
        return None, f"RaceBox 위치가 {age:.1f}초 전 것"
    if t_ref - t[0] < span:
        return None, f"RaceBox 위치 기록이 {t_ref - t[0]:.1f}초분뿐"
    lat = np.array([s[1] for s in track], float)
    lon = np.array([s[2] for s in track], float)
    hdg = np.array([np.nan if s[3] is None else s[3] for s in track], float)
    spd = np.array([np.nan if s[4] is None else s[4] for s in track], float)
    # 위·경도 → 최신 점 기준 동·북 미터 (위도 1° ≈ 110.6 km, 경도는 cos 만큼 좁다)
    east = (lon - lon[-1]) * 111320.0 * math.cos(math.radians(lat[-1]))
    north = (lat - lat[-1]) * 110574.0
    has_spd = ~np.isnan(spd)
    spd = np.interp(t, t[has_spd], spd[has_spd]) if has_spd.any() else np.zeros_like(t)
    ok = ~np.isnan(hdg) & (spd >= 1.0)
    psi = np.radians(90.0 - np.nan_to_num(hdg))                  # 수학 각(동=0, 반시계 +)
    psi = np.interp(t, t[ok], np.unwrap(psi[ok])) if ok.any() else np.zeros_like(t)   # 결측은 이웃값, 전부 없으면 0
    ts = t_ref - span + dt * np.arange(n)                          # -1.5 … 0 초
    e, nn, ps, v = (np.interp(ts, t, a) for a in (east, north, psi, spd))
    psi0 = ps[-1]
    x = e * math.cos(psi0) + nn * math.sin(psi0)
    y = -e * math.sin(psi0) + nn * math.cos(psi0)
    yaw = (ps - psi0 + math.pi) % (2 * math.pi) - math.pi
    hist = np.stack([x, y, yaw], 1)
    hist[-1] = 0.0
    vs = np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, mode="valid")   # 0.5초 이동평균 — GPS 속도 잡음
    acc = np.stack([np.gradient(vs, dt), vs * np.gradient(np.unwrap(ps), dt)], 1)   # 옆 가속도 = v·요레이트
    vel = np.stack([v, np.zeros(n)], 1)
    used = int(((t >= ts[0]) & (t <= t_ref)).sum())
    note = f"1.5초 전 옆 {y[0]:+.1f} m · 방향 {math.degrees(yaw[0]):+.0f}° · 표본 {used}개"
    return {"history": hist.round(4).tolist(), "history_velocity": vel.round(3).tolist(),
            "history_acceleration": acc.round(3).tolist(), "ego_acceleration": acc[-1].round(3).tolist()}, note


def push_overlay(state: State, bev_port: int, traj, nav: int) -> None:
    """다른 작업자가 그린 궤적을 **탑뷰 작업자에게 넘긴다** — 탑뷰 PNG·카메라 JPEG 을 그리는 건 그쪽이다.

    Qwen 플래너는 탑뷰 작업자 안에 살아서 이 길이 필요 없다(자기 `last_plan` 을 직접 채운다).
    Alpamayo 는 다른 프로세스라 이 배선이 없으면 궤적이 화면 어디에도 안 그려진다 — 2026-09-19 에
    그 상태였다. 겹쳐 그리기는 덤이라 실패해도 계획은 계획대로 간다(조용히 넘긴다).
    탑뷰가 꺼져 있으면 받을 작업자가 아예 없으므로 보내지 않는다 — 그때는 화면이 직접 그린다.
    `traj` 가 None 이면 **지우라는 뜻**이다: 엔진을 바꾸거나 계획을 끄면 작업자에 남은 선이
    옛 엔진 것이라, 지워 주지 않으면 화면만 보고 새 엔진이 그린 줄 안다.
    """
    with state.lock:
        on = state.bev["enabled"] and state.bev["status"] == "ready"
    if not on:
        return
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{bev_port}/overlay",
                                     data=json.dumps({"trajectories": traj, "nav": int(nav)}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=3):
            pass
    except Exception:  # noqa: BLE001 — 겹쳐 그리기는 덤. 오류를 화면에 띄우면 계획이 고장난 줄 안다
        pass


def plan_loop(state: State, port: int):
    """탑뷰 작업자에게 프레임 4장(1.5초)을 보내 5초 앞 궤적을 받아온다.

    작업자는 bev_loop 이 띄운 그 프로세스다 — 플래너(2.1GB)는 같은 VLM 위에 얹혀 있어 따로 띄우지 않는다.
    궤적은 작업자가 다음 탑뷰 그림에 직접 겹쳐 그리므로, 여기서 받는 건 숫자와 판단 문장뿐이다.
    """
    drawn = None      # 지금 탑뷰 작업자에 들어 있는 궤적이 어느 엔진 것인가 (None = 없음)
    while not state.quitting and state.running:
        with state.lock:
            p = dict(state.plan)
            bev_ready = state.bev.get("status") == "ready"
        # 엔진을 바꿨거나 계획을 껐으면 작업자에 남은 **옛 엔진의 선**을 먼저 지운다.
        # 나이로 흐려지길 기다리면 안 된다 — 그 선은 지금 엔진이 그린 게 아니다.
        if drawn is not None and (not p["enabled"] or p.get("engine", "qwen") != drawn):
            push_overlay(state, port, None, 0)
            drawn = None
        if not p["enabled"]:
            time.sleep(0.3)
            continue
        # 엔진에 따라 부르는 작업자도, 보내는 프레임 간격도 다르다.
        engine = p.get("engine", "qwen")
        alpamayo = engine in ("alpamayo", "alpamayo2")     # 둘 다 별도 작업자·촘촘한 버퍼를 쓴다
        eng_port = state.args.alpamayo2_port if engine == "alpamayo2" else state.args.alpamayo_port
        base = f"http://127.0.0.1:{eng_port if alpamayo else port}"
        ready = p.get("engine_status") == "ready" if alpamayo else bev_ready
        if not ready:                         # 작업자를 올리는 중 — 기다린다
            with state.lock:
                state.plan["status"] = "waiting"
            time.sleep(0.5)
            continue
        source = state.source
        frames, frame_time = source.recent_four_dense() if alpamayo else source.recent_four()
        if not frames:
            time.sleep(0.3)
            continue

        def encode(fs):
            out = []
            for f in fs:
                _, jpeg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])
                out.append(base64.b64encode(jpeg.tobytes()).decode())
            return out

        # 넓은 렌즈 한 대를 가상 3대로 나눠 쓰기. 플래너 둘 다 좌전·전방·우전 **세 칸**을 받는데
        # 카메라가 하나면 Qwen 은 전방 화면을 좌·우에 복사하고(회전에서 5초 끝점이 2 m 넘게 벌어진다)
        # Alpamayo 는 아예 안 채운다. 같은 렌즈에서 방향만 틀어 렌더하면 광학 중심이 같아 시차가 0 이라,
        # 적어도 「좌전 카메라가 전방과 똑같이 본다」는 불가능한 장면은 아니게 된다.
        # **탑뷰(인식)에는 넣지 않는다** — 거기 세 장을 넣으면 3배 느려지는데 각도는 90°→100° 뿐이다.
        rig = make_rig(state, source)
        rig_used = False
        if rig is not None:
            raws, rig_t = (source.recent_four_dense(raw=True) if alpamayo else source.recent_four(raw=True))
            if raws is None and not rig.fisheye:
                raws, rig_t = frames, frame_time   # 어안이 아니면 프레임이 곧 원본(핀홀)이다
            if raws is None:
                # 어안인데 원본 버퍼가 아직 안 찼다(리그를 방금 켰다). **펴진 그림을 넣으면 안 된다** —
                # 리그는 등거리 어안 모델로 계산하므로 기하가 통째로 틀어진다. 이번 판은 건너뛴다.
                rig = None
            else:
                trio = [rig(f) for f in raws]
                views = {v: encode([t[v] for t in trio]) for v in VirtualRig.VIEWS}
                strip = np.hstack([cv2.resize(trio[-1][v], (426, 240)) for v in VirtualRig.VIEWS])
                frame_time, rig_used = rig_t, True
        if rig is None:
            views = {"front": encode(frames)}
        for view, src in state.aux.items():            # **진짜** 좌전·우전이 붙어 있으면 그쪽이 우선이다
            aux_frames = (src.recent_four_dense() if alpamayo else src.recent_four())[0] if src else None
            if aux_frames:
                views[view] = encode(aux_frames)
            elif not rig_used:
                views[view] = None
        req_body = {"views": views, "speed": p["speed"], "nav": p["nav"], "samples": p["samples"], "reasoning": True}
        # 자차 이력: RaceBox 위치가 1.5초분 있으면 진짜 궤적을 준다. 없으면 작업자가 등속 직진으로 채운다 —
        # 그게 램프·커브에서 파란 선이 길을 안 따라가던 이유다(플래너는 이력을 이미지보다 세게 믿는다).
        with state.lock:
            track = list(state.ego_track)
        ego, hist_note = ego_history_from_track(track)
        if ego:
            req_body.update(ego)
        hist_src = "racebox" if ego else "straight"
        body = json.dumps(req_body).encode()
        err, out = "", {}
        with state.gpu:                       # GPU 순번 — 답변·탑뷰와 번갈아
            req = urllib.request.Request(base + "/plan", data=body,
                                         headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    out = json.loads(r.read())
                err = out.get("error", "")
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
        with state.lock:
            # 엔진을 바꾸는 찰나에 요청이 걸리면 작업자가 이미 내려가 「연결 거부」가 난다.
            # 고장이 아니라 갈아타는 중이니 오류로 띄우지 않는다 — 다음 계획이 새 작업자로 간다.
            if err and state.plan.get("engine") != p.get("engine"):
                state.plan["status"] = "waiting"
            elif err:
                state.plan.update(status="error", error=err)
            else:
                state.plan_cands = out.get("trajectories", []) or []      # 후보 전부 — 궤적 전용 탑뷰가 그린다
                state.plan_traj = state.plan_cands[0] if state.plan_cands else []
                n = state.plan["id"] + 1
                state.plan.update(status="ready", id=n, error="", reasoning=out.get("reasoning", ""),
                                  distance=out.get("distance", 0.0), spread=out.get("spread", 0.0),
                                  real_views=out.get("real_views", ["front"]), rig=rig_used,
                                  hist_src=out.get("hist_src", hist_src), hist_note=hist_note,
                                  latency=round(time.time() - frame_time, 2))
                if rig_used:
                    cv2.imwrite(str(state.run_dir / f"rig_{n:06d}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with open(state.run_dir / "plan.jsonl", "a") as f:
                    f.write(json.dumps({"t": datetime.now().isoformat(timespec="seconds"), "id": n,
                                        # 어느 모델이 그렸는지. 없으면 나중에 로그만 보고 못 가른다 —
                                        # 카메라 1대 구간은 두 엔진의 real_views 가 똑같이 ["front"] 다.
                                        # 작업자가 밝힌 이름을 우선한다 — 갈아타는 도중이면 앱의 의도와 다를 수 있다
                                        "engine": ("alpamayo2" if str(out.get("engine", "")).startswith("alpamayo2")
                                                   else "alpamayo" if str(out.get("engine", "")).startswith("alpamayo")
                                                   else p.get("engine", "qwen")),
                                        "nav": p["nav"], "speed": p["speed"], "speed_src": p["speed_src"],
                                        "real_views": out.get("real_views", ["front"]),
                                        # 가상 3대(한 렌즈를 나눈 것)인지. real_views 만 보면 진짜 3대와 구분이 안 된다
                                        "rig": ({"yaw": state.rig["yaw"], "fov": state.rig["fov"]} if rig_used else None),
                                        "hist_src": out.get("hist_src", hist_src), "hist_note": hist_note,
                                        "history": req_body.get("history"),
                                        "reasoning": out.get("reasoning", ""), "distance": out.get("distance"),
                                        "spread": out.get("spread"), "worker_s": out.get("latency"),
                                        "fix": state._fix(),     # 좌표 — 두 주행을 맞댈 때 이걸로 맞춘다
                                        "trajectory": out.get("trajectories", [[]])[0]}, ensure_ascii=False) + "\n")
        # 탑뷰 작업자에게 궤적을 넘긴다 — 잠금 밖에서. Qwen 이면 그쪽이 이미 자기 것을 갖고 있다.
        if not err:
            if alpamayo:
                push_overlay(state, port, out.get("trajectories"), p["nav"])
            drawn = engine        # Qwen 도 기록해 둔다 — 알파마요로 갈아탈 때 그 선을 지워야 한다
        wait = max(0.0, float(p["interval"]))
        slept = 0.0
        while slept < wait and state.running and not state.quitting:   # 간격을 바꾸면 바로 반영되게 잘게 잔다
            time.sleep(0.2)
            slept += 0.2


# ----------------------------------------------------------------------------- 종료
def shutdown(state: State):
    """카메라·작업자를 내리고 프로세스를 그 자리에서 끝낸다 (HTTP 응답을 보낸 뒤 다른 스레드에서).

    `server.shutdown()` 은 부르지 않는다. 부르면 주 스레드의 `serve_forever` 가 돌아와 인터프리터 정리가 시작되는데,
    이 스레드가 아직 stdout 잠금을 쥐고 있어 정리와 겹치면 종료할 때마다 파이썬 크래시 리포트가 떴다
    (`Fatal Python error: _enter_buffered_busy ... at interpreter shutdown`, 2026-09-11 차 실측 로그).
    `os._exit` 는 정리를 건너뛰고 프로세스를 끝내므로 소켓·스레드는 OS 가 거둔다 — MLX 스레드 소멸자 세그폴트도 같은 이유로 피한다.
    """
    state.quitting = True
    state.source.stop.set()
    for proc in (state.bev_proc, state.alpamayo_proc):   # 둘 다 고아로 남으면 다음 실행이 포트에서 죽는다
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    stop_bridge(state, "앱 종료")
    state.raw.drain()
    time.sleep(0.5)
    print("DTO Driver 종료 — 카메라·모델·작업자·RaceBox 브리지를 내렸다", flush=True)
    os._exit(0)


# ----------------------------------------------------------------------------- 웹
def make_handler(state: State, server_ref: dict):
    ui_html = (HERE / "ui.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):  # 콘솔 조용히
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass        # 브라우저가 폴링 요청을 끊은 것 — 로그에 트레이스백을 남길 일이 아니다

        def _json(self, obj):
            self._send(200, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _send_cacheable(self, body: bytes, ctype: str):
            """지도 타일용. _send 는 no-store 를 박아서 매번 다시 받는다 — 타일은 안 변한다."""
            try:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=604800")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _refuse_foreign(self) -> bool:
            """이 맥에서 이 앱 주소로 온 요청만 받는다. 아니면 403 을 보내고 True. **읽기(GET)·조작(POST) 둘 다** 맨 앞에서 부른다.

            포트를 127.0.0.1 에만 열어도 브라우저는 이 맥 안에 있어서, 열어 둔 다른 웹페이지가 여기로 요청을 보낼 수 있다.
            - Origin: 다른 사이트 페이지가 보낸 요청에 브라우저가 붙인다 → 이 맥 주소가 아니면 거절(녹화를 몰래 끄는 것 방지).
            - Host: 자기 도메인을 127.0.0.1 로 바꿔치기하는 수법(DNS 리바인딩)은 Origin 검사를 지나가지만 Host 에
              그 도메인이 남는다 → 거절(카메라 화면 · 위치 · 지난 경로를 읽어 가는 것 방지. 12/24 전에는 POST 에만 있었다).
            Origin 없는 요청(주소창 · RaceBox 브리지 · curl 같은 이 맥의 프로그램)은 그대로 받는다.
            """
            origin = self.headers.get("Origin")
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if (origin and origin != "null" and urllib.parse.urlsplit(origin).hostname not in ("127.0.0.1", "localhost", "::1")) \
                    or origin == "null" or (host and host not in ("127.0.0.1", "localhost", "[::1]")):
                self.send_error(403, "cross-origin request refused")
                return True
            return False

        def do_GET(self):
            if self._refuse_foreign():
                return
            path = self.path.split("?")[0]
            if path == "/":
                try:
                    body = (HERE / "ui.html").read_bytes()     # 매 요청마다 읽는다 — 화면을 고치면 새로고침만으로 반영
                except OSError:
                    body = ui_html
                self._send(200, body, "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(state.snapshot())
            elif path == "/api/traj":
                # 후보 궤적 전부 — 인식이 꺼져 있을 때 화면이 직접 그린다. /api/state 는 0.5초마다 오므로
                # 6 KB 짜리 이걸 거기 싣지 않고, 화면이 계획 번호가 바뀔 때만 따로 받아간다(탑뷰 PNG 와 같은 방식).
                with state.lock:
                    self._json({"id": state.plan["id"], "nav": state.plan["nav"],
                                "engine": state.plan["engine"], "trajectories": state.plan_cands})
            elif path == "/api/cameras":
                cams = list_cameras("refresh=1" in self.path)
                self._json({"cameras": cams, "current": state.source.spec,
                            "fallback": any("ffmpeg_index" in c for c in cams)})   # ffmpeg 순서면 번호를 못 믿는다
            elif path == "/frame.jpg":
                which = "analyzed"
                for w in ("live", "left", "right"):
                    if f"which={w}" in self.path:
                        which = w
                if which in ("left", "right"):          # 좌전·우전 카메라 — 화면에서 눈으로 맞추라고 내보낸다
                    src = state.aux.get(which)
                    frame = src.latest()[0] if src else None
                    body = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes() if frame is not None else b""
                    self._send(200 if body else 404, body, "image/jpeg")
                    return
                if which == "live":
                    frame, _, _ = state.source.latest()
                    body = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes() if frame is not None else b""
                else:
                    with state.lock:
                        body = state.analyzed_jpeg
                self._send(200 if body else 404, body, "image/jpeg")
            elif path == "/bev.png":
                with state.lock:
                    body = state.bev_png
                self._send(200 if body else 404, body, "image/png")
            elif path == "/occ.png":
                with state.lock:
                    body = state.occ_png
                self._send(200 if body else 404, body, "image/png")
            elif path == "/map.png":
                with state.lock:
                    body = state.map_png
                self._send(200 if body else 404, body, "image/png")
            elif path == "/cam.jpg":
                with state.lock:
                    body = state.cam_jpg
                self._send(200 if body else 404, body, "image/jpeg")
            elif path.startswith("/tile/"):
                try:
                    z, x, y = (int(v) for v in path[len("/tile/"):].removesuffix(".png").split("/"))
                    self._send_cacheable(fetch_tile(z, x, y), "image/png")
                except Exception:  # noqa: BLE001 — 인터넷이 없거나 범위 밖. 화면은 그 칸만 비운다
                    self._send(404, b"", "image/png")
            elif path == "/api/geocode":
                q = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "").get("q", [""])[0]
                if not q.strip():
                    return self._json({"ok": False, "error": "찾을 주소를 넣어라", "results": []})
                with state.lock:
                    near = ((state.plan["lat"], state.plan["lon"])
                            if state.plan["lat"] is not None else None)
                try:
                    return self._json({"ok": True, "results": geocode(q, near)})
                except Exception as exc:  # noqa: BLE001 — 인터넷이 없거나 서비스가 막혔다
                    return self._json({"ok": False, "results": [],
                                       "error": f"주소 검색 실패 ({type(exc).__name__}) — 인터넷이 되는지 본다"})
            elif path == "/api/track":
                with state.lock:
                    self._json({"track": state.track[-3000:], "lat": state.plan["lat"], "lon": state.plan["lon"],
                                "heading": state.plan["heading"], "num_sv": state.plan["num_sv"],
                                "h_acc": state.plan["h_acc"],
                                "age": round(time.time() - state.plan_pos_t, 1) if state.plan_pos_t else None,
                                "route": {k: v for k, v in state.route.items() if k != "steps"},
                                "nav": state.plan["nav"]})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self._refuse_foreign():
                return
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/quit":
                self._json({"ok": True})
                threading.Thread(target=shutdown, args=(state,), daemon=True).start()
                return
            if self.path == "/api/model":
                v = data.get("variant")
                if v in state.model_paths and Path(state.model_paths[v]).exists():
                    with state.lock:
                        changed = state.model_path != state.model_paths[v]
                        state.model_variant, state.model_path = v, state.model_paths[v]
                        if state.running and changed:       # 같은 모델을 다시 누르면 스레드가 재로드하지 않아 'loading' 이 안 풀린다
                            state.model_status = "loading"
                    save_settings(model_variant=v)
                    return self._json({"ok": True, "variant": v})
                return self._json({"ok": False, "error": f"모델 폴더가 없다: {state.model_paths.get(v, v)}"})
            if self.path == "/api/model-path":
                # 답변 모델 폴더를 화면에서 지정한다 — 처음 켰을 때 모델이 없으면 여기로 받는다. settings.json 에 남는다.
                v = str(data.get("variant", ""))
                if v not in state.model_paths:
                    return self._json({"ok": False, "error": f"모르는 정밀도: {v}"})
                raw = str(data.get("path", "")).strip().strip('"\'')
                why = check_model_dir(raw)
                if why:
                    return self._json({"ok": False, "error": why})
                full = str(Path(raw).expanduser())
                with state.lock:
                    state.model_paths[v] = full
                    # 지금 쓰는 쪽을 바꿨거나, 쓰던 폴더가 없으면(= 처음 켠 경우) 이걸로 갈아 끼운다. 로더가 5초 안에 집어 올린다
                    if state.model_variant == v or not Path(state.model_path).exists():
                        state.model_variant, state.model_path = v, full
                        state.model_status = "loading"
                        state.error = ""
                    paths, variant = dict(state.model_paths), state.model_variant
                save_settings(model_paths=paths, model_variant=variant)
                return self._json({"ok": True, "variant": v, "path": full})
            if self.path == "/api/aux-calib":
                # 좌전·우전 카메라의 화각·기울기·yaw (인식에 쓰인다)
                v = str(data.get("view", ""))
                with state.lock:
                    if v not in state.bev["aux_cal"]:
                        return self._json({"ok": False, "error": f"모르는 뷰: {v}"})
                    for key in ("fov", "pitch", "yaw"):
                        if key in data:
                            state.bev["aux_cal"][v][key] = float(data[key])
                    return self._json({"ok": True, "aux_cal": state.bev["aux_cal"]})
            if self.path == "/api/view-camera":
                # 좌전·우전 카메라 배정 (빈 spec 이면 끈다). 경로 계획에만 쓰인다.
                try:
                    view = str(data.get("view", ""))
                    name = state.set_aux(view, str(data.get("spec", "")))
                    remember_camera(view, state.aux.get(view))
                    return self._json({"ok": True, "view": view, "name": name})
                except Exception as exc:  # noqa: BLE001
                    return self._json({"ok": False, "error": f"{exc}"})
            if self.path == "/api/mode":
                # 카메라 1대 / 3대. 1대로 바꾸면 보조 카메라를 뗀다 — 화면과 모델이 보는 것이 같아야 한다
                cams = 3 if int(data.get("cams", 1)) == 3 else 1
                state.cams = cams
                save_settings(cams=cams)
                if cams == 1:
                    for view in ("left", "right"):
                        try:
                            state.set_aux(view, "")
                        except Exception:  # noqa: BLE001
                            pass
                return self._json({"ok": True, "cams": cams})
            if self.path == "/api/probe":
                # 진단: 지금 입력 말고 다른 카메라도 동시에 열리는지 (HTTP 스레드에서 바로 — 몇 초 걸린다)
                return self._json(probe_camera(int(data.get("index", 0)), float(data.get("seconds", 3.0))))
            if self.path == "/api/route":
                if data.get("clear"):
                    with state.lock:
                        state.route.update(on=False, dest=None, dest_name="", coords=[], steps=[],
                                           step_i=0, next_dist=None, next_text="", next_mod="",
                                           remain_m=0, arrived=False, error="")
                    return self._json({"ok": True, "route": {k: v for k, v in state.route.items() if k != "steps"}})
                if "auto_nav" in data:
                    with state.lock:
                        state.route["auto_nav"] = bool(data["auto_nav"])
                        if not state.route["auto_nav"]:
                            state.plan["nav"] = 0        # 손으로 되돌려 놓는다 — 껐는데 좌회전이 남아 있으면 안 된다
                    return self._json({"ok": True, "route": {k: v for k, v in state.route.items() if k != "steps"}})
                with state.lock:
                    src = (state.plan["lat"], state.plan["lon"])
                if src[0] is None:
                    return self._json({"ok": False, "error": "지금 위치를 모른다 — RaceBox 가 위성을 잡아야 경로를 낸다"})
                try:
                    r = osrm_route(src, (float(data["lat"]), float(data["lon"])))
                except Exception as exc:  # noqa: BLE001
                    return self._json({"ok": False, "error": f"{exc}"})
                with state.lock:
                    state.route.update(on=True, dest=[float(data["lat"]), float(data["lon"])],
                                       dest_name=str(data.get("name", ""))[:200],
                                       coords=r["coords"], steps=r["steps"], step_i=0,
                                       distance=r["distance"], duration=r["duration"],
                                       remain_m=r["distance"], arrived=False, error="")
                    advance_route(state, src[0], src[1])
                    out = {k: v for k, v in state.route.items() if k != "steps"}
                return self._json({"ok": True, "route": out})
            if self.path == "/api/raw":
                # 원본 녹화 켬/끔 (설정 띠). 켜면 디스크 부족으로 멈췄던 것도 다시 시도한다
                if "enabled" in data:
                    state.raw.set_enabled(bool(data["enabled"]))
                    print(f"원본 녹화 {'켬' if state.raw.enabled else '끔'} (화면)", flush=True)
                return self._json({"ok": True, "raw": state.raw.status()})
            if self.path == "/api/racebox":
                # 화면의 「브리지 켜기」. 떠 있던 것(멈춘 것 포함)을 내리고 앱 번들로 새로 연다 — start_bridge.
                if not state.args.racebox:
                    return self._json({"ok": False, "error": "--no-racebox 로 띄워서 브리지를 다루지 않는다"})
                if not BRIDGE_APP.is_dir():
                    return self._json({"ok": False, "error": "「RaceBox Bridge」 앱이 없다 — dto-driver/make_bridge_app.sh 로 만든다"})
                threading.Thread(target=start_bridge, args=(state, "화면의 브리지 켜기"), daemon=True).start()
                return self._json({"ok": True})
            if self.path == "/api/plan":
                with state.lock:
                    for key, cast in (("enabled", bool), ("nav", int), ("interval", float), ("samples", int)):
                        if key in data:
                            state.plan[key] = cast(data[key])
                    # 궤적을 그릴 모델. 바꾸면 alpamayo_loop 이 작업자를 올리거나 내린다(24GB).
                    if data.get("engine") in ("qwen", "alpamayo", "alpamayo2") and data["engine"] != state.plan["engine"]:
                        state.plan["engine"] = data["engine"]
                        # engine_status 도 그 자리에서 내린다. 안 내리면 **떠난 엔진의 'ready' 가 남아**
                        # 계획 루프가 아직 없는 새 작업자에게 바로 요청을 보내고, 화면에 1분 내내
                        # 「Connection refused」 가 뜬다 (2026-09-19, 1.5 → 2 Super 전환에서 실측).
                        # alpamayo_loop 이 새 작업자의 /health 를 보고 다시 ready 로 올린다.
                        state.plan.update(status="waiting", reasoning="", error="", engine_status="off", engine_need=[])
                    if data.get("speed_src") in ("manual", "gps", "video"):
                        if data["speed_src"] != state.plan["speed_src"]:
                            save_settings(speed_src=data["speed_src"])
                        state.plan["speed_src"] = data["speed_src"]
                        if data["speed_src"] == "video":
                            state.plan.update(speed_n=0, speed_spread=0.0)   # 새로 재는 동안 옛 표본 수를 안 남긴다
                    # RaceBox 브리지가 미는 GNSS 값. 브리지는 speed_src 를 건드리지 않는다 —
                    # 「직접」으로 쓰는 중에 모드를 뺏기지 않게, 속도는 gps 모드일 때만 받는다.
                    if data.get("gps_link"):
                        state.plan["gps_fix"] = bool(data.get("gps_fix"))
                        state.plan["num_sv"] = int(data.get("num_sv", state.plan["num_sv"]))
                        state.plan_link_t = time.time()
                        if "ble" in data:      # 1초 상태에만 있다(속도 전송엔 없다) — 머리글 RaceBox 칸
                            num = lambda k: None if data.get(k) is None else float(data[k])  # noqa: E731
                            state.plan["racebox"] = {
                                "ble": "connected" if data["ble"] == "connected" else "searching",
                                "hz": num("hz"), "battery": None if data.get("battery") is None else int(data["battery"]),
                                "charging": None if data.get("charging") is None else bool(data["charging"]),
                                "volts": num("volts"), "name": str(data.get("name") or "")[:60],
                                "error": str(data.get("error") or "")[:200]}
                        if data.get("speed") is not None and state.plan["speed_src"] == "gps":
                            state.plan["speed"] = max(0.0, float(data["speed"]))
                            state.plan_gps_t = time.time()
                    elif "speed" in data and data["speed"] is not None:      # 화면의 「직접」 칸
                        state.plan["speed"] = max(0.0, float(data["speed"]))
                        state.plan_gps_t = time.time()
                    # 위치(위·경도·방위)는 속도 모드와 상관없이 받는다 — 지도는 늘 찍는다.
                    if data.get("lat") is not None and data.get("lon") is not None:
                        state.plan["lat"] = float(data["lat"])
                        state.plan["lon"] = float(data["lon"])
                        for key in ("heading", "h_acc"):
                            if data.get(key) is not None:
                                state.plan[key] = float(data[key])
                        state.plan["num_sv"] = int(data.get("num_sv", 0))
                        state.plan_pos_t = time.time()
                        state.raw.racebox_sample(data, state.plan_pos_t)   # 원본 녹화: 받은 표본 전부(track.jsonl 은 5 m 마다 그대로)
                        spd = data.get("speed")
                        state.ego_track.append((state.plan_pos_t, state.plan["lat"], state.plan["lon"],
                                                float(data["heading"]) if data.get("heading") is not None else None,
                                                None if spd is None else max(0.0, float(spd))))
                        lat, lon = state.plan["lat"], state.plan["lon"]
                        prev = state.track[-1] if state.track else None
                        # 위도 1도 ≈ 111 km. 경도는 위도가 높을수록 좁아지니 cos 을 곱한다.
                        if prev is None or math.hypot((lat - prev[0]) * 111000,
                                                      (lon - prev[1]) * 111000 * math.cos(math.radians(lat))) > 5:
                            state.track.append([round(lat, 7), round(lon, 7)])
                            if len(state.track) > 20000:
                                del state.track[:5000]
                            # 지나온 길을 파일로도 남긴다 — 지도용 목록은 메모리에만 있어서 앱을 끄면 사라진다.
                            # 같은 길을 엔진 바꿔 두 번 달린 뒤 두 주행을 맞대려면 이 자취가 있어야 한다.
                            # 5 m 마다 한 줄이라 80 km 주행이 16000 줄쯤이다.
                            try:
                                with open(state.run_dir / "track.jsonl", "a") as tf:
                                    tf.write(json.dumps({"t": round(state.plan_pos_t, 2), "lat": round(lat, 7),
                                                         "lon": round(lon, 7), "speed": state.plan["speed"],
                                                         "heading": state.plan["heading"]}) + "\n")
                            except OSError:
                                pass
                        advance_route(state, lat, lon)
                    if not state.plan["enabled"]:
                        state.plan["status"] = "off"
                    elif state.plan["status"] in ("off", "stopped"):
                        state.plan["status"] = "waiting"
                return self._json({"ok": True, "plan": dict(state.plan)})
            if self.path == "/api/stop":
                stop_app(state)
                return self._json({"ok": True, "running": False})
            if self.path == "/api/start":
                try:
                    start_app(state)
                    self._json({"ok": True, "running": True, "name": state.source.name})
                except Exception as exc:  # noqa: BLE001
                    state.running = False
                    self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return
            if self.path == "/api/source":
                spec = str(data.get("source", "camera:auto"))
                if not state.running:
                    state.last_spec = resolve_source(spec)[0]   # 정지 중엔 다음 시작 때 쓸 카메라만 기억
                    return self._json({"ok": True, "source": state.last_spec, "name": resolve_source(spec)[1]})
                try:
                    name = state.switch_source(spec)
                    remember_camera("front", state.source)
                    self._json({"ok": True, "source": state.source.spec, "name": name})
                except Exception as exc:  # noqa: BLE001
                    self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return
            with state.lock:
                if self.path == "/api/question":
                    if "lang" in data and data["lang"] in QUESTIONS:
                        state.lang = data["lang"]
                        state.question = QUESTIONS[state.lang]
                        save_settings(lang=state.lang)
                    if data.get("question"):
                        state.question = str(data["question"])[:500]
                    if "max_tokens" in data:
                        state.max_tokens = max(8, min(400, int(data["max_tokens"])))
                    if "interval" in data:
                        state.interval = max(0.0, min(60.0, float(data["interval"])))
                elif self.path == "/api/pause":
                    state.paused = bool(data.get("paused", not state.paused))
                elif self.path == "/api/bev-vlm":          # 작업자 VLM 정밀도 전환 — 작업자 안에서 1~2초 갈아 끼운다
                    v = str(data.get("variant", ""))
                    if v not in ("mlx-bf16", "mlx-8bit", "mlx-4bit"):
                        return self._json({"ok": False, "error": f"모르는 정밀도 {v}"})
                    if state.bev_vlm_status == "loading":
                        return self._json({"ok": False, "error": "아직 바꾸는 중"})
                    state.bev_vlm_status = "loading"

                    def switch():
                        try:
                            req = urllib.request.Request(f"http://127.0.0.1:{state.args.bev_port}/vlm", data=json.dumps({"variant": v}).encode(),
                                                         headers={"Content-Type": "application/json"})
                            with urllib.request.urlopen(req, timeout=120) as r:
                                out = json.loads(r.read())
                            with state.lock:
                                if out.get("ok"):
                                    state.bev_vlm, state.bev_vlm_status = out["vlm"], "ready"
                                    save_settings(bev_vlm=out["vlm"])
                                else:
                                    state.bev_vlm_status = "error: " + str(out.get("error", ""))[:200]
                        except urllib.error.HTTPError as exc:
                            with state.lock:
                                state.bev_vlm_status = "error: " + (exc.read().decode(errors="replace")[:200] or str(exc))
                        except Exception as exc:  # noqa: BLE001
                            with state.lock:
                                state.bev_vlm_status = f"error: {type(exc).__name__}: {exc}"[:200]
                    threading.Thread(target=switch, daemon=True).start()
                    return self._json({"ok": True})
                elif self.path == "/api/rig":
                    # 가상 3대 리그 — 넓은 렌즈 하나를 좌전·전방·우전으로 나눠 **경로 계획에만** 넣는다.
                    if "on" in data:
                        state.rig["on"] = bool(data["on"])
                    for key, lo, hi in (("yaw", 0.0, 60.0), ("fov", 20.0, 110.0)):
                        if key in data:
                            state.rig[key] = min(max(float(data[key]), lo), hi)
                    save_settings(rig=dict(state.rig))
                    sync_rig(state, state.source)
                    for src in state.aux.values():
                        sync_rig(state, src)
                elif self.path == "/api/bev":
                    if "enabled" in data and bool(data["enabled"]) != state.bev["enabled"]:
                        # 인식을 켜고 끄는 것 = 작업자 프로세스를 올리고 내리는 것(bev_supervisor 가 한다).
                        # 적재가 10~20초라 여기서 상태를 먼저 바꿔 줘야 버튼이 죽은 것처럼 안 보인다.
                        state.bev["enabled"] = bool(data["enabled"])
                        state.bev.update(status="starting" if state.bev["enabled"] else "off", error="")
                    if data.get("view") in ("bev", "occ", "map", "cam"):      # 화면이 보는 그림 → 작업자가 그만큼만 계산
                        state.bev["view"] = data["view"]
                    if "occ" in data:
                        state.bev["occ"] = bool(data["occ"])
                    for key in ("fov", "height", "forward", "thr", "pitch", "raw_fov"):
                        if key in data:
                            state.bev[key] = float(data[key])
                    if data.get("lens") in LENS_FOV or data.get("lens") == "custom":
                        state.bev["lens"] = data["lens"]
                        if data["lens"] in DEWARP_LENSES:        # 어안 렌즈를 고르면 펴기도 같이 켠다
                            state.bev["dewarp"] = True
                    if "dewarp" in data:
                        state.bev["dewarp"] = bool(data["dewarp"])
                    # 원본 화각은 펴진 화각보다 넓어야 그림이 찬다(좁으면 가장자리가 검게 남는다)
                    state.bev["raw_fov"] = min(max(float(state.bev["raw_fov"]), float(state.bev["fov"]) + 1.0), 200.0)
                    cal_keys = ("lens", "fov", "height", "pitch", "dewarp", "raw_fov")
                    if any(k in data for k in cal_keys):
                        sync_dewarp(state, state.source)
                        sync_rig(state, state.source)
                        if state.source.kind == "camera":
                            # 보정값은 카메라 이름으로 저장 → 다음에 이 카메라를 열면 자동 적용
                            save_calib(state.source.name, {k: state.bev[k] for k in cal_keys})
                            state.bev["calib_from"] = "saved"
            self._json({"ok": True})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="camera:auto", help="camera:auto | camera:N | file:PATH | screen:N")
    parser.add_argument("--list-cameras", action="store_true", help="카메라 목록만 찍고 끝")
    parser.add_argument("--start", type=float, default=0.0, help="file: 시작 초")
    parser.add_argument("--model", default=str(HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-bf16"), help="답변 모델 bf16 (16비트)")
    parser.add_argument("--model-8bit", default=str(HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-8bit"),
                        help="답변 모델 8비트(MLX 양자화). 화면의 16/8비트 스위치로 실행 중에 바꾼다")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--lang", default="ko", choices=list(QUESTIONS))
    parser.add_argument("--question", default=None)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--interval", type=float, default=0.0, help="답 사이 최소 간격(초)")
    parser.add_argument("--width", type=int, default=1280, help="프레임 폭 (모델 입력·화면)")
    parser.add_argument("--no-bev", dest="bev", action="store_false", help="3D 맵(BEV) 작업자를 띄우지 않는다")
    parser.add_argument("--no-racebox", dest="racebox", action="store_false",
                        help="RaceBox 브리지를 띄우지도 내리지도 않는다 — RaceBox 가 없거나, 시험용으로 앱을 하나 더 띄울 때")
    parser.add_argument("--bev-port", type=int, default=8791)
    parser.add_argument("--camera-fov", type=float, default=69.0, help="카메라 수평 화각(도) — 아이폰 메인 ≈ 69, 맥북 ≈ 65")
    parser.add_argument("--camera-height", type=float, default=1.3, help="카메라 높이(m) — 대시보드 거치 ≈ 1.2~1.4")
    parser.add_argument("--camera-forward", type=float, default=1.7, help="자차 원점에서 카메라까지 앞으로(m)")
    parser.add_argument("--camera-pitch", type=float, default=0.0, help="카메라 기울기(도, + 가 아래를 향함). 카메라 입력은 calib.json 저장값이 우선")
    parser.add_argument("--bev-thr", type=float, default=0.25, help="검출 상자 점수 문턱")
    parser.add_argument("--bev-backend", choices=("mlx", "torch"), default="mlx",
                        help="인식 헤드 실행기. mlx(기본)=3D 합성곱이 torch MPS 의 1/3 시간, torch=예전 경로")
    parser.add_argument("--bev-dtype", choices=("bfloat16", "float32"), default="bfloat16",
                        help="MLX 헤드 정밀도. float32 는 torch fp32 와 같은 결과(약 15%% 느림)")
    parser.add_argument("--bev-vlm", choices=("mlx-bf16", "mlx-8bit", "mlx-4bit", "torch"), default="mlx-bf16",
                        help="작업자의 VLM(탭·추론 문장·플래너). mlx 면 torch VLM 을 안 올린다(메모리 −9GB). 폴더는 --model/--model-8bit 와 같다")
    parser.add_argument("--plan-interval", type=float, default=2.0, help="경로 계획 사이 간격(초) — 한 번에 1.4~2.2초 걸린다. 9/17 사용자 지시로 6→2(10초 간격이면 48분에 커브 표본 1건)")
    parser.add_argument("--plan-samples", type=int, default=6, help="한 번에 뽑는 궤적 후보 수 (퍼짐이 곧 모델의 망설임)")
    parser.add_argument("--planner-engine", choices=("qwen", "alpamayo", "alpamayo2"), default="qwen",
                        help="궤적을 누가 그리나. qwen=앱 기본 플래너(탑뷰 작업자에 얹힘) · "
                             "alpamayo=NVIDIA Alpamayo 1.5(10B, 별도 프로세스 24GB, 고를 때만 뜬다). "
                             "탑뷰·점유·지도는 어느 쪽이든 Qwen-Drive 가 만든다")
    parser.add_argument("--alpamayo-port", type=int, default=8792)
    parser.add_argument("--alpamayo-mlx-vlm", default=str(Path.home() / "Projects/alpamayo-mac/a15-mlx-4bit/vlm"),
                        help="1.5 의 VLM 을 MLX 판으로 갈아 끼운다(다리). 빈 값이면 torch 로 통째 올린다")
    parser.add_argument("--alpamayo2-port", type=int, default=8793)
    parser.add_argument("--alpamayo2-vlm", default=str(Path.home() / "Projects/alpamayo-mac/a2-mlx-4bit/vlm"),
                        help="A2(34B) 의 MLX 변환 VLM. A2 는 torch 로 통째 못 올려 이 경로가 필수다")
    parser.add_argument("--alpamayo2-expert", default=str(Path.home() / "Projects/alpamayo-mac/a2-mlx-4bit/expert/weights.safetensors"))
    parser.add_argument("--alpamayo-model", default="nvidia/Alpamayo-1.5-10B")
    parser.add_argument("--alpamayo-vlm-config", default=None,
                        help="gated 인 nvidia/Cosmos-Reason2-8B 승인 전이면 공개 동일본을 준다 "
                             "(Qwen/Qwen3-VL-8B-Instruct — config·tokenizer md5 동일 확인)")
    parser.add_argument("--mlx-cache-gb", type=int, default=4,
                        help="이 프로세스의 MLX 버퍼 캐시 한도(GB). 0 = 한도 없음(MLX 기본 — 혼자 50GB 넘게 붙든다)")
    parser.add_argument("--gpu-share", choices=("alternate", "parallel"), default="alternate",
                        help="답변과 탑뷰의 GPU 사용: alternate=번갈아 하나씩(각자 혼자일 때 속도), parallel=동시에(둘 다 느려짐)")
    args = parser.parse_args()

    if args.list_cameras:
        for c in list_cameras():
            print(f"[{c['index']}] {c['name']}")
        return

    if args.source == "camera:auto":
        spec = saved_camera_spec("front")   # 지난번에 고른 전방 카메라가 꽂혀 있으면 그것 (번호가 바뀌어도 uid 로 찾는다)
        if spec:
            args.source = spec
    source = open_source(args.source, args.start, args.width, main_thread=True)
    state = State(args, source)
    apply_camera_calib(state, source)      # 카메라면 저장된 보정값 또는 렌즈 기본값(아이폰 메인 1× 72° / 맥북 65°)
    if source.kind == "camera" and not load_settings().get("front"):
        remember_camera("front", source)  # 자동으로 고른 카메라도 남긴다 — 끊겼다 돌아올 때 uid 로 다시 찾으려면
    restore_aux(state)                     # 3대 모드면 좌전·우전도 지난번 것으로
    # 포트를 먼저 확정한다 — 스레드들이 같은 값을 봐야 한다.
    taken = {args.port, args.bev_port, args.alpamayo_port, args.alpamayo2_port}
    # --no-bev 로 시작해도 포트는 확정해 둔다 — 화면에서 인식을 켜면 그 자리에 작업자를 띄운다
    args.bev_port = resolve_port(args.bev_port, "bev_worker.py", "탑뷰", taken - {args.bev_port})
    taken.add(args.bev_port)
    args.alpamayo_port = resolve_port(args.alpamayo_port, "alpamayo_worker.py", "Alpamayo 1.5",
                                      taken - {args.alpamayo_port})
    taken.add(args.alpamayo_port)
    args.alpamayo2_port = resolve_port(args.alpamayo2_port, "alpamayo2_worker.py", "Alpamayo 2",
                                       taken - {args.alpamayo2_port})
    threading.Thread(target=inference_loop, args=(state, args.model), daemon=True).start()
    # 감독은 인식이 꺼져 있어도 띄운다 — 화면에서 켜면 그때 작업자를 올린다(alpamayo_loop 과 같은 꼴).
    threading.Thread(target=bev_supervisor, args=(state, args.bev_port), daemon=True).start()
    # 계획 루프는 **탑뷰와 무관하게 띄운다.** Alpamayo 는 자기 작업자를 쓰므로 탑뷰를 꺼도 계획이 나와야
    # 한다(--no-bev 로 메모리를 비우는 구성이 그래서 가능해진다). Qwen 플래너를 고르면 이 루프가
    # bev_ready 를 기다리므로 탑뷰가 꺼져 있으면 그냥 대기한다 — 해로울 게 없다.
    threading.Thread(target=plan_loop, args=(state, args.bev_port), daemon=True).start()
    # 엔진 관리자 — Alpamayo 를 고르면 작업자를 올리고 떠나면 내린다. 안 고르면 아무것도 안 한다.
    threading.Thread(target=alpamayo_loop, args=(state, args.alpamayo_port), daemon=True).start()
    threading.Thread(target=speed_loop, args=(state,), daemon=True).start()   # CPU 만 쓴다 — 탑뷰를 꺼도 돈다
    threading.Thread(target=camera_watchdog, args=(state,), daemon=True).start()
    server_ref: dict = {}
    server = QuietHTTPServer(("127.0.0.1", args.port), make_handler(state, server_ref))
    server_ref["server"] = server
    print(f"DTO Driver — http://127.0.0.1:{args.port}  (입력 {source.name} [{source.spec}], 3D 맵 {'켜짐' if args.bev else '꺼짐'}, 기록 {state.run_dir})", flush=True)
    # kill(SIGTERM) 로 내려도 작업자를 같이 내린다. 핸들러가 없으면 파이썬은 그 자리에서 죽고
    # finally 도 안 돌아, 자식 작업자만 살아남아 포트를 잡는다 — 그게 다음 실행의 탑뷰를 죽였다.
    signal.signal(signal.SIGTERM, lambda *_: shutdown(state))
    # RaceBox 브리지 — 서버가 포트를 잡은 뒤에 연다(브리지가 곧바로 상태를 민다). 전에는 run.sh 가 열기만 하고
    # 아무도 안 내려서, 앱이 꺼진 뒤에도 밤새 돌았다.
    threading.Thread(target=start_bridge, args=(state, "앱 시작"), daemon=True).start()
    threading.Thread(target=bridge_supervisor, args=(state,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.quitting = True
        state.source.stop.set()
        proc = state.bev_proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
        stop_bridge(state, "앱 종료 (Ctrl+C)")
        state.raw.drain()
        os._exit(0)   # Ctrl+C 도 같은 이유로 정리를 건너뛴다 (데몬 스레드 + 인터프리터 정리 = 크래시 리포트)


if __name__ == "__main__":
    main()
