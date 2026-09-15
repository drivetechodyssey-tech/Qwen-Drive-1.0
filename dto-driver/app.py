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
import re
import signal
import subprocess
import threading
import time
import zlib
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
    ("custom", "직접 입력", None),
]
LENS_FOV = {k: f for k, _, f in LENS_PRESETS if f}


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
    return "iphone-1x" if "iphone" in source_name.lower() else "macbook"


def apply_camera_calib(state: "State", source) -> None:
    """카메라를 열거나 바꿀 때: 이 카메라 이름으로 저장된 보정값이 있으면 그걸, 없으면 장치 종류별 렌즈 기본값을 화각에 넣는다.
    파일·화면 입력은 건드리지 않는다(사용자가 준 값 유지)."""
    if getattr(source, "kind", "") != "camera":
        return
    saved = load_calib().get(source.name)
    with state.lock:
        if saved:
            state.bev.update({k: saved[k] for k in ("lens", "fov", "height", "pitch") if k in saved})
            state.bev["calib_from"] = "saved"
        else:
            lens = default_lens(source.name)
            state.bev.update(lens=lens, fov=LENS_FOV[lens], pitch=0.0)   # 기울기는 거치대마다 다르니 0 부터; 높이는 유지
            state.bev["calib_from"] = "default"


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
        self.frame = None          # BGR ndarray
        # 경로 계획은 0.5초 간격 4장(t-1.5s ~ t-0s)을 요구한다. 30fps 를 다 들고 있으면 메모리가 아까워
        # 0.5초마다 한 장씩만 남긴다 (4장 ≈ 11MB).
        self.history: deque = deque(maxlen=4)
        self.last_kept = 0.0
        # 속도 추정용 기준 프레임. 30fps 인접 프레임은 이동이 0.2 m 남짓이라 픽셀 변위가 작다 —
        # 0.15초쯤 벌어진 짝이 광류에 알맞다.
        self.speed_ref = None
        self.frame_id = 0
        self.frame_time = 0.0
        self.fps_measured = 0.0
        self.error = ""
        self.frozen_since = 0.0    # 같은 그림이 계속 오기 시작한 시각 — 연속성 카메라가 일시정지되면 카운터는 돌고 그림만 멈춘다
        self._sig, self._sig_t = None, 0.0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _publish(self, frame):
        h, w = frame.shape[:2]
        if w > self.width:
            frame = cv2.resize(frame, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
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
                self.history.append((frame, now))
                self.last_kept = now
            if self.speed_ref is None or now - self.speed_ref[1] >= 0.15:
                self.speed_pair = (self.speed_ref, (frame, now)) if self.speed_ref else None
                self.speed_ref = (frame, now)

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

    def recent_four(self):
        """오래된 것부터 4장. 아직 1.5초가 안 찼으면 가장 오래된 것으로 앞을 채운다(학습 때의 history_padding 과 같은 처리)."""
        with self.lock:
            frames = list(self.history)
        if not frames:
            return None, 0.0
        while len(frames) < 4:
            frames.insert(0, frames[0])
        return [f for f, _ in frames], frames[-1][1]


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
        avail = [k for k, v in self.model_paths.items() if Path(v).exists()]     # 있는 폴더만 후보 (순서: bf16 → 8bit)
        want = saved.get("model_variant", "bf16")
        self.model_variant = want if want in avail else (avail[0] if avail else "bf16")
        self.model_path = self.model_paths[self.model_variant]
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
                    # 좌전·우전은 화각·기울기·yaw 를 따로 준다(높이·전방거리는 같은 차라 전방 값을 쓴다).
                    # yaw 는 차 기준 좌우 회전, + 가 왼쪽 — 데모(nuplan)의 좌전·우전이 ±55° 다.
                    "aux_cal": {"left": {"fov": args.camera_fov, "pitch": args.camera_pitch, "yaw": 55.0},
                                "right": {"fov": args.camera_fov, "pitch": args.camera_pitch, "yaw": -55.0}}}
        # 경로 계획(Planning Expert). 카메라 한 대라 좌·우회전에서 크게 틀린다 — warn 을 화면에 띄운다.
        self.plan = {"enabled": False, "status": "off", "id": 0, "nav": 0, "speed": 0.0, "speed_src": "manual",
                     "speed_age": None, "interval": args.plan_interval, "samples": args.plan_samples,
                     "reasoning": "", "text": "", "distance": 0.0, "spread": 0.0, "latency": 0.0, "error": "",
                     "speed_n": 0, "speed_spread": 0.0, "real_views": ["front"]}
        # 좌전·우전 카메라(있으면). 경로 계획에만 쓴다 — 탑뷰(인식)와 답변은 전방 한 대로 돈다.
        self.aux: dict = {"left": None, "right": None}          # view → Source | None
        self.plan_traj = []        # 채택 궤적 [50, 3] — 화면 눈금용
        self.plan_gps_t = 0.0
        self.bev_png = b""
        self.occ_png = b""         # 3D 점유(복셀) 그림 — 화면이 3D 점유 뷰일 때만 온다
        self.map_png = b""         # 지도 분할 그림 — 같은 프레임
        self.cam_jpg = b""         # 상자를 얹은 카메라 프레임 — 같은 프레임
        self.bev_proc = None
        # GPU 순번 — 답변(mlx-vlm)과 탑뷰(PyTorch)가 같은 GPU 를 동시에 쓰면 둘 다 느려진다(탑뷰 지연 6~7초).
        # alternate 면 한 번에 하나만: 각자 혼자일 때 시간으로 끝나고, 프레임은 순번을 얻은 뒤 잡아 지연에 대기가 안 섞인다.
        self.gpu = TurnLock() if args.gpu_share == "alternate" else nullcontext()

    def snapshot(self):
        source = self.source
        _, live_id, live_time = source.latest()
        with self.lock:
            return {
                "model_status": self.model_status, "paused": self.paused, "quitting": self.quitting, "running": self.running,
                "model_variant": self.model_variant, "model_variants": {k: Path(v).exists() for k, v in self.model_paths.items()},
                "lang": self.lang, "question": self.question,
                "max_tokens": self.max_tokens, "interval": self.interval, "answer": self.answer, "answer_id": self.answer_id,
                "analyzed_frame_id": self.analyzed_frame_id, "latency": round(self.latency, 2), "gen_s": round(self.gen_s, 2),
                "prompt_tokens": self.prompt_tokens, "generation_tokens": self.generation_tokens, "gen_tps": round(self.gen_tps, 1),
                "history": self.history[-20:], "cycles": self.cycles, "error": self.error or source.error,
                "source": source.spec, "source_name": source.name, "live_frame_id": live_id, "live_fps": round(source.fps_measured, 1), "live_frozen": source.frozen_s(),
                "live_age": round(time.time() - live_time, 1) if live_time else None, "run_dir": str(self.run_dir),
                "bev": dict(self.bev), "lens_presets": LENS_PRESETS, "cams": self.cams,
                "plan": dict(self.plan, speed_age=round(time.time() - self.plan_gps_t, 1) if self.plan_gps_t else None),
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


# ----------------------------------------------------------------------------- 정지 / 다시 시작
def stop_app(state: "State"):
    """카메라·모델·탑뷰 작업자를 내린다. 웹 서버는 남아서 '다시 시작' 을 받는다."""
    state.running = False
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
        state.bev.update(status="stopped" if state.args.bev else "off", error="")
        state.plan.update(status="stopped" if state.plan["enabled"] else "off", error="")


def start_app(state: "State"):
    """정지 상태에서 카메라·모델·작업자를 다시 올린다 (HTTP 스레드에서 호출)."""
    if state.running:
        return
    state.running = True
    with state.lock:
        state.model_status = "loading"
        state.error = ""
        if state.args.bev:
            state.bev.update(status="starting", error="")
    state.source = open_source(state.last_spec, state.args.start, state.args.width, main_thread=False)
    restore_aux(state)
    # 답변 스레드는 이미 살아 있다(모델만 다시 올린다). 탑뷰 작업자 연결 스레드만 새로 띄운다.
    if state.args.bev:
        threading.Thread(target=bev_supervisor, args=(state, state.args.bev_port), daemon=True).start()
        threading.Thread(target=plan_loop, args=(state, state.args.bev_port), daemon=True).start()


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
def free_bev_port(port: int) -> bool:
    """남아 있는 옛 작업자가 포트를 잡고 있으면 걷어낸다.

    앱을 kill 로 내리거나 강제 종료하면 자식 작업자가 고아로 남아 이 포트를 계속 잡는다. 그러면 새
    작업자가 server_bind 에서 「Address already in use」 로 죽고, 앱은 멀쩡한데 탑뷰만 조용히
    사라진다 (2026-09-14·15 두 번). 우리 bev_worker.py 인 것만 내린다 — 남의 포트는 안 건드린다.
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
        if "bev_worker.py" not in cmd:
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


def bev_supervisor(state: State, port: int):
    """작업자가 죽으면 다시 띄운다.

    작업자는 앱과 다른 프로세스(다른 .venv, PyTorch/MLX)라 혼자 죽을 수 있다. 예전에는 한 번 죽으면
    앱을 통째로 다시 켜는 수밖에 없었는데, 주행 중에 제일 하기 싫은 일이 그것이다.
    """
    fails = 0
    while state.running and not state.quitting:
        started = time.time()
        bev_loop(state, port)
        if state.quitting or not state.running:
            return
        # 30초 넘게 살았으면 「잘 돌던 것이 죽은 것」 — 곧바로 다시 띄운다. 뜨자마자 죽으면 간격을 벌린다
        fails = 1 if time.time() - started > 30 else fails + 1
        if fails > 5:
            with state.lock:
                state.bev.update(status="error", error=(state.bev.get("error") or "")
                                 + " · 다섯 번 다시 띄워도 안 돼 멈춘다 (앱을 다시 켠다)")
            print("탑뷰 작업자를 다섯 번 다시 띄워도 안 된다 — 멈춘다", flush=True)
            return
        wait = min(2 ** fails, 30)
        with state.lock:
            state.bev.update(status="starting", error=f"작업자가 멈췄다 — {wait}초 뒤 다시 띄운다 ({fails}번째)")
        print(f"탑뷰 작업자가 멈췄다 — {wait}초 뒤 다시 띄운다 ({fails}번째)", flush=True)
        for _ in range(wait * 2):
            if state.quitting or not state.running:
                return
            time.sleep(0.5)


def bev_loop(state: State, port: int):
    """`.venv` 의 bev_worker.py 를 자식 프로세스로 띄우고, 새 프레임을 보내 탑뷰 PNG 를 받아온다."""
    venv_python = HERE.parent / ".venv" / "bin" / "python"
    if not venv_python.exists():
        with state.lock:
            state.bev.update(status="error", error=f"{venv_python} 가 없다 — 인식 헤드용 .venv 를 먼저 만든다 (README)")
        return
    free_bev_port(port)        # 고아가 잡고 있으면 걷어낸다 — 안 그러면 새 작업자가 bind 에서 죽는다
    proc = subprocess.Popen([str(venv_python), str(HERE / "bev_worker.py"), "--port", str(port)], cwd=HERE.parent,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    state.bev_proc = proc
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 180
    while time.time() < deadline and not state.quitting and state.running:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                h = json.loads(r.read())
            if h.get("status") == "ready":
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
        if state.running and not state.quitting:
            with state.lock:
                state.bev.update(status="error", error="작업자가 180초 안에 준비되지 않았다")
        proc.terminate()
        return
    with state.lock:
        state.bev["status"] = "ready"
    last = (None, -1)
    while proc.poll() is None and not state.quitting and state.running:
        with state.lock:
            enabled, fov, height, forward, thr = state.bev["enabled"], state.bev["fov"], state.bev["height"], state.bev["forward"], state.bev["thr"]
            view, occ_on, pitch = state.bev["view"], state.bev["occ"], state.bev["pitch"]
        source = state.source
        if not enabled:
            time.sleep(0.1)
            continue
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
                req = urllib.request.Request(f"{base}/infer?thr={thr}&view={view}&occ={1 if occ_on else 0}",
                                             data=json.dumps({"cams": cams}).encode(),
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
                                        "objects": state.bev["objects"], "occ_cells": state.bev["occ_cells"], "latency": state.bev["latency"]}, ensure_ascii=False) + "\n")
            else:
                state.bev["error"] = err
    if proc.poll() is None:            # 정지로 빠져나온 경우: 작업자를 내린다
        proc.terminate()
    elif not state.quitting and state.running:
        with state.lock:
            state.bev.update(status="error", error="작업자 종료: " + (proc.stderr.read() or "")[-400:])
    state.bev_proc = None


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
def plan_loop(state: State, port: int):
    """탑뷰 작업자에게 프레임 4장(1.5초)을 보내 5초 앞 궤적을 받아온다.

    작업자는 bev_loop 이 띄운 그 프로세스다 — 플래너(2.1GB)는 같은 VLM 위에 얹혀 있어 따로 띄우지 않는다.
    궤적은 작업자가 다음 탑뷰 그림에 직접 겹쳐 그리므로, 여기서 받는 건 숫자와 판단 문장뿐이다.
    """
    base = f"http://127.0.0.1:{port}"
    while not state.quitting and state.running:
        with state.lock:
            p = dict(state.plan)
            bev_ready = state.bev.get("status") == "ready"
        if not p["enabled"]:
            time.sleep(0.3)
            continue
        if not bev_ready:                     # 작업자를 bev_loop 이 올리는 중 — 기다린다
            with state.lock:
                state.plan["status"] = "waiting"
            time.sleep(0.5)
            continue
        source = state.source
        frames, frame_time = source.recent_four()
        if not frames:
            time.sleep(0.3)
            continue

        def encode(fs):
            out = []
            for f in fs:
                _, jpeg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])
                out.append(base64.b64encode(jpeg.tobytes()).decode())
            return out

        views = {"front": encode(frames)}
        for view, src in state.aux.items():            # 좌전·우전이 붙어 있으면 그 화면도 보낸다
            aux_frames = src.recent_four()[0] if src else None
            views[view] = encode(aux_frames) if aux_frames else None
        body = json.dumps({"views": views, "speed": p["speed"], "nav": p["nav"],
                           "samples": p["samples"], "reasoning": True}).encode()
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
            if err:
                state.plan.update(status="error", error=err)
            else:
                state.plan_traj = out.get("trajectories", [[]])[0]
                n = state.plan["id"] + 1
                state.plan.update(status="ready", id=n, error="", reasoning=out.get("reasoning", ""),
                                  distance=out.get("distance", 0.0), spread=out.get("spread", 0.0),
                                  real_views=out.get("real_views", ["front"]),
                                  latency=round(time.time() - frame_time, 2))
                with open(state.run_dir / "plan.jsonl", "a") as f:
                    f.write(json.dumps({"t": datetime.now().isoformat(timespec="seconds"), "id": n,
                                        "nav": p["nav"], "speed": p["speed"], "speed_src": p["speed_src"],
                                        "real_views": out.get("real_views", ["front"]),
                                        "reasoning": out.get("reasoning", ""), "distance": out.get("distance"),
                                        "spread": out.get("spread"), "worker_s": out.get("latency"),
                                        "trajectory": out.get("trajectories", [[]])[0]}, ensure_ascii=False) + "\n")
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
    proc = state.bev_proc
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    time.sleep(0.5)
    print("DTO Driver 종료 — 카메라·모델·작업자를 내렸다", flush=True)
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

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                try:
                    body = (HERE / "ui.html").read_bytes()     # 매 요청마다 읽는다 — 화면을 고치면 새로고침만으로 반영
                except OSError:
                    body = ui_html
                self._send(200, body, "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(state.snapshot())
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
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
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
            if self.path == "/api/plan":
                with state.lock:
                    for key, cast in (("enabled", bool), ("nav", int), ("interval", float), ("samples", int)):
                        if key in data:
                            state.plan[key] = cast(data[key])
                    if data.get("speed_src") in ("manual", "gps", "video"):
                        state.plan["speed_src"] = data["speed_src"]
                        if data["speed_src"] == "video":
                            state.plan.update(speed_n=0, speed_spread=0.0)   # 새로 재는 동안 옛 표본 수를 안 남긴다
                    if "speed" in data and data["speed"] is not None:
                        state.plan["speed"] = max(0.0, float(data["speed"]))
                        state.plan_gps_t = time.time()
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
                elif self.path == "/api/bev":
                    if "enabled" in data:
                        state.bev["enabled"] = bool(data["enabled"])
                    if data.get("view") in ("bev", "occ", "map", "cam"):      # 화면이 보는 그림 → 작업자가 그만큼만 계산
                        state.bev["view"] = data["view"]
                    if "occ" in data:
                        state.bev["occ"] = bool(data["occ"])
                    for key in ("fov", "height", "forward", "thr", "pitch"):
                        if key in data:
                            state.bev[key] = float(data[key])
                    if data.get("lens") in LENS_FOV or data.get("lens") == "custom":
                        state.bev["lens"] = data["lens"]
                    if any(k in data for k in ("fov", "height", "pitch", "lens")) and state.source.kind == "camera":
                        # 보정값은 카메라 이름으로 저장 → 다음에 이 카메라를 열면 자동 적용
                        save_calib(state.source.name, {k: state.bev[k] for k in ("lens", "fov", "height", "pitch")})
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
    parser.add_argument("--bev-port", type=int, default=8791)
    parser.add_argument("--camera-fov", type=float, default=69.0, help="카메라 수평 화각(도) — 아이폰 메인 ≈ 69, 맥북 ≈ 65")
    parser.add_argument("--camera-height", type=float, default=1.3, help="카메라 높이(m) — 대시보드 거치 ≈ 1.2~1.4")
    parser.add_argument("--camera-forward", type=float, default=1.7, help="자차 원점에서 카메라까지 앞으로(m)")
    parser.add_argument("--camera-pitch", type=float, default=0.0, help="카메라 기울기(도, + 가 아래를 향함). 카메라 입력은 calib.json 저장값이 우선")
    parser.add_argument("--bev-thr", type=float, default=0.25, help="검출 상자 점수 문턱")
    parser.add_argument("--plan-interval", type=float, default=6.0, help="경로 계획 사이 간격(초) — 한 번에 4~5초 걸린다")
    parser.add_argument("--plan-samples", type=int, default=6, help="한 번에 뽑는 궤적 후보 수 (퍼짐이 곧 모델의 망설임)")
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
    threading.Thread(target=inference_loop, args=(state, args.model), daemon=True).start()
    if args.bev:
        threading.Thread(target=bev_supervisor, args=(state, args.bev_port), daemon=True).start()
        threading.Thread(target=plan_loop, args=(state, args.bev_port), daemon=True).start()
    threading.Thread(target=speed_loop, args=(state,), daemon=True).start()   # CPU 만 쓴다 — 탑뷰를 꺼도 돈다
    threading.Thread(target=camera_watchdog, args=(state,), daemon=True).start()
    server_ref: dict = {}
    server = QuietHTTPServer(("127.0.0.1", args.port), make_handler(state, server_ref))
    server_ref["server"] = server
    print(f"DTO Driver — http://127.0.0.1:{args.port}  (입력 {source.name} [{source.spec}], 3D 맵 {'켜짐' if args.bev else '꺼짐'}, 기록 {state.run_dir})", flush=True)
    # kill(SIGTERM) 로 내려도 작업자를 같이 내린다. 핸들러가 없으면 파이썬은 그 자리에서 죽고
    # finally 도 안 돌아, 자식 작업자만 살아남아 포트를 잡는다 — 그게 다음 실행의 탑뷰를 죽였다.
    signal.signal(signal.SIGTERM, lambda *_: shutdown(state))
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
        os._exit(0)   # Ctrl+C 도 같은 이유로 정리를 건너뛴다 (데몬 스레드 + 인터프리터 정리 = 크래시 리포트)


if __name__ == "__main__":
    main()
