#!/usr/bin/env python3
"""RaceBox(BLE) 의 GNSS 속도를 DTO Driver 의 자차 속도로 꽂는 다리.

맥북에는 GNSS 수신기가 없다. 그래서 화면의 「속도 · GPS」는 브라우저 위치 서비스, 곧
Wi-Fi 삼각측량이고 — 실내나 정차 중에는 비어 있고 차 안에서도 아이폰만 못하다(앱 툴팁 그대로).
이 다리는 그 자리에 RaceBox 의 실제 GNSS 속도를 넣는다.

    RaceBox ──BLE 25 Hz──▶ 이 프로그램 ──POST /api/plan──▶ DTO Driver

앱과는 /api/plan 하나로만 이야기한다 (app.py 의 do_POST). 두 가지를 민다:

    속도·위치  --rate Hz, 위성을 잡았을 때만 → 화면 「속도 · RaceBox」 가 「N초 전」과 함께 쓴다
    상태       1초에 한 번, 블루투스가 붙었든 아니든 → 머리글 RaceBox 칸 (블루투스·위성·배터리)

켜고 끄는 건 앱이 한다. 앱이 시작·「다시 시작」 할 때 이 앱 번들을 열고, 「정지」·「완전 종료」 때
SIGTERM 으로 내린다. 앱이 죽어서 그걸 못 하면 이쪽이 알아챈다 — 앱 포트가 --app-timeout 초 동안
닫혀 있으면 스스로 끝낸다. 2026-09-16 에 앱이 꺼진 뒤에도 7시간 동안 RaceBox 를 붙잡고 닫힌 포트에
12만 번 보내던 것을 막는 두 겹이다.

## 프로토콜 출처

바이트 자리는 추측이 아니라 공개 구현 lademeister/ESP32-RaceBox 의 파싱부와 한 줄씩 대조했다
(ESP32_RaceBox_BLE_client.ino 의 parse_RaceBox_Data_Message_payload). 그 구현이 파싱하지 않는
마지막 6바이트(회전각속도)만 규격 잔여분으로 추정해 읽는다 — 쓰지는 않고 로그에만 남긴다.

    프레임:  B5 62 | class(1) | id(1) | len(2,LE) | payload(len) | CK_A | CK_B
    체크섬:  8비트 Fletcher, 바이트 [2 : 6+len] 구간
    실시간:  class 0xFF, id 0x01, payload 80 바이트

## 실행

    .venv-racebox/bin/python dto-driver/racebox_bridge.py --dry-run     # 붙는지만 본다
    .venv-racebox/bin/python dto-driver/racebox_bridge.py --log drive.csv

터미널에서 바로 돌리면 macOS 가 블루투스를 막는다(TCC). 권한은 「실행한 프로그램」에 붙으므로
터미널에 블루투스 권한을 주거나, make_bridge_app.sh 로 만든 «RaceBox Bridge.app» 으로 띄운다.
카메라 권한을 DTO Driver.app 에 붙였던 것과 같은 방식이다.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import signal
import struct
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from bleak import BleakClient, BleakScanner
from bleak.backends.characteristic import BleakGATTCharacteristic
from bleak.backends.device import BLEDevice

# ----------------------------------------------------------------------------- 프로토콜
# RaceBox 는 Nordic UART Service 를 쓴다. TX 가 기기→맥 방향(notify)이고, RX 는 명령을 보낼 때
# 쓰는데 실시간 데이터만 받는 이 다리는 RX 를 건드리지 않는다(기기는 켜지면 알아서 흘려보낸다).
UART_SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
UART_TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

FRAME_HEAD = b"\xb5\x62"
CLASS_RACEBOX = 0xFF
ID_LIVE_DATA = 0x01
MAX_FRAME = 512          # 규격 상한. 이걸 넘는 길이가 나오면 헤더를 잘못 잡은 것이다

# 80바이트 페이로드. 자리는 ESP32 참조 구현의 오프셋에서 헤더 6바이트를 뺀 값이다.
#   iTOW 0 · year 4 · month 6 · day 7 · hour 8 · min 9 · sec 10 · validity 11
#   timeAcc 12 · nanos 16 · fixStatus 20 · fixFlags 21 · dtFlags 22 · numSV 23
#   lon 24 · lat 28 · wgsAlt 32 · mslAlt 36 · hAcc 40 · vAcc 44
#   speed 48 · heading 52 · speedAcc 56 · headingAcc 60 · pdop 64 · llFlags 66 · batt 67
#   gX 68 · gY 70 · gZ 72 · (rotX 74 · rotY 76 · rotZ 78 — 참조 구현 미파싱, 규격 잔여분)
LIVE = struct.Struct("<IHBBBBBBIiBBBBiiiiIIIIIIHBBhhhhhh")
assert LIVE.size == 80, LIVE.size

FIELDS = (
    "itow year month day hour minute second validity time_acc nanos "
    "fix_status fix_flags dt_flags num_sv lon lat wgs_alt msl_alt h_acc v_acc "
    "speed heading speed_acc heading_acc pdop ll_flags battery "
    "gx gy gz rot_x rot_y rot_z"
).split()

# 연결 감시. bleak 의 연결 상태(client.is_connected — CBPeripheral.state() 를 그때그때 읽는다)와 끊김
# 콜백은 서로 다른 신호라 어긋날 수 있다. 2026-09-16 07:52 에 상태만 끊김으로 바뀌고 콜백은 끝내 안 와서,
# 브리지가 재연결도 상태 알림도 없이 멈춰 있었다. 그래서 어느 쪽이 먼저 오든 끊김으로 보고, 데이터가
# 끊기는 것도 따로 잰다.
STALL_S = 5.0          # 붙어 있다면서 프레임이 이만큼 안 오면 끊긴 것으로 본다 (정상은 초당 25)
FIRST_DATA_S = 10.0    # 붙은 뒤 첫 프레임을 기다리는 한도
DISCONNECT_S = 3.0     # 끊기 요청의 답을 기다리는 한도 — 답이 안 오는 날 거기서 멈추지 않게


def decode_battery(device_name: str, raw: int) -> dict:
    """배터리 바이트(페이로드 67). 기종마다 뜻이 다르다 — ESP32 참조 구현 decodeBatteryStatus 와 같게 읽는다.

    Mini·Mini S: 맨 위 비트가 충전 중, 나머지 7비트가 잔량 %.  Micro: 배터리가 없고 입력 전압 ×10.
    """
    if device_name.lower().startswith("racebox micro"):
        return {"volts": raw / 10}
    return {"battery": raw & 0x7F, "charging": bool(raw & 0x80)}


def battery_text(info: dict) -> str:
    if "volts" in info:
        return f"전원 {info['volts']:.1f} V"
    return f"배터리 {info['battery']}%" + (" 충전 중" if info["charging"] else "")


def checksum_ok(frame: bytes) -> bool:
    """UBX 8비트 Fletcher. 헤더 2바이트 뒤부터 체크섬 2바이트 앞까지 더한다."""
    a = b = 0
    for byte in frame[2:-2]:
        a = (a + byte) & 0xFF
        b = (b + a) & 0xFF
    return frame[-2] == a and frame[-1] == b


class FrameReader:
    """BLE 알림 조각을 이어 붙여 온전한 프레임만 꺼낸다.

    80바이트 실시간 메시지는 프레임 전체가 88바이트다. 맥의 MTU 라면 보통 한 알림에 다 들어오지만,
    그걸 전제로 쓰면 MTU 가 작게 협상된 날 조용히 다 놓친다. 그래서 바이트 흐름으로 다룬다.
    """

    def __init__(self) -> None:
        self.buf = bytearray()
        self.bad_checksum = 0

    def feed(self, chunk: bytes) -> list[bytes]:
        self.buf += chunk
        out: list[bytes] = []
        while True:
            i = self.buf.find(FRAME_HEAD)
            if i < 0:
                # 헤더가 없다. 마지막 한 바이트는 남긴다 — 0xB5 가 조각 경계에 걸렸을 수 있다
                del self.buf[:-1]
                break
            if i:
                del self.buf[:i]
            if len(self.buf) < 6:
                break
            total = 6 + int.from_bytes(self.buf[4:6], "little") + 2
            if total > MAX_FRAME:
                del self.buf[:2]        # 가짜 헤더 — 밀고 다시 찾는다
                continue
            if len(self.buf) < total:
                break
            frame = bytes(self.buf[:total])
            del self.buf[:total]
            if checksum_ok(frame):
                out.append(frame)
            else:
                self.bad_checksum += 1
        return out


class Sample(dict):
    """파싱된 실시간 한 점. 원시 정수는 그대로 두고, 쓸 값만 단위를 붙여 얹는다."""

    @property
    def speed_ms(self) -> float:
        return self["speed"] / 1000.0          # mm/s → m/s

    @property
    def heading_deg(self) -> float:
        return self["heading"] / 100000.0      # 1e-5 도

    @property
    def lat_deg(self) -> float:
        return self["lat"] / 1e7

    @property
    def lon_deg(self) -> float:
        return self["lon"] / 1e7

    @property
    def fix_ok(self) -> bool:
        # fix_flags 비트0 = GNSS Fix OK. fix_status 는 0 없음 / 2 2D / 3 3D
        return bool(self["fix_flags"] & 0x01) and self["fix_status"] in (2, 3)


def parse_live(frame: bytes) -> Sample | None:
    if frame[2] != CLASS_RACEBOX or frame[3] != ID_LIVE_DATA:
        return None
    payload = frame[6:-2]
    if len(payload) != LIVE.size:
        return None
    return Sample(zip(FIELDS, LIVE.unpack(payload)))


# ----------------------------------------------------------------------------- DTO Driver 로 보내기
class Poster:
    """속도·위치·상태를 /api/plan 으로 민다. 실패해도 죽지 않는다 — 앱이 잠깐 안 받을 수 있다.

    다만 앱 포트가 닫혀 있는 시간은 잰다. 오래 닫혀 있으면 앱이 꺼진 것이라 브리지도 끝낸다.
    """

    def __init__(self, url: str, dry_run: bool) -> None:
        self.url = url
        self.dry_run = dry_run
        self.sent = 0
        self.failed = 0
        self.last_error = ""
        self.refused_since: float | None = None   # 앱 포트가 닫혀 있기 시작한 때 (monotonic)

    def send(self, speed_ms: float, s: "Sample | None" = None) -> None:
        if self.dry_run:
            self.sent += 1
            return
        # speed_src 는 보내지 않는다 — 화면에서 고른 모드(직접·RaceBox·영상)를 브리지가 뺏으면
        # 「직접」으로 넣어 둔 값이 매 프레임 덮여 버린다. 이 속도를 쓸지는 앱이 정한다.
        payload = {"speed": round(speed_ms, 3), "gps_link": True, "gps_fix": True}
        if s is not None:
            # 위치도 같이 — 앱이 자차를 실제 지도 위에 찍으려면 이게 있어야 한다.
            # 앱(app.py 의 /api/plan)은 모르는 키를 조용히 버리므로, 받는 쪽도 함께 고쳐야 값이 남는다.
            payload.update(lat=round(s.lat_deg, 7), lon=round(s.lon_deg, 7),
                           heading=round(s.heading_deg, 1), num_sv=int(s["num_sv"]),
                           # GNSS 시각(주 안의 ms) — 앱의 원본 녹화(raw/racebox.jsonl)가 같은 표본이 두 번 갔는지·
                           # 기기 시각으로 몇 ms 간격인지 가리는 데 쓴다. 앱 화면·계획은 안 쓴다.
                           itow=int(s["itow"]))
            if s["h_acc"] != 0xFFFFFFFF:      # u-blox 는 값이 없으면 0xFFFFFFFF 를 넣는다
                payload["h_acc"] = round(s["h_acc"] / 1000, 2)
        self._post(payload)

    def send_status(self, payload: dict) -> None:
        """1초 상태. 로그의 「보냄·실패」는 속도 전송만 센다 — 이건 안 센다."""
        if self.dry_run:
            return
        self._post(payload, count=False)

    def app_gone_s(self) -> float:
        """앱 포트가 닫힌 채 지난 초. 앱이 받고 있으면 0."""
        return 0.0 if self.refused_since is None else time.monotonic() - self.refused_since

    def _post(self, payload: dict, count: bool = True) -> None:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.url, data=body, method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                resp.read()
            if count:
                self.sent += 1
            self.last_error = ""
            self.refused_since = None
        except urllib.error.URLError as exc:
            if count:
                self.failed += 1
            self.last_error = f"{exc.reason}"
            # 앱이 꺼진 것은 「포트가 닫힘」 하나뿐이다. HTTPError 는 앱이 살아서 답한 것이고,
            # 시간 초과는 앱이 바쁜 것이라 셈에 넣지 않는다.
            if isinstance(exc.reason, ConnectionRefusedError):
                if self.refused_since is None:
                    self.refused_since = time.monotonic()
            elif isinstance(exc, urllib.error.HTTPError):
                self.refused_since = None
        except Exception as exc:                      # noqa: BLE001
            if count:
                self.failed += 1
            self.last_error = f"{type(exc).__name__}: {exc}"


class Logger:
    """원시 표본을 CSV 로 남긴다 — POST 주기와 무관하게 들어오는 전부(25 Hz).

    이게 있어야 나중에 「영상 속도 추정」을 실제 주행과 대조할 수 있다.
    HANDOFF 가 미해결로 적어 둔 그 대조다 (계기판과 맞춰본 적이 없다).
    """

    COLUMNS = ["utc", "mono", "itow", "fix_status", "fix_ok", "num_sv",
               "lat", "lon", "msl_alt_m", "speed_ms", "heading_deg",
               "h_acc_m", "speed_acc_ms", "gx_g", "gy_g", "gz_g"]

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.fh)
        self.writer.writerow(self.COLUMNS)
        self.rows = 0
        self._last_flush = time.monotonic()

    def write(self, s: Sample) -> None:
        self.writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            f"{time.monotonic():.3f}", s["itow"], s["fix_status"], int(s.fix_ok), s["num_sv"],
            f"{s.lat_deg:.7f}", f"{s.lon_deg:.7f}", f"{s['msl_alt']/1000:.3f}",
            f"{s.speed_ms:.3f}", f"{s.heading_deg:.3f}",
            f"{s['h_acc']/1000:.3f}", f"{s['speed_acc']/1000:.3f}",
            f"{s['gx']/1000:.3f}", f"{s['gy']/1000:.3f}", f"{s['gz']/1000:.3f}",
        ])
        self.rows += 1
        now = time.monotonic()
        if now - self._last_flush > 1.0:
            self.fh.flush()
            self._last_flush = now

    def close(self) -> None:
        try:
            self.fh.flush()
            self.fh.close()
        except Exception:                             # noqa: BLE001
            pass


# ----------------------------------------------------------------------------- 본체
class Bridge:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.reader = FrameReader()
        self.poster = Poster(args.url, args.dry_run)
        self.logger = Logger(Path(args.log)) if args.log else None
        self.latest: Sample | None = None
        self.latest_t = 0.0
        self.frames = 0
        self.connected = False
        self.connect_t = time.monotonic()
        self.device_name = ""
        self.ble_error = ""                      # 마지막 찾기가 던진 오류 (맥 블루투스가 꺼져 있다든가)
        self._hz_frames, self._hz_t = 0, time.monotonic()

    def on_notify(self, _char: BleakGATTCharacteristic, data: bytearray) -> None:
        """BLE 알림. 여기서는 파싱과 기록만 한다 — HTTP 는 여기서 부르지 않는다.
        알림 콜백이 막히면 그 뒤 패킷이 밀리고, RaceBox 는 그걸 끊김으로 처리한다."""
        for frame in self.reader.feed(bytes(data)):
            sample = parse_live(frame)
            if sample is None:
                continue
            self.frames += 1
            self.latest = sample
            self.latest_t = time.monotonic()
            if self.logger is not None:
                self.logger.write(sample)

    def fresh_sample(self) -> Sample | None:
        """붙어 있고 2초 안에 들어온 표본. 아니면 None — 옛 값을 지금 값처럼 쓰지 않는다."""
        s = self.latest
        if not self.connected or s is None or time.monotonic() - self.latest_t >= 2.0:
            return None
        return s

    def status(self) -> dict:
        """앱 머리글의 RaceBox 칸에 들어갈 것 — 블루투스·수신 빈도·위성·배터리."""
        now = time.monotonic()
        hz = (self.frames - self._hz_frames) / max(now - self._hz_t, 1e-3)
        self._hz_frames, self._hz_t = self.frames, now
        s = self.fresh_sample()
        p = {"gps_link": True, "ble": "connected" if self.connected else "searching",
             "hz": round(hz, 1) if self.connected else 0.0, "name": self.device_name,
             "gps_fix": bool(s is not None and s.fix_ok), "num_sv": int(s["num_sv"]) if s is not None else 0}
        if s is not None:
            p.update(decode_battery(self.device_name, s["battery"]))
        if not self.connected and self.ble_error:
            p["error"] = self.ble_error
        return p

    async def status_loop(self) -> str:
        """1초에 한 번 상태를 민다 — 블루투스가 붙었든 아니든. 앱이 꺼진 채 오래면 끝낼 이유를 돌려준다.

        이게 없으면 화면에서 세 가지가 똑같이 빈 칸으로 보인다 — 브리지가 안 도는 것, RaceBox 를 못 찾는 것,
        붙었는데 실내라 위성을 못 잡은 것. 고칠 곳이 다르니 화면에서 갈라 보여야 한다.
        """
        while True:
            await asyncio.to_thread(self.poster.send_status, self.status())
            gone = self.poster.app_gone_s()
            if self.args.app_timeout > 0 and gone >= self.args.app_timeout:
                return f"앱(DTO Driver) 포트가 {gone:.0f}초째 닫혀 있다 — 앱이 꺼졌다"
            await asyncio.sleep(1.0)

    async def pump(self, client: BleakClient) -> str:
        """--rate 로 속도를 밀고 상태를 찍는다. 연결이 죽으면 왜 죽었는지 돌려주고 끝난다."""
        period = 1.0 / self.args.rate
        next_status = 0.0
        had_fix = False
        while True:
            await asyncio.sleep(period)
            now = time.monotonic()
            if not client.is_connected:
                return "블루투스 연결 상태가 끊김으로 바뀌었다"
            if self.latest_t > self.connect_t:
                if now - self.latest_t > STALL_S:
                    return f"{now - self.latest_t:.0f}초째 데이터가 안 온다"
            elif now - self.connect_t > FIRST_DATA_S:
                return f"붙은 뒤 {FIRST_DATA_S:.0f}초 동안 데이터가 한 번도 안 왔다"
            s = self.fresh_sample()
            fix = s is not None and s.fix_ok
            if s is not None and fix:
                await asyncio.to_thread(self.poster.send, s.speed_ms, s)
            if fix != had_fix:          # 위성을 잡거나 놓친 순간은 바로 알린다
                print("위성 잡았다 — 속도를 보내기 시작한다." if fix
                      else "위성을 놓쳤다 — 다시 잡을 때까지 안 보낸다.", flush=True)
                had_fix, next_status = fix, 0.0
            if now >= next_status:
                # fix 가 있으면 1초마다, 기다리는 중이면 5초마다 — 로그가 덜 쌓인다
                next_status = now + (1.0 if fix else 5.0)
                self.print_status()

    def print_status(self) -> None:
        s = self.latest
        if s is None:
            print("  … 아직 데이터 없음", flush=True)
            return
        if not s.fix_ok:
            # 실내에서는 영영 안 잡힌다. 하늘이 보이면 보통 30초~2분.
            print(f"  위성 기다리는 중 {int(time.monotonic() - self.connect_t)}초 — "
                  f"보이는 위성 {s['num_sv']}기, 프레임 {self.frames}, "
                  f"{battery_text(decode_battery(self.device_name, s['battery']))}", flush=True)
            return
        h_acc = s["h_acc"]
        # u-blox 는 값이 없으면 0xFFFFFFFF 를 넣는다. 그대로 나누면 ±4294967 m 가 찍힌다
        acc = "—" if h_acc == 0xFFFFFFFF else f"±{h_acc / 1000:.1f} m"
        fix = {2: "2D", 3: "3D"}.get(s["fix_status"], str(s["fix_status"]))
        line = (f"  {s.speed_ms * 3.6:6.1f} km/h ({s.speed_ms:5.2f} m/s)  "
                f"방위 {s.heading_deg:5.1f}°  fix {fix}/{s['num_sv']}기  "
                f"{acc}  {battery_text(decode_battery(self.device_name, s['battery']))}  "
                f"프레임 {self.frames}  보냄 {self.poster.sent}")
        if self.poster.failed:
            line += f"  실패 {self.poster.failed}"
            if self.poster.last_error:
                line += f" ({self.poster.last_error})"
        if self.logger is not None:
            line += f"  기록 {self.logger.rows}줄"
        if self.reader.bad_checksum:
            line += f"  체크섬깨짐 {self.reader.bad_checksum}"
        print(line, flush=True)

    async def find_device(self) -> BLEDevice | None:
        want = self.args.name.lower()
        print(f"RaceBox 찾는 중… (이름이 «{self.args.name}» 로 시작하는 기기, "
              f"{self.args.scan_timeout:.0f}초)", flush=True)

        def match(dev: BLEDevice, adv) -> bool:
            name = (adv.local_name or dev.name or "")
            return name.lower().startswith(want)

        try:
            dev = await BleakScanner.find_device_by_filter(match, timeout=self.args.scan_timeout)
        except Exception as exc:                      # noqa: BLE001 — 맥 블루투스가 꺼져 있으면 여기서 던진다
            self.ble_error = f"{type(exc).__name__}: {exc}"
            print(f"  찾기 실패: {self.ble_error}", flush=True)
            return None
        self.ble_error = ""
        if dev is None:
            print("  못 찾았다. 기기가 켜져 있는지(USB 로 전원 공급되면 켜진다), "
                  "폰 앱이 이미 붙잡고 있지는 않은지 본다.", flush=True)
        return dev

    async def session(self, dev: BLEDevice) -> None:
        """붙어서 끊길 때까지. 끊김은 먼저 오는 신호로 본다 — 끊김 콜백이든, pump 가 본 연결 상태·데이터 끊김이든.

        예전에는 콜백만 기다렸다. 콜백이 안 온 날 pump 는 연결 상태를 보고 조용히 끝났는데 여기는 계속
        기다려서, 프로세스는 살아 있고 아무것도 안 하는 브리지가 남았다(2026-09-16).
        """
        disconnected = asyncio.Event()
        client = BleakClient(dev, disconnected_callback=lambda _c: disconnected.set())
        await client.connect()
        self.device_name = dev.name or ""
        self.latest, self.latest_t = None, 0.0   # 지난 연결의 마지막 값을 이번 연결의 것으로 쓰지 않게
        self.reader = FrameReader()               # 새 연결이면 이어 붙이던 찌꺼기를 버린다
        self.connect_t = time.monotonic()
        self.connected = True
        print(f"붙었다: {dev.name or dev.address}", flush=True)
        pump = asyncio.create_task(self.pump(client))
        gone = asyncio.create_task(disconnected.wait())
        try:
            await client.start_notify(UART_TX, self.on_notify)
            done, _ = await asyncio.wait({pump, gone}, return_when=asyncio.FIRST_COMPLETED)
            why = pump.result() if pump in done else "기기 쪽에서 끊었다"
            print(f"끊겼다 — {why}.", flush=True)
        finally:
            self.connected = False
            pump.cancel()
            gone.cancel()
            try:
                await asyncio.wait_for(client.disconnect(), DISCONNECT_S)
            except Exception:                         # noqa: BLE001 — 이미 끊겼거나 답이 없다. 어느 쪽이든 새로 찾는다
                pass

    async def link_loop(self) -> str:
        """RaceBox 를 찾아 붙고, 끊기면 다시 찾는다. --once 가 아니면 끝나지 않는다."""
        backoff = 2.0
        while True:
            dev = await self.find_device()
            if dev is None:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, 30.0)
                continue
            backoff = 2.0
            try:
                await self.session(dev)
            except Exception as exc:              # noqa: BLE001
                print(f"연결 중 오류: {type(exc).__name__}: {exc}", flush=True)
            if self.args.once:
                return "한 번만 붙는 모드(--once)"
            print("다시 찾는다…", flush=True)
            await asyncio.sleep(1.0)

    async def run(self) -> int:
        if self.args.dry_run:
            print("— 확인만 하는 모드: DTO Driver 로 아무것도 안 보낸다 —", flush=True)
        else:
            print(f"보낼 곳: {self.args.url}  (속도 {self.args.rate:g} Hz · 상태 1 Hz · "
                  f"앱 포트가 {self.args.app_timeout:g}초 닫혀 있으면 끝낸다)", flush=True)
        why = "중단됐다"
        me = asyncio.current_task()

        def on_sigterm() -> None:
            nonlocal why
            why = "앱이 내렸다 (정지·종료)"
            if me is not None:
                me.cancel()

        # 앱은 정지·종료 때 SIGTERM 을 보낸다. 받으면 블루투스를 끊고 끝낸다 — 기본 동작은 그 자리에서 죽는 것이다.
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, on_sigterm)
        tasks = [asyncio.create_task(self.link_loop())]
        if not self.args.dry_run:
            tasks.append(asyncio.create_task(self.status_loop()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            why = next(iter(done)).result()
        except asyncio.CancelledError:
            pass
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)   # 붙어 있었으면 여기서 블루투스를 끊는다
            if self.logger is not None:
                self.logger.close()
                print(f"기록 저장: {self.args.log} ({self.logger.rows}줄)", flush=True)
            print(f"브리지 끝 — {why}", flush=True)
        return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="RaceBox(BLE) 의 GNSS 속도를 DTO Driver 의 자차 속도로 보낸다.")
    p.add_argument("--url", default="http://127.0.0.1:8790/api/plan",
                   help="DTO Driver 의 속도 입구 (기본 %(default)s)")
    p.add_argument("--rate", type=float, default=10.0,
                   help="보내는 주기 Hz. RaceBox 는 25 Hz 로 주지만 경로 계획의 자차 이력(10 Hz 16점)에는 "
                        "이 정도면 충분하고 앱의 HTTP 스레드를 덜 때린다 (기본 %(default)s)")
    p.add_argument("--name", default="RaceBox", help="찾을 기기 이름의 앞부분 (기본 %(default)s)")
    p.add_argument("--log", metavar="CSV", help="들어오는 표본 전부를 이 CSV 로 남긴다 (25 Hz)")
    p.add_argument("--dry-run", action="store_true", help="붙어서 읽기만 하고 보내지는 않는다")
    p.add_argument("--scan-timeout", type=float, default=15.0, help="한 번 찾는 데 쓸 초 (기본 %(default)s)")
    p.add_argument("--once", action="store_true", help="한 번 끊기면 끝낸다 (기본은 계속 다시 붙는다)")
    p.add_argument("--app-timeout", type=float, default=30.0,
                   help="앱 포트가 이만큼 닫혀 있으면(앱이 꺼짐) 브리지도 끝낸다. 0 이면 안 끝낸다 (기본 %(default)s)")
    args = p.parse_args(argv)
    try:
        return asyncio.run(Bridge(args).run())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
