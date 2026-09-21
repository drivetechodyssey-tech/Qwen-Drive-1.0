#!/bin/bash
# "/Applications/RaceBox Bridge.app" 을 만든다 — RaceBox 의 GNSS 속도를 DTO Driver 로 넘기는 다리.
#
# 왜 앱으로 감싸나: macOS 는 블루투스를 쓰려는 프로그램의 Info.plist 에
# NSBluetoothAlwaysUsageDescription 이 없으면 권한 창을 띄우는 대신 프로세스를 죽인다(TCC).
# 터미널에서 python 을 바로 띄우면 곧바로 SIGABRT 다. DTO Driver.app 에 NSCameraUsageDescription
# 을 넣어 카메라를 푼 것과 똑같은 문제이고 똑같은 해법이다.
# ad-hoc 서명을 해서 권한이 경로가 아니라 서명에 붙게 한다 — 폴더를 옮겨도 권한이 따라온다.
#
# 실행: bash dto-driver/make_bridge_app.sh
# 띄우기: open -a "RaceBox Bridge"                       (그냥 붙어서 속도를 보낸다)
#         open -a "RaceBox Bridge" --args --dry-run      (보내지 않고 읽기만)
#         open -a "RaceBox Bridge" --args --log ~/drive.csv
# 끄기:   pkill -f "dto-driver/racebox_bridge.py"
# 로그:   dto-driver/logs/racebox_bridge.log

set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$(cd "$HERE/.." && pwd)/.venv-racebox"
APP="/Applications/RaceBox Bridge.app"

[ -x "$VENV/bin/python" ] || { echo "브리지용 venv 가 없다 → uv venv --python 3.12 .venv-racebox && uv pip install --python .venv-racebox/bin/python bleak"; exit 1; }
[ -f "$HERE/racebox_bridge.py" ] || { echo "racebox_bridge.py 가 없다: $HERE"; exit 1; }

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>RaceBox Bridge</string>
  <key>CFBundleDisplayName</key><string>RaceBox Bridge</string>
  <key>CFBundleIdentifier</key><string>com.dto.driver.raceboxbridge</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>launcher</string>
  <key>LSUIElement</key><true/>
  <key>NSBluetoothAlwaysUsageDescription</key><string>DTO Driver 가 자차 속도를 실제 GNSS 로 받으려면 RaceBox 에 블루투스로 붙어야 합니다.</string>
</dict>
</plist>
PLIST

cat > "$APP/Contents/MacOS/launcher" <<LAUNCHER
#!/bin/bash
# 앱이 두 번 뜨지 않게 — 이미 돌고 있으면 아무것도 하지 않는다
pgrep -f "$HERE/racebox_bridge.py" >/dev/null && exit 0
mkdir -p "$HERE/logs"
exec "$VENV/bin/python" "$HERE/racebox_bridge.py" "\$@" >> "$HERE/logs/racebox_bridge.log" 2>&1
LAUNCHER
chmod +x "$APP/Contents/MacOS/launcher"

codesign --force --deep --sign - "$APP" 2>/dev/null
touch "$APP"

echo "만들었다: $APP"
