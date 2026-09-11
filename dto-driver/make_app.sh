#!/bin/bash
# "/Applications/DTO Driver.app" 을 만든다 — DTO Editor/Recorder/Cinema Studio 와 같은 방식의 실행 아이콘.
#
# 앱은 폴더다: 실행 파일 하나(launcher, run.sh 를 부를 뿐) + 아이콘 + Info.plist.
# 다른 DTO 앱과 다른 점 하나: NSCameraUsageDescription. 이게 없으면 macOS 는 카메라 권한 창을
# 띄우지 않고 조용히 거부한다 (SwiftBar·터미널에서 python 을 바로 띄우면 안 켜지는 이유).
# ad-hoc 서명을 해서 권한이 경로가 아니라 서명에 붙게 한다.
#
# 실행: bash dto-driver/make_app.sh   (아이콘은 make_icon.py 로 먼저)

set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
APP="/Applications/DTO Driver.app"

[ -f "$HERE/icon.icns" ] || { echo "icon.icns 가 없다 → .venv-mlx/bin/python $HERE/make_icon.py 를 먼저 실행"; exit 1; }
[ -x "$HERE/run.sh" ]     || { echo "run.sh 가 없거나 실행 권한이 없다: $HERE/run.sh"; exit 1; }

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>DTO Driver</string>
  <key>CFBundleDisplayName</key><string>DTO Driver</string>
  <key>CFBundleIdentifier</key><string>com.dto.driver.launcher</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>launcher</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>LSUIElement</key><true/>
  <key>NSCameraUsageDescription</key><string>DTO Driver 가 도로를 보고 3D 탑뷰와 답을 만들려면 카메라(맥북 또는 아이폰 연속성 카메라)가 필요합니다.</string>
</dict>
</plist>
PLIST

# 인자: camera:N / file:… / screen:N 은 입력원, 나머지(--no-bev 등)는 app.py 로.
cat > "$APP/Contents/MacOS/launcher" <<LAUNCHER
#!/bin/bash
SRC="camera:auto"; EXTRA=()
for a in "\$@"; do case "\$a" in camera:*|file:*|screen:*) SRC="\$a" ;; *) EXTRA+=("\$a") ;; esac; done
exec /bin/bash "$HERE/run.sh" "\$SRC" "\${EXTRA[@]}"
LAUNCHER
chmod +x "$APP/Contents/MacOS/launcher"

cp "$HERE/icon.icns" "$APP/Contents/Resources/icon.icns"
codesign --force --deep --sign - "$APP" 2>/dev/null
touch "$APP"   # Finder 의 아이콘 캐시를 갱신시킨다

echo "만들었다: $APP"
