#!/bin/bash
# DTO Driver 를 백그라운드로 띄우고 브라우저를 연다.
#
#   bash dto-driver/run.sh                        # 카메라 자동 (아이폰이 보이면 아이폰)
#   bash dto-driver/run.sh camera:0               # 번호로
#   bash dto-driver/run.sh file:/path/clip.mov    # 동영상 파일
#   bash dto-driver/run.sh camera:auto --no-bev   # 두 번째 인자부터는 app.py 에 그대로 넘어간다
#
# 이미 떠 있으면 새로 띄우지 않고 브라우저만 연다. 로그는 dto-driver/logs/app.log.
# 카메라 권한은 이 스크립트를 부른 앱에 붙는다. 터미널에서 부르면 권한 창 없이 거부될 수 있어서
# make_app.sh 로 만든 "DTO Driver.app" 으로 켜는 걸 권한다 (README 의 '카메라 권한').
#
# 환경변수: DTO_DRIVER_VLM_8BIT · DTO_DRIVER_VLM_BF16 (답변 모델 폴더), DTO_DRIVER_PORT (기본 8790),
#           DTO_NO_OPEN=1 (브라우저 안 엶)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv-mlx/bin/python"
VLM8="${DTO_DRIVER_VLM_8BIT:-$ROOT/Qwen-Drive-1.0-4B-VLM-mlx-8bit}"    # install.sh 가 받는다 (기본)
VLM16="${DTO_DRIVER_VLM_BF16:-$ROOT/Qwen-Drive-1.0-4B-VLM-mlx-bf16}"   # 선택: install.sh --with-bf16
SRC="${1:-camera:auto}"
PORT="${DTO_DRIVER_PORT:-8790}"
URL="http://127.0.0.1:$PORT"
LOG="$ROOT/dto-driver/logs/app.log"
mkdir -p "$ROOT/dto-driver/logs"

[ -x "$PY" ] || { echo "$PY 가 없다 — 먼저: bash dto-driver/install.sh"; exit 1; }
[ -f "$VLM8/config.json" ] || { echo "8비트 답변 모델이 없다: $VLM8 — 먼저: bash dto-driver/install.sh"; exit 1; }
# 16비트 폴더는 없어도 된다 — 앱이 시작 때 있는 폴더 중에서 고르고, 없는 쪽 버튼은 화면에서 꺼진다.

up() { curl -s -m 1 -o /dev/null "$URL/api/state"; }

if up; then
  [ -z "$DTO_NO_OPEN" ] && open "$URL"
  echo "이미 실행 중 — $URL"
  exit 0
fi

cd "$ROOT" || exit 1
echo "=== $(date '+%F %T') 시작: --source $SRC ${*:2}" >> "$LOG"
nohup "$PY" dto-driver/app.py --source "$SRC" --port "$PORT" --model "$VLM16" --model-8bit "$VLM8" "${@:2}" >> "$LOG" 2>&1 &
echo $! > "$ROOT/dto-driver/logs/app.pid"

# 서버가 뜰 때까지 (모델 로드 포함 보통 3~5초, 카메라 권한 창이 뜨면 그만큼 더)
for _ in $(seq 1 60); do
  sleep 1
  if up; then
    [ -z "$DTO_NO_OPEN" ] && open "$URL"
    echo "실행됨 — $URL"
    exit 0
  fi
  if ! kill -0 "$(cat "$ROOT/dto-driver/logs/app.pid")" 2>/dev/null; then
    echo "시작 실패 — 로그: $LOG"; tail -5 "$LOG"; exit 1
  fi
done
echo "60초 안에 안 떴다 — 로그: $LOG"; exit 1
