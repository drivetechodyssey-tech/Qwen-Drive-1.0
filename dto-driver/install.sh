#!/bin/bash
# DTO Driver 설치 — Apple Silicon 맥 전용.
#
#   bash dto-driver/install.sh
#   bash dto-driver/install.sh --with-bf16    # 화면의 16비트 스위치도 쓰려면 (+8.5GB)
#   bash dto-driver/install.sh --no-download  # 가중치를 이미 받아 둔 경우 (아래 폴더를 직접 두거나 링크)
#   bash dto-driver/install.sh --no-planner   # 경로 계획 없이 (디스크 −1.9GB, 실행 메모리 −2.1GB)
#
# 전부 이 저장소 폴더 안에 만든다 (홈 폴더의 다른 환경은 건드리지 않는다):
#   .venv/                           PyTorch(MPS) + qwen_drive — 3D 탑뷰(인식 헤드)
#   .venv-mlx/                       mlx-vlm — 한두 문장 답(질의응답)
#   Qwen-Drive-1.0-4B/               원본 가중치 중 VLM + perception + planner-rl (약 11.5GB; --no-planner 면 9.6GB)
#   Qwen-Drive-1.0-4B-VLM-mlx-8bit/  답변 모델 8비트 (약 4.8GB, 기본)
#   Qwen-Drive-1.0-4B-VLM-mlx-bf16/  답변 모델 16비트 (약 8.5GB, --with-bf16 일 때만)
#
# 필요한 것: uv (brew install uv), 디스크 약 22GB(+8.5GB), 인터넷. 이미 받은 파일은 다시 받지 않는다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VLM_REPO="${DTO_DRIVER_VLM_REPO:-drivetechodyssey/Qwen-Drive-1.0-4B-VLM-mlx-8bit}"
VLM_DIR="$ROOT/$(basename "$VLM_REPO")"
BF16_REPO="drivetechodyssey/Qwen-Drive-1.0-4B-VLM-mlx-bf16"
NO_DOWNLOAD=0
WITH_BF16=0
NO_PLANNER=0
for a in "$@"; do
  case "$a" in
    --no-download) NO_DOWNLOAD=1 ;;
    --with-bf16) WITH_BF16=1 ;;
    --no-planner) NO_PLANNER=1 ;;
    *) echo "모르는 인자: $a (쓸 수 있는 것: --with-bf16, --no-download, --no-planner)"; exit 1 ;;
  esac
done

[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "Apple Silicon 맥에서만 돈다 (지금: $(uname -s)-$(uname -m))"; exit 1; }
command -v uv >/dev/null || { echo "uv 가 없다 → brew install uv"; exit 1; }

echo "[1/4] 3D 탑뷰용 .venv (PyTorch MPS)"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.13.0" torchvision "transformers==5.14.1" \
    accelerate safetensors numpy pillow opencv-python matplotlib tqdm pyarrow huggingface_hub
# pyproject 가 flash-attn·causal-conv1d·flash-linear-attention 을 필수로 적어 두었지만 맥에서는 빌드되지 않는다.
# 셋 다 없어도 transformers 의 PyTorch 구현으로 돈다 → 의존성 없이 설치.
uv pip install --python .venv/bin/python -e . --no-deps

echo "[2/4] 답변용 .venv-mlx (mlx-vlm)"
[ -x .venv-mlx/bin/python ] || uv venv --python 3.12 .venv-mlx
uv pip install --python .venv-mlx/bin/python "mlx==0.31.2" "mlx-vlm==0.6.0" "transformers==5.9.0" \
    opencv-python numpy pillow

if [ "$NO_DOWNLOAD" = 1 ]; then
  echo "[3/4·4/4] --no-download — 가중치는 받지 않는다. 이 폴더들이 있어야 한다:"
  echo "  $ROOT/Qwen-Drive-1.0-4B   $VLM_DIR   (16비트를 쓰려면 $ROOT/Qwen-Drive-1.0-4B-VLM-mlx-bf16 도)"
  echo "  경로 계획은 $ROOT/Qwen-Drive-1.0-4B/planner-rl 이 있을 때만 켜진다"
else
  # planner-sft(RL 전 단계)는 앱이 안 쓴다. planner-rl 은 경로 계획용 — --no-planner 면 뺀다.
  # --exclude 는 패턴마다 따로 붙인다 (띄어 쓰면 뒤의 것들을 받을 파일 이름으로 읽는다)
  PLANNER_EXCLUDE=()   # 빈 배열을 set -u 아래서 펼치면 bash 3.2 가 터진다 → 아래는 ${arr[@]+"${arr[@]}"} 꼴로 쓴다
  if [ "$NO_PLANNER" = 1 ]; then
    PLANNER_EXCLUDE=(--exclude "planner-rl/*")
    echo "[3/4] 원본 가중치 Qwen/Qwen-Drive-1.0-4B (VLM + perception, 플래너 제외)"
  else
    echo "[3/4] 원본 가중치 Qwen/Qwen-Drive-1.0-4B (VLM + perception + planner-rl)"
  fi
  .venv/bin/hf download Qwen/Qwen-Drive-1.0-4B --local-dir Qwen-Drive-1.0-4B \
      --exclude "planner-sft/*" ${PLANNER_EXCLUDE[@]+"${PLANNER_EXCLUDE[@]}"} --exclude "assets/*" \
      --exclude ".DS_Store" --exclude ".ms_upload_cache"

  echo "[4/4] 답변 모델 8비트 $VLM_REPO"
  .venv/bin/hf download "$VLM_REPO" --local-dir "$VLM_DIR"

  if [ "$WITH_BF16" = 1 ]; then
    echo "[+] 답변 모델 16비트 $BF16_REPO (화면의 16비트 스위치용)"
    .venv/bin/hf download "$BF16_REPO" --local-dir "$ROOT/Qwen-Drive-1.0-4B-VLM-mlx-bf16"
  fi
fi

echo
echo "끝. 켜기: bash dto-driver/run.sh"
echo "카메라를 쓰려면 앱 번들을 먼저 만든다: bash dto-driver/make_app.sh (README 의 '카메라 권한' 참고)"
