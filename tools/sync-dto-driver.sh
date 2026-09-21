#!/bin/bash
# 개발본(~/Projects/qwen-drive, 브랜치 mac-mps)의 DTO Driver 를 이 배포판으로 가져온다.
#
#   bash tools/sync-dto-driver.sh            # 개발본 mac-mps 의 최신 커밋
#   bash tools/sync-dto-driver.sh eb2b93c    # 특정 커밋
#
# 복사하는 것: dto-driver/ 의 app.py · bev_worker.py · ui.html · make_app.sh · list_cameras.swift(카메라 목록, app.py 가 부른다) · 아이콘
# 복사하지 않는 것 (배포판이 따로 가진 것): README.md · run.sh · install.sh
#   · make_icon.py 는 저장소 밖의 자산을 읽어서 싣지 않는다 — 만들어진 아이콘 파일은 싣는다
# 복사한 뒤 배포판만의 손질을 다시 입힌다:
#   - ui.html 머리글 아래 안전 고지 (id="safety-notice")
#   - 코드·주석 속 개발 환경 이름(~/mlx-env 등) → 배포판 것(.venv-mlx)
# 개발본의 커밋만 가져온다 (git archive). 커밋은 이 스크립트가 하지 않는다 — git diff 를 보고 직접.
# src/ 쪽 변경은 자동으로 가져오지 않고 목록만 보여준다 (원본 PR 브랜치 apple-silicon 과 갈라지므로).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEV="${DTO_DEV_REPO:-$HOME/Projects/qwen-drive}"
SHA="$(git -C "$DEV" rev-parse --short "${1:-mac-mps}")"
LAST="$(cat "$ROOT/dto-driver/.synced-from" 2>/dev/null || echo 0f78295)"

git -C "$DEV" archive "$SHA" dto-driver/app.py dto-driver/bev_worker.py dto-driver/ui.html dto-driver/make_app.sh \
    dto-driver/alpamayo_worker.py dto-driver/alpamayo2_worker.py dto-driver/racebox_bridge.py dto-driver/make_bridge_app.sh \
    dto-driver/list_cameras.swift dto-driver/icon-1024.png dto-driver/icon.icns | tar -x -C "$ROOT"

# MLX 포팅 패키지 둘은 배포판에 원래 없던 것이라 통째로 가져온다 (앱이 이것 없이는 못 돈다).
# 나머지 src/ 는 원본 PR 브랜치와 갈라지므로 여전히 자동으로 안 가져온다 — 아래에서 목록만 보여준다.
git -C "$DEV" archive "$SHA" src/qwen_drive_mlx src/qwen_drive_perception_mlx | tar -x -C "$ROOT"

# modeling_perception.py 는 원래 것인데 MLX 이식이 infer() 를 taps()+infer() 로 쪼갰다.
# bev_worker 의 torch 경로가 taps() 를 부르므로 이 한 파일은 같이 가져와야 앱이 돈다.
# (배포판이 이 파일을 따로 손대기 시작하면 여기서 덮어써 버린다 — 그때는 목록에서 빼고 손으로 맞춘다.)
git -C "$DEV" archive "$SHA" src/qwen_drive_perception/modeling_perception.py | tar -x -C "$ROOT"

/usr/bin/python3 - "$ROOT" <<'PY'
import pathlib, re, sys
d = pathlib.Path(sys.argv[1]) / "dto-driver"
css = ("  .notice { padding:6px 18px; font-size:13px; font-weight:600; color:#3a2300; background:var(--warn); }\n")
html = ('<div class="notice" id="safety-notice">연구·시연용입니다. 운전 판단에 쓰지 마세요 — '
        '답·3D 탑뷰·경로 계획은 틀릴 수 있고 몇 초 늦습니다. 운전 중에는 화면을 보지 마세요.</div>\n')
ui = d / "ui.html"
s = ui.read_text()
if 'id="safety-notice"' not in s:
    assert s.count("</style>") == 1 and s.count("</header>\n") == 1, "ui.html 구조가 바뀌었다 — 고지 넣을 자리를 손으로 확인"
    s = s.replace("</style>", css + "</style>").replace("</header>\n", "</header>\n" + html)
    ui.write_text(s)
    print("ui.html: 안전 고지 넣음")
REPL = {
    "~/mlx-env/bin/python": ".venv-mlx/bin/python",
    "앱(mlx-env)": "앱(.venv-mlx)",
    "SwiftBar·터미널": "터미널",
    # 답변 모델 기본 경로: 개발 기계의 폴더 → install.sh 가 저장소 안에 받는 폴더
    'HERE.parent / "Qwen-Drive-VLM-hf"': 'HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-bf16"',
    # 9/20: 새 기본값이 치환 목록에 없어 개발 기계 폴더를 가리킨 채 새어 나갔다.
    # 치환 결과는 app.py 에서도 이름이 있어야 한다 — app.py 는 HERE 만 정의하고 ROOT 는 없다(있는 줄 알고 썼다가 NameError).
    'ROOT / "Qwen-Drive-VLM-hf"': 'ROOT / "Qwen-Drive-1.0-4B-VLM-mlx-bf16"',
    'str(Path.home() / "Projects/qwen-drive-release/hf/Qwen-Drive-1.0-4B-VLM-mlx-8bit")': 'str(HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-8bit")',
    'str(Path.home() / "Projects/qwen-drive-release/hf/Qwen-Drive-1.0-4B-VLM-mlx-4bit")': 'str(HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-4bit")',
    '(기본 Qwen-Drive-VLM-hf)': '(기본 Qwen-Drive-1.0-4B-VLM-mlx-bf16)',   # --vlm16 도움말
    # OSM(Nominatim) 은 연락처 있는 User-Agent 를 요구한다. 개발본은 내 메일을 넣었지만 공개판에서 그대로 두면
    # 남의 요청이 전부 내 메일로 찍힌다 — 저장소 주소로 바꾼다 (9/20 한 번 새어 나갔다)
    '기본 qwen-drive-release/hf/…-mlx-8bit': '기본 Qwen-Drive-1.0-4B-VLM-mlx-8bit',
    '기본 qwen-drive-release/hf/…-mlx-4bit': '기본 Qwen-Drive-1.0-4B-VLM-mlx-4bit',
    '앱과 같은 Qwen-Drive-VLM-hf / 8bit 변환본': '앱과 같은 Qwen-Drive-1.0-4B-VLM-mlx-bf16 / 8bit 변환본',
    'Path.home() / "Projects/qwen-drive-release/hf/Qwen-Drive-1.0-4B-VLM-mlx-8bit"': 'HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-8bit"',
    'Path.home() / "Projects/qwen-drive-release/hf/Qwen-Drive-1.0-4B-VLM-mlx-4bit"': 'HERE.parent / "Qwen-Drive-1.0-4B-VLM-mlx-4bit"',
}
for name in ("app.py", "bev_worker.py", "make_app.sh", "alpamayo_worker.py", "alpamayo2_worker.py", "racebox_bridge.py"):
    p = d / name
    t = p.read_text()
    t2 = t
    for a, b in REPL.items():
        t2 = t2.replace(a, b)
    # OSM User-Agent 의 연락처 칸 — 개발본엔 개인 메일이 있다. 공개판은 저장소 주소로 (메일을 이 파일에 적지 않으려고 정규식)
    t2 = re.sub(r"\(personal driving tool; [^)]*\)", "(+https://github.com/drivetechodyssey-tech/Qwen-Drive-1.0)", t2)
    if t2 != t:
        p.write_text(t2)
        print(f"{name}: 개발 환경 이름을 배포판 것으로")
# 새 기본 경로가 생기면 치환 목록에 없어서 그대로 새어 나간다 → Path.home() 자체를 흔적으로 본다 (9/11 4비트 경로)
for name in ("app.py", "bev_worker.py", "make_app.sh", "ui.html", "alpamayo_worker.py", "alpamayo2_worker.py", "racebox_bridge.py"):
    t = (d / name).read_text()
    for bad in ("qwen-drive-release", "Qwen-Drive-VLM-hf", "/Users/", "mlx-env"):
        if bad in t:
            print(f"⚠ {name}: 개발 기계 흔적 '{bad}' 가 남았다 — 손으로 확인")
    for m in re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", t):
        if not m.endswith(("noreply.github.com",)):
            print(f"⚠ {name}: 메일 주소가 들어 있다 — {m}")
    # Path.home() 은 흔적일 수도, 문서화해야 할 전제(예: ~/Projects/alpamayo-mac)일 수도 있다.
    # 9/20 에 이걸 검사에서 뺐다가 Alpamayo 경로가 말없이 새어 나갔다 — 막지는 말고 매번 눈에 띄게 한다.
    for i, line in enumerate(t.splitlines(), 1):
        if "Path.home()" in line:
            print(f"· {name}:{i} Path.home() — 배포판이 쓸 경로인지, 문서에 적었는지 확인: {line.strip()[:110]}")
PY

echo "$SHA" > "$ROOT/dto-driver/.synced-from"
echo "개발본 $SHA 에서 가져옴 (지난번 $LAST)"
SRC_COMMITS="$(git -C "$DEV" log --format='%h' "$LAST..$SHA" -- src ':(exclude)*.pyc' ':(exclude)*egg-info*')"
if [ -n "$SRC_COMMITS" ]; then
  # src 는 자동으로 안 가져온다. 그런데 같은 커밋이 바꾼 앱 파일(bev_worker.py 등)은 위에서 이미 복사됐다 —
  # 짝이 안 맞은 채 커밋되지 않게 그 파일을 같이 보여준다 (9/11 crop_frustum 에서 실제로 반쪽만 들어갈 뻔했다).
  echo "⚠ 개발본 src/ 에 새 커밋이 있다 — src 는 안 가져왔다. 아래 '함께 바뀐 앱 파일' 은 이미 복사됐으니 짝을 맞출지 되돌릴지 정한다:"
  for c in $SRC_COMMITS; do
    echo "  $(git -C "$DEV" log -1 --format='%h %s' "$c")"
    git -C "$DEV" show --stat --format= "$c" -- dto-driver | grep '|' | sed 's/^/      함께 바뀐 앱 파일: /' || true
  done
fi
git -C "$ROOT" status --short dto-driver
