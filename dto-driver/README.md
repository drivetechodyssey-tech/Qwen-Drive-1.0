# DTO Driver

맥 카메라(또는 아이폰 연속성 카메라·동영상 파일)를 보며 **3D 탑뷰**와 **한두 문장 답**("앞 상황과 안전한 행동")을
띄우는 웹앱. [Qwen-Drive-1.0-4B](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) 를 Apple Silicon 맥에서 두 갈래로 돌린다.

- **답** — 질의응답 모델의 MLX 변환본 [drivetechodyssey/Qwen-Drive-1.0-4B-VLM-mlx-8bit](https://huggingface.co/drivetechodyssey/Qwen-Drive-1.0-4B-VLM-mlx-8bit), mlx-vlm
- **3D 탑뷰** — 원본 인식 헤드, PyTorch MPS (`bev_worker.py`, 앱이 자식 프로세스로 띄운다).
  맥에서 돌리기 위한 패치는 이 저장소 `apple-silicon` 브랜치에 따로 있다.

> ⚠️ **연구·시연용이다. 운전 판단에 쓰지 않는다.** 답과 탑뷰는 틀릴 수 있고 한 프레임이 화면에 오기까지 3~5초 걸린다.
> 운전하면서 화면을 보지 않는다 — 차 안 시험은 동승자가 보거나, 녹화한 파일을 나중에 `file:` 로 넣는다.

## 필요한 것

- Apple Silicon 맥 (실측은 M5 Max 64GB 한 대. 더 작은 메모리에서는 확인하지 않았다)
- [uv](https://docs.astral.sh/uv/) — `brew install uv`
- 디스크 약 20GB (원본 가중치 9.6GB + MLX 변환본 4.8GB + 파이썬 환경)

## 설치

```bash
git clone -b dto-driver https://github.com/drivetechodyssey-tech/Qwen-Drive-1.0 dto-driver
cd dto-driver
bash dto-driver/install.sh
```

모두 저장소 폴더 안에 만든다 — `.venv/`(PyTorch), `.venv-mlx/`(mlx-vlm), `Qwen-Drive-1.0-4B/`, `Qwen-Drive-1.0-4B-VLM-mlx-8bit/`.
홈 폴더의 다른 파이썬 환경은 건드리지 않는다. 다시 돌리면 받은 파일은 건너뛴다.

## 켜기

```bash
bash dto-driver/run.sh                        # 카메라 자동: 아이폰이 보이면 아이폰, 아니면 맥북
bash dto-driver/run.sh camera:1               # 번호로 (목록은 화면 상단 드롭다운)
bash dto-driver/run.sh file:/path/clip.mov    # 동영상 파일
bash dto-driver/run.sh camera:auto --no-bev   # 탑뷰 없이 답만
```

브라우저에서 <http://127.0.0.1:8790> 이 열린다. **정지**는 카메라·모델·탑뷰 작업자만 내리고 웹 서버는 남겨
**다시 시작**으로 곧바로 되살린다. **완전 종료**는 프로세스를 끝낸다.
답과 프레임은 `dto-driver/runs/<날짜-시각>/` 에 남는다 — `answers.jsonl` + `frame_*.jpg`, 탑뷰는 `bev.jsonl` + `bev_*.png`
+ `occ_*.png`(3D 점유 뷰를 볼 때만) + `map_*.png` + `cam_*.jpg`.

## 헤더의 두 스위치

- **8비트 / 16비트** — 답변 모델 정밀도. 기본 설치는 8비트만 받아서 16비트 버튼은 꺼져 있다.
  16비트도 쓰려면 `bash dto-driver/install.sh --with-bf16` (+8.5GB) 로 받는다.
  8비트는 답 생성이 약 1.5~1.75배 빠르고 메모리를 약 3GB 덜 쓴다. 데모 사진 48답 대조에서 사진과 어긋나는 새 오류는
  없었다 ([모델 카드](https://huggingface.co/drivetechodyssey/Qwen-Drive-1.0-4B-VLM-mlx-8bit)). 바꾸면 모델을 다시 올리느라 몇 초 걸린다.
- **한글 / English** — 답 언어. 질문 문장도 함께 바뀐다.
- 두 선택은 `dto-driver/settings.json` 에 저장돼 다음에 켜도 유지된다 (git 에는 안 들어간다).
  3D 탑뷰(인식)는 원본 PyTorch 가중치를 따로 쓰므로 이 스위치와 무관하다.

## 카메라 권한 — 앱 번들로 켠다

macOS 카메라 권한은 "그 프로세스를 띄운 앱" 에 붙는다. 터미널처럼 카메라 사용 설명(`NSCameraUsageDescription`)이 없는 앱에서
띄우면 **권한 창도 없이 조용히 거부**될 수 있다. 그래서 설명을 가진 작은 앱 번들을 만든다.

```bash
bash dto-driver/make_app.sh     # /Applications/DTO Driver.app 을 만든다 (ad-hoc 서명)
```

만든 앱을 독에 끌어다 놓고 클릭하면 서버를 띄우고 브라우저를 연다. 처음 한 번 카메라 권한을 묻는다.
동영상 파일(`file:`)만 쓸 거면 필요 없다.

## 아이폰으로 (연속성 카메라)

아이폰이 같은 Apple ID · Wi-Fi/블루투스 켜짐 · 근처에서 잠금 해제 상태면 카메라 목록에 "○○의 iPhone 카메라" 로 뜬다.
기본값(`camera:auto`)이 그걸 고른다. 안 보이면 상단 **새로고침**.

탑뷰의 거리와 상자 위치는 렌즈·설치 자세 근사값에 달렸다.

- 화면의 **렌즈**(아이폰 초광각 0.5× 106° · 메인 1× 72° · 2× 40° … · 맥북 65°)와 **높이**(대시보드 ≈ 1.2~1.4 m)·**기울기**(+ 가 아래)를 맞춘다.
- 카메라를 열면 이름에 iPhone 이 있으면 1× 72°, 아니면 맥북 65° 가 자동 적용된다. 「적용」을 누르면 카메라 이름별로
  `dto-driver/calib.json` 에 저장돼 다음부터 먼저 쓰인다 (이 파일은 git 에 안 들어간다).
- 연속성 카메라의 줌(0.5×/1×)은 앱이 못 바꾼다. 맥 메뉴막대의 카메라 메뉴에서 고르고, 앱의 렌즈 드롭다운에는 그걸 알려준다.
  상자가 크게 어긋나면 먼저 이 줌을 본다. 센터 스테이지·데스크 뷰는 화각을 바꾸므로 끈다.
- **맞추는 법**: 「카메라」 뷰에서 상자가 차 위에 앉으면 끝. 떠 있으면 기울기를 − 쪽, 파묻히면 + 쪽. 전체가 크거나 작으면 렌즈(화각)가 틀린 것.

## 3D 탑뷰가 보여주는 것

카메라 **한 대**로 만든 전방 부채꼴의 탑뷰(60 m × 40 m): 검출 상자, 점유(주행 가능면·배경·물체), 지도(차선·도로 가장자리·횡단보도), 화각선, 자차.

- **3D 점유** — 같은 프레임의 점유 격자(200×200×16, 0.4 m 복셀)를 뒤·위에서 본 복셀 그림
- **지도** — 지도 분할(0.15 m 칸)을 원래 색으로
- **카메라** — 분석한 프레임에 3D 상자를 투영. 화각·높이 보정 도구로 쓴다

모델은 카메라 6~8대로 훈련됐지만 한 대만 줘도 화각 안쪽은 채운다. nuScenes 데모 프레임 실측에서 전방 부채꼴 검출
정밀도 85%·재현율 100%, 점유 IoU 0.36(6대 전부일 때 0.49). 밤·흔들림에는 약하다.

## 지연 (한 프레임이 화면에 오기까지)

실측 2026-09-11, M5 Max, nuScenes 전방 사진, 탑뷰 작업자 단독:

| 조건 | 시간 |
|---|---|
| 전부 계산 (3D 점유 뷰) | 4.0초 |
| 지도·카메라 뷰, 또는 「점유 계산」 끔 | 2.7초 |

- 답변과 탑뷰는 GPU 를 번갈아 쓴다(`--gpu-share alternate`, 기본). 동시에 쓰면(`parallel`) 서로 느려져 6~7초.
- 점유는 검출·지도와 독립이라, 지도·카메라 뷰이거나 「점유 계산」을 끄면 통째로 건너뛴다(`transformer.skip_occ`).
- 카메라 해상도는 속도와 무관하다 — 입력은 896×512 로 고정 축소된다.

## 안 되는 것

- **경로 계획** — 카메라 3방향 × 4시점 + 자차 궤적이 필요해서 카메라 한 대로는 입력을 못 채운다.
- 한 프레임씩 따로 판단해서 어두운 장면에서는 프레임마다 답이 뒤집힐 수 있다.
- 한국어 답에 가끔 한자 낱말이 섞인다 (모델 성향).

## 라이선스

원본 [Qwen-Drive-1.0](https://github.com/QwenLM/Qwen-Drive-1.0) 의 코드·가중치는 Apache License 2.0 이다 (저장소 `LICENSE`).
이 폴더(`dto-driver/`)와 맥 패치도 같은 Apache 2.0 으로 공개한다. 가중치는 이 저장소에 들어 있지 않고 `install.sh` 가 Hugging Face 에서 받는다.
