# 실험 인수인계 (카메라가 연결된 PC에서 이어서 할 일)

이 문서는 **카메라 9대가 연결된 PC에서 작업을 이어받는 세션**을 위한 것이다.
그 PC의 세션이 2026-12-02 밤(한국 시각 23시경)에 PC 문제로 중단됐고, 그때까지의 대화 내용을 잃었을 수 있다.
아래만 읽으면 이어서 할 수 있도록 적었다.

- 과제와 방식의 전체 설명: 저장소 루트의 [README.md](../README.md)
- 역할 분담(사용자 지시): **실험 실행은 카메라 PC**, 데이터 분석·알고리즘·결과물 그림은 다른 PC(이 문서를 쓴 쪽)
- 저장소: 비공개 `kangdora/video-stitching`. `main`은 분석 쪽이 올린다. 실험 쪽은 `experiments` 브랜치에 올린다
- 이 문서의 "보고받은 내용"은 중단 전 세션이 메시지로 알려 준 것이다. 분석 쪽에서 직접 확인한 것이 아니다

---

## 0. 가장 먼저 할 일: 그 PC에만 있는 것을 잃지 않게 올리기

중단 전까지 `experiments` 브랜치는 한 번도 push 되지 않았다. 아래는 그 PC의 작업 폴더
(`C:\Users\jungy\dev\video-stitching`)에만 있다고 보고받은 것들이다. 디스크에 남아 있으면 먼저 올린다.

| 파일 | 내용 (보고받은 대로) |
|---|---|
| `capture_hikrobot.py` (수정본) | 닫을 때 원래 카메라 설정 복원, `--trigger-line` 옵션, 촬영 중 화이트밸런스 자동 끔 |
| `live_view.py` | 9대 실시간 3x3 화면, 카메라별 선명도·밝기·포화율 표시 (초점과 조리개 맞출 때 사용) |
| `experiments/check_rig.py` | 한 세트로 배치 추론, 이웃 겹침 %, 카메라별 밝기 배율 계산 |
| `experiments/estimate_vignetting.py` | 겹침 영역으로 비네팅 곡선을 따로 추정 |
| `experiments/real/setA2/` 등 | 세트별 실행 로그, CSV, 결과 그림 |
| `cameras.json` | 시리얼 ↔ 격자 위치 (아래 2절에 같은 내용이 있고, 사본을 `experiments/cameras.backup.json`에 넣어 두었다) |
| `data/setA2_plane`, `data/setA3_plane_f4`, `data/setA4_plane_f4_nocup` | 촬영 원본 (PNG 9장씩) |

올리는 방법:

```powershell
git fetch origin
git checkout -b experiments origin/main   # 이미 experiments 브랜치가 있으면 git checkout experiments 후 git merge origin/main
git add capture_hikrobot.py live_view.py experiments
git commit -m "실험 스크립트와 세트별 결과"
git push -u origin experiments
```

- 촬영 원본 PNG는 크므로(세트당 약 60MB) GitHub가 아니라 구글 드라이브에 올린다(사용자 결정).
  드라이브에는 이미 두 세트가 올라가 있다: `setA2_plane_maxaperture_35ms`(9장), `setA4_plane_f4_80ms_nocup`(9장).
  **`setA3`와 앞으로 찍을 세트는 아직 없다.** 같은 상위 폴더에 세트 이름의 폴더를 만들어 `cam_행_열.png` 그대로 올린다.
- `capture_hikrobot.py`는 `main`의 것과 다르다. `main`의 것은 실제 장비로 고치기 전의 원본이니, 그 PC의 수정본이 기준이다.
  수정본이 사라졌다면 5절의 주의사항을 반영해 다시 고쳐야 한다.

---

## 1. 장비에서 확인된 사실 (보고받은 내용)

- 카메라: HIKROBOT **MV-CE060-10UC 9대**, USB3, 3072x2048, BayerRG8(컬러). 제원상 픽셀 2.4µm. 렌즈 25mm
- MVS 3.4.3 설치됨. `C:\Program Files (x86)\MVS`, 환경변수 `MVCAM_COMMON_RUNENV`(Machine)
- 카메라에 저장된 설정(UserSet1, 전원을 켜면 이 값): 하드웨어 트리거 **Line2**, TriggerMode On, 노출 300ms, 게인 0,
  BalanceWhiteAuto=Once. **누군가 맞춰 둔 값이므로 UserSetSave 하지 않고, 촬영이 끝나면 원래 값으로 되돌린다**
- USB: 9대 전부 Intel USB 3.20 컨트롤러 하나의 5Gbps 허브에 물려 있다. 동시 촬영은 초당 7~8세트가 한계로 추정
- 그 PC: Windows 11, Python 3.12 전역 설치(venv 없음), numpy 2.5.5, opencv-contrib-python 5.1.0, scipy 1.18.1,
  torch 2.14.1+cu132(RTX 4090 Laptop). 실행은 `py -3.12 스크립트.py`
  - `pip install -r requirements.txt` 는 하지 않는다(opencv-python이 opencv-contrib-python과 겹친다)

## 2. 카메라 배치 (확정)

리그를 "카메라 뒤에서 장면을 바라보는 방향"으로 봤을 때. 영상의 글자를 이어 읽어 확인했다고 보고받았다.

| | 열 0 | 열 1 | 열 2 |
|---|---|---|---|
| 행 0 | 00K90800439 | 00K90800440 | 00K90800451 |
| 행 1 | 00K90800456 | 00K90800435 | 00K90800437 |
| 행 2 | 00K90800422 | 00K90800447 | 00K90800445 |

같은 내용이 `experiments/cameras.backup.json`에 있다. 그 PC의 `cameras.json`이 사라졌으면 이 파일을 루트에 `cameras.json`이라는 이름으로 복사하면 된다.
(루트에 바로 넣지 않은 이유: 그 PC에 이미 같은 이름의 파일이 있으면 `git pull`이 덮어쓰기를 거부하고 멈추기 때문이다.)

## 3. 지금까지 찍은 세트와 결과 (보고받은 내용)

| 세트 | 조건 | 드라이브 | 결과 |
|---|---|---|---|
| 세트1 | 판에 너무 가까움 | 없음 | 위아래 겹침이 거의 없어 12쌍 중 0쌍. 폐기 |
| A2 `setA2_plane` | 큰 글씨 판(평면), 조리개 최대 개방, 노출 35ms | 있음 | 12/12, RMS 0.83px, 비네팅 모서리 57% |
| A3 `setA3_plane_f4` | 같은 판, F4, 노출 80ms | **없음** | 12/12, RMS 0.72px, 비네팅 모서리 90% |
| A4 `setA4_plane_f4_nocup` | A3에서 판 뒤의 컵을 치움. 입체 세트의 "물체 없는 기준" | 있음 | 12/12. `main`(e43b5fb)로 돌리던 중 중단 |
| 세트 (나) | 판 앞에 무늬 있는 물체 | **아직 안 찍음** | 사용자가 물체를 놓던 중 중단 |

- 겹침: 좌우 66~72%, 상하 46~55%. 기준선 벡터가 가로 약 956px, 세로 약 982px의 규칙적인 격자 → 평행 배열
- 실제 영상에서 드러난 문제 다섯 가지와 조치는 루트 README의 "실제 카메라 영상에서 확인된 것"에 정리했다. `main`은 그 조치가 다 들어간 상태다

## 4. 이어서 할 일 (우선순위 순)

### 4-1. 세트 (나): 입체 세트 — 가장 중요

우리 방식의 효과(튀어나온 물체의 시차 보정)를 실제 영상으로 보이는 첫 근거다. 평면 세트로는 방식 간 차이가 나지 않는다.

- A4와 같은 조건(F4, 노출 80ms, 게인 0, 화이트밸런스 자동 끔)에서, 같은 판 앞 **겹침 영역**에 물체를 놓고 찍는다
- 물체: 무늬가 있는 것(글자가 인쇄된 상자, 책 표지). 무늬 없는 물체는 안전장치 때문에 보정되지 않고 기존 방식과 같게 나온다
- 물체가 판에서 튀어나온 높이는 촬영 거리의 5% 이내. 판 뒤의 배경도 판에서 너무 멀면 탐색 범위 밖이 된다(그때는 건드리지 않고 넘어간다)
- 찍은 뒤:
  ```powershell
  git pull origin main
  py -3.12 make_figures.py data/setB1_objects --out experiments/real/setB1
  py -3.12 make_figures.py data/setB1_objects --out experiments/real/setB1_zoom --zoom x,y,w,h   # 물체가 있는 곳을 직접 지정
  py -3.12 make_figures.py data/setA4_plane_f4_nocup --out experiments/real/setA4_zoom --zoom x,y,w,h   # 같은 위치, 물체 없는 기준
  ```
- 보고할 것: 캘리브레이션 로그의 "이 장면의 시차 범위", 12쌍 매칭 수, `fig3_parallax_map.png`에서 물체 자리의 색,
  `fig3_zoom_only.png`에서 (a)~(d) 각각의 물체 모습((a)는 겹쳐 보이고 (d)는 한 겹인지), `fig3_alignment_metrics.csv` 세 줄
- 원본 9장은 드라이브에, 결과 그림과 로그는 `experiments` 브랜치에

### 4-2. 짧은 동영상 세트

A4나 세트 (나) 장면에서 30프레임 정도. 결과물 1의 "스티칭이 되는 영상"을 실제 촬영본으로 만들기 위한 것이다.
`py -3.12 make_figures.py <정지영상 폴더> --video <동영상 폴더>`

### 4-3. 실측값 두 개 (사용자에게 부탁)

- 렌즈 앞에서 판까지의 거리
- 이웃 렌즈 중심 사이의 가로·세로 간격 (지금 코드의 120/130mm는 사진에서 어림한 값이다)

### 4-4. 딥러닝 비교 대상 UDIS++ (결과물 3의 (c) 칸)

- 공식 구현 `github.com/nie-lang/UDIS2` (PyTorch, Apache-2.0). 영상 두 장 전용
- 가중치가 구글 드라이브에만 있다: Warp용 `epoch100_model.pth` 약 893MB, Composition용 `epoch050_model.pth` 약 99MB
  (링크는 그 저장소의 `Warp/readme.md`, `Composition/readme.md`)
  - **내려받기 전에 사용자에게 파일명·출처·크기를 알리고 확인을 받는다.** 중단 전에 승인을 묻던 중이었고 답을 받았는지는 모른다
  - 읽을 때는 `torch.load(..., weights_only=True)`
- 추론: `Warp/Codes/test_other.py` → `Composition/Codes/test_other.py`. 네트워크 입력은 512x512 고정
- 손볼 곳으로 예상되는 것(웹 조사 결과, 실행 확인은 안 됨): `resnet50(pretrained=True)`, `T.Resize`의 antialias 기본값,
  무조건 `.cuda()`, 작업 폴더 기준 상대경로, Windows 경로 구분자
- 결과 그림이 나오면 `py -3.12 make_figures.py <폴더> --deep <결과그림>` 으로 (c) 칸에 넣는다. 두 장짜리 결과라도 들어간다
- 실제로 나온 그대로가 필요하다. 억지로 그럴듯하게 만들지 않는다. 원본 코드에 손댄 곳은 패치로 남긴다

## 5. 촬영할 때 주의 (실제 장비에서 겪은 것)

- 조리개는 9대 모두 같은 값으로. 처음에는 카메라별 밝기가 4배까지 달랐다. F4 정도로 조이면 비네팅이 줄고 초점 범위가 넓어진다
- 초점은 대상 거리를 바꿀 때마다 다시 맞춘다
- 화이트밸런스 자동을 끈다. 켜 두면 촬영할 때마다 카메라마다 색 비율이 달라진다
- 위아래 겹침이 30% 이상 되도록 충분히 떨어진다. 카메라 한 대가 보는 범위는 거리 D에서 약 0.295·D x 0.197·D
- 사람 얼굴이나 민감한 문서가 찍힌 세트는 올리기 전에 사용자에게 확인한다
