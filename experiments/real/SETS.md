# 실제 카메라 촬영 세트 기록 (카메라 PC)

모든 세트: HIKROBOT MV-CE060-10UC 9대, 3072x2048 BayerRG8, 렌즈 25mm, 배치는 `../cameras.backup.json`(= 루트 `cameras.json`).
촬영은 `capture_hikrobot.py`(이 브랜치의 수정본), 소프트웨어 트리거, 게인 0dB, 화이트밸런스 자동 끔(저장값 R=G=B=1686 그대로).
촬영 후 카메라 설정(트리거·노출·게인·화이트밸런스)은 자동으로 원래 값으로 되돌렸고, 다시 읽어 처음 값과 같음을 확인했다.
대상과 리그 사이 거리, 렌즈 간격은 아직 실측하지 않았다.

원본 PNG 9장은 구글 드라이브 `video-stitching-experiments` 폴더에 있다
(https://drive.google.com/drive/folders/1dMGaTR8EIMQdAfBmNj0An2m7-C8ZZKO5, 소유자 계정의 드라이브).
드라이브 커넥터는 장당 약 7MB까지만 올릴 수 있어서, 넘는 파일은 Pillow `optimize=True`로 무손실 재압축해 올렸다(픽셀 동일 확인).

| 폴더(로컬 `data/`) | 드라이브 폴더 | 조건 | check_rig.py (12쌍 / 겹침 / 밝기) |
|---|---|---|---|
| `setA2_plane` | `setA2_plane_maxaperture_35ms` | 큰 글씨 상장 판(평면). 조리개 9대 모두 최대 개방, 노출 35ms. 판 윗변 뒤에 컵 | 12/12, 좌우 66~72% 상하 46~55%, 밝기 배율 1.00~1.08 |
| `setA3_plane_f4` | (없음) | 같은 판, 9대 모두 F4(447은 반 스톱 열어 보정, 440·422·447 초점 재조정), 노출 80ms. 컵 있음 | 12/12 (F4 조정 직후 확인 세트 기준 밝기 배율 1.00~1.33) |
| `setA4_plane_f4_nocup` | `setA4_plane_f4_80ms_nocup` | A3에서 판 윗변 뒤의 컵을 치움. 세트 (나)의 "물체 없는 기준" | 12/12 |
| `setB1_objects` | `setB1_objects` (사용자가 직접 업로드) | 세트 (나). 판 앞 "우수상" 아래에 책자("2023년도 대학원요람")를 기댐. F4, 80ms. A4 이후 판이 조금 움직임 | 10/12 (make_figures 10/12, RMS 1.52px) |
| `setB2_objects` | `setB2_objects` (사용자가 직접 업로드) | B1과 같은 배치(책자를 뺐다가 다시 놓음, 그때 판이 조금 흔들림). 실시간 화면의 캘리브레이션에 씀 | stitch.py calibrate 11/12, RMS 3.02px |
| `setA5_plane_noobj` | (없음) | B1에서 책자만 뺌(판이 약 4mm 움직임: 이미지 15, 40px). 가운데·아랫줄 3쌍 매칭 실패로 make_figures 중단 | - |

배경 주의: 판 왼쪽 뒤로 전자레인지가 보인다. 판보다 1m 이상 뒤라서 판에 맞춘 정렬에서는 카메라 줄마다 수백 픽셀 어긋나
스티칭 결과에 위아래로 세 번 나타난다(호모그래피, 이음새, 우리 방식 모두. 우리 방식의 탐색 범위 약 ±120px를 크게 넘음).
판 뒤를 가리거나(흰 벽, 천) 결과를 판 영역만 잘라 보여 주는 것이 현실적인 해결이다.

비네팅(`estimate_vignetting.py`, 겹침 영역 격자 샘플링 + 로그 최소제곱):
- setA2(최대 개방): V(ρ)=exp(-0.560ρ²) → 모서리 57.1% (stitch.py 추정 57%)
- setA3(F4): V(ρ)=exp(-0.114ρ²-0.013ρ⁴) → 모서리 88.1% (stitch.py 추정 90%)

결과 폴더 이름: `<세트>` = 6623a11, `<세트>_v2` = 6d66e1f, `<세트>_e43b5fb` = e43b5fb 로 돌린 것.
`setA2/make_figures_zoom_text.log` 는 6623a11 에서 `--zoom 2435,2300,1082,811`("수" 글자)로 다시 돌린 것.

## 찍었지만 올리지 않은 것
- `set1_e80000`, `setA_plane`, `check_now*`: 대상에 너무 가까워 위아래 겹침이 없음(0~4/12쌍)
- `snap0`, `snap1_*`, `snap2_*`, `snap3_*`: 처음 장면(전자레인지·냉장고, 초점·조리개 맞추기 전). 냉장고에 인물 사진 스티커가 찍혀 있어 올리지 않음
- `check_f4`, `check_f4b`: F4 조리개 맞추기 중 확인용

## 세트 C1 — 검은 배경 평면 (가장 깨끗한 세트)
- `data/setC1_plane_blackbg`: 판 뒤를 검은 천/판으로 가림(전자레인지·쿠션·벽 안 보임), 책자 없음. F4, 80ms, 게인 0
- `stitch.py calibrate`: 11/12쌍(3-6 실패), RMS 1.64 → 0.73px, 시차 범위 -13 ~ 10px, 비네팅 모서리 86%
- make_figures(42aab4f+): metrics homography 1.07/9.3/0.09, apap 1.09/9.7/0.10, sweep 1.05/8.9/0.06. 그림은 `setC1/share/*.jpg`
- 실시간 화면(결과물 1) 녹화 `../live/20261203_005010/` 의 캘리브레이션
- 드라이브: 아직 안 올림(이 세션의 드라이브 커넥터는 로컬 파일 업로드가 막혀 있음)

## 세트 C2·C3 — 검은 배경 평면, 카메라 색 프로필 적용
- 목적: 카메라 9대의 밝기·색을 카메라 쪽 설정(BalanceRatio)으로 맞추기. 장면은 C1 과 같음
- `data/setC2_plane_blackbg_profile`: 1차 프로필. **잘못 만든 프로필**(초록 기준값을 1686으로 읽은 버그 때) — 참고용
- `data/setC3_plane_blackbg_profile2`: 2차 프로필(`experiments/camera_profile.json`), 72ms, F4, 게인 0
  - 카메라 간 밝기 0.994~1.001, 색조 차이 0.5~0.6%, 가운데 흰 판 BGR (145,145,145) (`setC1/color_gains_after_profile2.json`)
  - `stitch.py calibrate`: `setC3/calibrate.log`, 비네팅 모서리 87%
  - 실시간 녹화 `../live/20261203_010731/` 의 캘리브레이션·기준 프레임
- 드라이브: 아직 안 올림

