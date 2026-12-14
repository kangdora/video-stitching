# 3x3 시야각 비교 촬영 과정 기록 (시간순)

계획: [../fov_plan.md](../fov_plan.md) 4절 (main 32d0d5d). 박사님 요청 "지금 해놓은 거에서 시야각이 얼마나 커졌는지 사진이나 영상에 표기",
사용자 정리 "가운데 카메라 기준으로 시야각이 얼마나 커졌는지만 비교". 방침은 지난번과 같다: 시험·실패 촬영까지 전부 저장,
얼굴·민감한 문서가 찍히면 올리기 전에 사용자 확인, 카메라 설정은 저장(UserSetSave)하지 않는다.

## 2026-12-14 준비
- 카메라 9대 모두 연결 확인(MVS SDK 목록: 422, 435, 437, 439, 440, 445, 447, 451, 456). 배치 파일 `cameras.json`(2026-12-02 의 3x3 배치).
  1x4 로 쓴 뒤 3x3 으로 다시 조립했으므로, 첫 세트에서 `experiments/check_rig.py` 로 배치가 맞는지 확인한다
- 촬영 도구: `capture_fov.bat` → `experiments/capture_1x4.py --mapping cameras.json --out data/fov --no-board --delay 10`
  - 9대 동시, 원본 3072x2048 PNG, 장마다 shot.json(노출·밝기·초점 값)·preview.jpg, 세트마다 set.json(잰 거리·설명·카메라별 색 비율)
  - 미리보기는 3x3 격자, 칸마다 `focus` = 영상 가운데 512x512 의 라플라시안 분산(같은 장면에서 클수록 선명) → 초점 맞출 때 씀
  - 스페이스 뒤 10초 카운트다운 후 저장(물러날 시간), 다시 스페이스 = 취소
- 사본: `experiments/export_sets_1x4.py <세트>/shot_NN --data data/fov --out experiments/fov/sets` → `sets/<세트>/cam_행_열.jpg`(절반 크기, 품질 95)
- 영상 표시: `live_stitch.py --fov --pitch-mm <간격> --distance-m <거리>` → 스티칭 화면에 노랑(가운데 1대)·초록(통합) 테두리와 시야각·배율.
  저장된 live 프레임(20261204_001345/raw/0000, setD 캘리브레이션)으로 시험: 가로 1.65 / 세로 2.05 / 넓이 3.38배

## 리그 기록 (R)
- (사용자에게 받을 것) 이웃 렌즈 간격 가로·세로(mm), 조리개 값, 초점 맞춘 거리, 리그 사진

## 촬영
