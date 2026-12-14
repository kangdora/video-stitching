@echo off
rem 3x3 시야각 비교 실험 촬영 (experiments\fov_plan.md 4절). 실제 일은 experiments\capture_1x4.py 가 한다 (cameras.json 의 9대)
cd /d "%~dp0"
rem MVS SDK 파이썬 코드의 경고 문구는 숨긴다
set PYTHONWARNINGS=ignore::SyntaxWarning

echo ============================================================
echo  3x3 시야각 촬영 (카메라 9대 동시, 원본 해상도, 전부 저장)
echo    F15 : 약 1.5m   F25 : 약 2.5m   F40 : 약 4m (또는 가장 먼 거리)
echo    L1  : 연구실 전경 (그림용)      FOCUS : 초점 맞추기 연습용
echo  화면에서:  스페이스 = 10초 뒤 9대 저장 (다시 스페이스 = 취소)
echo             [ ] = 노출 줄이기/늘리기,  q = 끝
echo  칸마다 focus 숫자: 클수록 선명 (초점 링을 돌려 가장 큰 값에서 멈춤)
echo  숫자 1~9 = 그 카메라 가운데를 원본 크기로 (1 = 왼쪽 위, 9 = 오른쪽 아래), 0 = 격자로
echo  칸 경계의 상자 = 이웃끼리 겹침 %%와 각도. 초록 = 스티칭 가능(30%% 이상), 주황 = 아슬아슬, 빨강 = 안 됨
echo  저장 위치: data\fov\세트이름\shot_번호\
echo ============================================================
set NAME=
set DESC=
set MEAS=
set EXPMS=
set /p NAME=세트 이름 (예: F15, F25, F40, L1):
if "%NAME%"=="" goto end
set /p DESC=대상 설명 (엔터로 건너뜀):
set /p MEAS=줄자로 잰 거리 (가운데 카메라 렌즈 앞면 → 대상, 예: 2510mm):
set /p EXPMS=노출 ms (엔터 = 72):
if "%EXPMS%"=="" set EXPMS=72

py -3.12 experiments\capture_1x4.py %NAME% --mapping cameras.json --out data\fov --no-board --overlap --delay 10 --exposure-us %EXPMS%000 --desc "%DESC%" --measure "%MEAS%"

:end
echo.
echo 끝났습니다. 아무 키나 누르면 창이 닫힙니다.
pause > nul
