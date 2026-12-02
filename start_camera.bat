@echo off
rem 카메라 9대 실시간 스티칭 화면 켜기 (더블클릭으로 실행)
rem 끌 때: 화면을 클릭하고 q (또는 Esc) - 그래야 카메라 설정이 원래대로 돌아간다
rem 추가 옵션은 뒤에 붙여 실행할 수 있다. 예) start_camera.bat --record 30   (시작 3초 뒤부터 30초 녹화)
cd /d "%~dp0"
rem MVS SDK 파일이 띄우는 문법 경고(무해)를 숨긴다
set PYTHONWARNINGS=ignore::SyntaxWarning

echo ============================================================
echo  카메라 9대 실시간 스티칭 화면을 켭니다 (화면이 뜨기까지 10~15초)
echo    q 또는 Esc : 끄기 (카메라 설정이 원래대로 돌아감)
echo    v          : 녹화 시작 / 멈춤  (experiments\live\날짜_시각 폴더)
echo    c          : 지금 장면으로 정렬 다시 계산 (평소에는 누르지 않기)
echo  이 검은 창을 그냥 닫지 마세요 (카메라 설정이 안 돌아갈 수 있음)
echo ============================================================

py -3.12 live_stitch.py -c experiments\real\setC3\calibration.json --reference data\setC3_plane_blackbg_profile2 --profile experiments\camera_profile.json %*

echo.
echo 끝났습니다. 아무 키나 누르면 창이 닫힙니다.
pause > nul
