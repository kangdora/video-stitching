@echo off
rem 카메라 없이, 저장해 둔 빈 배경 9장(data\fov\BG\shot_01)을 촬영 화면과 같은 3x3 창으로 띄운다 (사진 찍기용)
cd /d "%~dp0"
set PYTHONWARNINGS=ignore::SyntaxWarning
echo ============================================================
echo  저장한 빈 배경 9장을 촬영 화면처럼 띄웁니다 (카메라 연결 필요 없음)
echo  끝내기: 창에서 q 또는 Esc, 또는 창 닫기
echo ============================================================
py -3.12 experiments\show_still_preview.py data\fov\BG\shot_01
if errorlevel 1 (
  echo.
  echo 띄우지 못했습니다. 위의 오류 문구를 알려 주세요.
  pause > nul
)
