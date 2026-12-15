@echo off
rem 카메라 없이, 연구실 배경 손 장면(가상 공 영상의 2회차 녹화 HAND_001528, 260번째 프레임) 9장을 3x3 창으로 띄운다 (사진 찍기용)
rem 본문 전체를 괄호로 묶어 실행 전에 한꺼번에 읽게 한다: 실행 중에 이 파일이 바뀌어도 남은 줄을 엉뚱하게 읽지 않는다
(
  cd /d "%~dp0"
  set PYTHONWARNINGS=ignore::SyntaxWarning
  echo ============================================================
  echo  연구실 배경 손 장면 9장을 촬영 화면처럼 띄웁니다 ^(카메라 연결 필요 없음^)
  echo  끝내기: 창에서 q 또는 Esc, 또는 창 닫기
  echo ============================================================
  py -3.12 experiments\show_still_preview.py data\fov\HAND_001528\raw\0260 --bg 0
  if errorlevel 1 (
    echo.
    echo 띄우지 못했습니다. 위의 오류 문구를 알려 주세요.
    pause > nul
  )
  exit /b
)
