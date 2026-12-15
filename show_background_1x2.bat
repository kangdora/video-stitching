@echo off
rem 카메라 없이, 저장해 둔 빈 배경(data\fov\BG\shot_01)의 가운데·오른쪽 두 대(cam_1_1, cam_1_2)를 1x2 촬영 화면처럼 띄운다 (사진 찍기용)
rem 본문 전체를 괄호로 묶어 실행 전에 한꺼번에 읽게 한다: 실행 중에 이 파일이 바뀌어도 남은 줄을 엉뚱하게 읽지 않는다
rem (2026-12-16 실행 중 파일을 고쳤더니 "'-bg'은(는) 내부 또는 외부 명령…" 오류가 났음)
(
  cd /d "%~dp0"
  set PYTHONWARNINGS=ignore::SyntaxWarning
  echo ============================================================
  echo  저장한 빈 배경을 1x2 촬영 화면^(카메라 2대^)처럼 띄웁니다 ^(카메라 연결 필요 없음^)
  echo  끝내기: 창에서 q 또는 Esc, 또는 창 닫기
  echo ============================================================
  py -3.12 experiments\show_still_preview.py data\fov\BG\shot_01 --pair 1_1,1_2
  if errorlevel 1 (
    echo.
    echo 띄우지 못했습니다. 위의 오류 문구를 알려 주세요.
    pause > nul
  )
  exit /b
)
