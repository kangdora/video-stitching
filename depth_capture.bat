@echo off
rem 과제 1-2 깊이 추정 촬영 도구 (더블클릭으로 실행). 세트 이름을 묻고 experiments\depth_capture.py 를 켠다
cd /d "%~dp0"
rem MVS SDK 파일이 띄우는 문법 경고(무해)를 숨긴다
set PYTHONWARNINGS=ignore::SyntaxWarning

echo ============================================================
echo  과제 1-2 깊이 추정 촬영 (카메라 9대 동시, 원본 해상도)
echo    K      : 보정용 체커보드 15~20장. 두 화면이 모두 초록일 때 스페이스
echo    P_110  : 글씨 판 1.10m   (P_120 = 1.20m, P_100 = 1.00m)
echo    S      : 거리가 다른 물체들 장면
echo  화면에서:  스페이스 = 9대 저장,  [ ] = 노출 줄이기/늘리기,  q = 끝
echo  저장 위치: data\depth\세트이름\shot_번호\
echo ============================================================
set NAME=
set NOTE=
set /p NAME=세트 이름 (예: K, P_110, S):
if "%NAME%"=="" goto end
set /p NOTE=메모 (줄자로 잰 거리 등, 없으면 엔터):
set BOARD=--no-board
if /i "%NAME:~0,1%"=="K" set BOARD=

py -3.12 experiments\depth_capture.py %NAME% %BOARD% --note "%NOTE%"

:end
echo.
echo 끝났습니다. 아무 키나 누르면 창이 닫힙니다.
pause > nul
