@echo off
rem 1x4 리그 깊이 촬영 도구 (더블클릭으로 실행). 세트 이름·설명·잰 값을 묻고 experiments\capture_1x4.py 를 켠다
cd /d "%~dp0"
rem MVS SDK 파일이 띄우는 문법 경고(무해)를 숨긴다
set PYTHONWARNINGS=ignore::SyntaxWarning

echo ============================================================
echo  1x4 깊이 촬영 (카메라 4대 동시, 원본 해상도, 전부 저장)
echo    K      : 체커보드 36장 (아래 쌍 숫자가 모두 초록이 될 때까지)
echo    P0     : 무늬 판, 초점 거리 (스페이스 한 번에 5장 연달아)
echo    P-50   : 판 50mm 앞 / P+50 : 50mm 뒤
echo    T      : 판 + 두께 아는 상자 + ArUco
echo    S1, S2 : 장면 / K_end : 체커보드 5장 (마지막 확인)
echo  화면에서:  스페이스 = 저장,  [ ] = 노출,  q = 끝
echo            K 말고는 스페이스를 누르고 10초 뒤에 찍힘 (다시 스페이스 = 취소)
echo  저장 위치: data\depth_1x4\세트이름\shot_번호\
echo ============================================================
set NAME=
set DESC=
set MEAS=
set /p NAME=세트 이름 (예: K, P0, P-50, T, S1, K_end):
if "%NAME%"=="" goto end
set /p DESC=장면 설명 (없으면 엔터):
set /p MEAS=자로 잰 값 (예: 줄자=920mm; 상자 두께=45mm, 없으면 엔터):
set OPTS=--no-board
if /i "%NAME:~0,1%"=="K" set OPTS=
if /i "%NAME:~0,1%"=="P" set OPTS=--no-board --burst 5
if /i not "%NAME:~0,1%"=="K" set OPTS=%OPTS% --delay 10

py -3.12 experiments\capture_1x4.py %NAME% %OPTS% --desc "%DESC%" --measure "%MEAS%"

:end
echo.
echo 끝났습니다. 아무 키나 누르면 창이 닫힙니다.
pause > nul
