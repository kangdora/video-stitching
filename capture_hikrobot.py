"""
capture_hikrobot.py — HIKROBOT USB3 카메라 9대로 촬영해서 stitch.py 가 읽는 형식(cam_행_열.png)으로 저장

═══════════════════════════════════════════════════════════════════════════
 ★ 주의: 이 파일은 실제 카메라로 돌려 본 적이 없다 ★
═══════════════════════════════════════════════════════════════════════════
 작성 시점에 카메라와 제조사 프로그램(MVS)이 없었다. SDK를 부르는 부분은 MVS에 들어 있는
 공식 Python 샘플(GrabImage.py, MultipleCameras 등)의 호출 순서를 그대로 따랐고,
 SDK를 흉내 낸 가짜 모듈로 "이 파일의 흐름"만 검증했다. 현장에서 처음 돌릴 때 오류가 나면
 대개 (1) MVS 설치 경로, (2) 카메라의 픽셀 형식, (3) SDK 버전에 따른 함수 이름 차이 중 하나다.

 이 스크립트가 안 돼도 스티칭은 할 수 있다:
   MVS 프로그램으로 9대의 영상을 각각 저장한 뒤 파일 이름만 cam_행_열.png 로 바꿔서 한 폴더에 넣으면 된다.
   (cam_0_0 = 카메라들이 바라보는 장면 기준으로 왼쪽 위, cam_2_2 = 오른쪽 아래)

═══════════════════════════════════════════════════════════════════════════
 준비물과 사용 순서
═══════════════════════════════════════════════════════════════════════════
 0. HIKROBOT 홈페이지에서 MVS(Machine Vision Software)를 설치한다.
    설치하면 Python용 연결 코드(MvImport 폴더)와 카메라 드라이버가 같이 깔린다.

 1. 카메라가 다 보이는지 확인
        python capture_hikrobot.py --list

 2. 어느 카메라가 어느 자리에 달려 있는지 알아내기 (처음 한 번만)
        python capture_hikrobot.py --identify
    → data/identify/ 에 카메라마다 "시리얼번호.png" 가 저장되고 cameras.json 초안이 만들어진다.
      사진을 보고 cameras.json 에서 각 시리얼번호의 [행, 열]을 실제 위치에 맞게 고친다.
      요령: 카메라 앞에 "1번 칸은 왼쪽 위" 식으로 위치를 적은 종이를 두고 찍으면 구별이 쉽다.
            또는 렌즈를 하나씩 손으로 가려 가며 어느 사진이 어두워지는지 본다.

 3. 촬영
        python capture_hikrobot.py --out data/real --exposure-us 10000 --gain-db 0
        python capture_hikrobot.py --out data/real_video --frames 60 --fps 10 --exposure-us 10000

 4. 스티칭과 결과물 그림 (다른 파일들은 가짜 데이터 때와 똑같이 쓴다)
        python make_figures.py data/real
        python make_figures.py data/real_video --video data/real_video

═══════════════════════════════════════════════════════════════════════════
 9대를 "동시에" 찍는 문제 (동기화)
═══════════════════════════════════════════════════════════════════════════
 이 카메라는 세 가지 촬영 방식을 지원한다 (제조사 매뉴얼).
   free run          : 카메라가 각자 알아서 계속 찍는다. 9대의 찍는 순간이 제각각이다.
   software trigger  : PC가 "지금 찍어" 명령을 보낼 때 찍는다. (이 스크립트의 기본 방식)
                       명령을 9대에 차례로 보내므로 카메라 사이에 수 밀리초 정도 시간차가 생길 수 있다.
                       정지한 대상을 찍는다면 아무 문제가 없다.
   hardware trigger  : 카메라 뒤의 6핀 단자로 전기 신호가 들어오는 순간 찍는다. 신호선 하나를 9대에
                       나눠 연결하면 사실상 완전히 동시에 찍힌다. 움직이는 대상을 찍으려면 이 방식이 필요하다.
                       (--trigger hardware. 신호 발생기와 배선이 따로 있어야 한다.)
"""

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from stitch import GRID_COLS, GRID_ROWS, NUM_CAMS, save_image

MAPPING_FILE = "cameras.json"   # {"시리얼번호": [행, 열], ...}


# ═══════════════════════════════════════════════════════════════════════════
#  SDK 불러오기
# ═══════════════════════════════════════════════════════════════════════════

def import_sdk(extra_path: str | None = None):
    """MVS와 함께 설치되는 Python 연결 코드(MvCameraControl_class.py)를 찾아서 불러온다.

    그 파일은 pip로 설치하는 패키지가 아니라 MVS 설치 폴더 안에 그냥 놓여 있다.
    그래서 "그 폴더를 Python이 모듈을 찾는 경로에 추가"한 다음 import 해야 한다.
    """
    candidates = []
    if extra_path:
        candidates.append(Path(extra_path))
    if os.getenv("MVCAM_COMMON_RUNENV"):   # MVS 설치 프로그램이 등록해 두는 환경변수
        candidates.append(Path(os.getenv("MVCAM_COMMON_RUNENV")) / "Samples" / "Python" / "MvImport")
    candidates += [
        Path(r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"),
        Path(r"C:\Program Files\MVS\Development\Samples\Python\MvImport"),
    ]
    for folder in candidates:
        if (folder / "MvCameraControl_class.py").exists():
            sys.path.append(str(folder))
            break
    else:
        raise SystemExit("MVS의 Python 연결 코드(MvCameraControl_class.py)를 찾지 못했습니다.\n"
                         "MVS를 설치했는지 확인하고, 설치 위치가 다르면 --sdk-path 로 MvImport 폴더를 알려 주세요.\n"
                         "찾아본 위치:\n  " + "\n  ".join(str(c) for c in candidates))

    # 실제 일을 하는 DLL(MvCameraControl.dll)이 있는 폴더도 알려 준다.
    # (Python 3.8부터는 PATH에 있는 DLL을 자동으로 찾지 않는 경우가 있어서)
    for runtime in [r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64",
                    r"C:\Program Files\Common Files\MVS\Runtime\Win64_x64"]:
        if os.path.isdir(runtime) and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(runtime)

    import MvCameraControl_class as mv
    return mv


def check(code: int, what: str):
    """SDK 함수는 성공하면 0, 실패하면 오류 코드를 돌려준다. 실패했으면 무엇을 하다 실패했는지 알리고 멈춘다."""
    if code != 0:
        raise SystemExit(f"[카메라 오류] {what} 실패 (오류 코드 0x{code & 0xFFFFFFFF:08x})")


def to_text(char_array) -> str:
    """SDK가 주는 글자 배열(숫자 0으로 끝남)을 Python 문자열로 바꾼다."""
    return bytes(char_array).split(b"\x00")[0].decode("ascii", errors="replace")


# ═══════════════════════════════════════════════════════════════════════════
#  카메라 찾기 / 열기 / 설정
# ═══════════════════════════════════════════════════════════════════════════

def list_devices(mv) -> list[dict]:
    """PC에 연결된 카메라를 모두 찾아 [{"serial": 시리얼번호, "model": 모델명, "info": SDK용 정보}, ...] 로 돌려준다."""
    device_list = mv.MV_CC_DEVICE_INFO_LIST()
    check(mv.MvCamera.MV_CC_EnumDevices(mv.MV_GIGE_DEVICE | mv.MV_USB_DEVICE, device_list), "카메라 찾기")

    devices = []
    for n in range(device_list.nDeviceNum):
        info = ctypes.cast(device_list.pDeviceInfo[n], ctypes.POINTER(mv.MV_CC_DEVICE_INFO)).contents
        if info.nTLayerType == mv.MV_USB_DEVICE:      # USB3 카메라
            detail = info.SpecialInfo.stUsb3VInfo
        elif info.nTLayerType == mv.MV_GIGE_DEVICE:   # 랜선(GigE) 카메라
            detail = info.SpecialInfo.stGigEInfo
        else:
            continue
        devices.append({"serial": to_text(detail.chSerialNumber), "model": to_text(detail.chModelName), "info": info})
    return sorted(devices, key=lambda d: d["serial"])   # 실행할 때마다 순서가 같도록 시리얼번호 순으로


# ───────────────────────────────────────────────────────────────────────────
#  촬영하는 동안 바꾸는 설정을 기억해 두었다가, 카메라를 닫을 때 원래 값으로 되돌리기
# ───────────────────────────────────────────────────────────────────────────
# 이 리그의 카메라에는 누군가 맞춰 둔 설정(하드웨어 트리거 Line2, 노출 300ms 등, UserSet1에 저장)이 들어 있다.
# 이 스크립트는 촬영을 위해 트리거·노출·게인을 바꾸는데, 바꾼 값은 카메라 전원을 끌 때까지 남는다.
# 그래서 열 때 원래 값을 읽어 두고, 닫을 때 다시 써 넣는다.
# (UserSetSave 처럼 카메라에 "저장"하는 동작은 하지 않는다. 저장된 설정 자체는 건드리지 않는다.)
#
# 되돌리는 순서가 중요하다:
#   - 노출 시간·게인 같은 "값"을 먼저 쓰고, 자동 노출 같은 "모드"를 나중에 쓴다.
#     (원래 자동 노출이 켜져 있었다면, 자동을 먼저 켜 버리면 노출 시간 값을 쓸 수 없게 잠기기 때문)
#   - TriggerSource(어디서 신호를 받나)를 먼저, TriggerActivation(신호의 어느 순간에 찍나)을 나중에 쓴다.
#     (TriggerActivation 은 신호선(Line)을 고른 상태에서만 바꿀 수 있다)
#   - 화이트밸런스 색 비율(빨강·초록·파랑)도 "값"이므로 자동 화이트밸런스 모드보다 먼저 쓴다.
#   - 비닝(픽셀 여러 개를 하나로 묶어 작은 영상으로 내보내기)을 가장 먼저 되돌린다. 비닝에 따라 영상 크기(Width/Height)의
#     최대값이 바뀌므로, 비닝을 1로 되돌린 다음에야 원래 크기(3072x2048)를 써 넣을 수 있다.
#     시작점(Offset)을 크기보다 먼저 쓴다 (시작점이 0이 아니면 최대 크기를 쓸 수 없다).
RESTORE_ORDER = [
    ("enum", "BinningHorizontal"), ("enum", "BinningVertical"),
    ("int", "OffsetX"), ("int", "OffsetY"), ("int", "Width"), ("int", "Height"),
    ("float", "ExposureTime"), ("float", "Gain"),
    ("balance", "BalanceRatio"),
    ("enum", "TriggerSource"), ("enum", "TriggerActivation"), ("enum", "TriggerMode"),
    ("enum", "ExposureAuto"), ("enum", "GainAuto"), ("enum", "BalanceWhiteAuto"),
]

# 화이트밸런스 색 비율은 이름이 하나(BalanceRatio)인데 값은 세 개다.
# BalanceRatioSelector 로 "지금 어느 색을 읽고 쓸지"를 먼저 고른 뒤에 BalanceRatio 를 읽거나 쓴다.
BALANCE_CHANNELS = {0: "Red", 1: "Green", 2: "Blue"}


def load_profile(path: str | None) -> dict | None:
    """카메라 프로필 파일을 읽어 {시리얼번호: {"Red": 비율, "Green": 비율, "Blue": 비율}} 로 돌려준다. 없으면 None."""
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    cameras = data["cameras"]
    # 색 비율 1024 = 이득 1배. 1배보다 작은 이득이 걸린 채널은 센서가 포화돼도 255 까지 못 올라가서
    # 밝게 날아간 곳이 분홍색(초록만 모자람)으로 나온다(2026-12-14 시야각 촬영 때 발견: 초록 859~963).
    # 카메라 사이의 비율은 그대로 두고, 가장 작은 값이 1024 가 되도록 모두 같은 배수로 올린다(그만큼 밝아지므로 노출을 줄이면 된다).
    low = min(min(ratios.values()) for ratios in cameras.values())
    if low < 1024:
        k = 1024 / low
        cameras = {serial: {ch: int(round(v * k)) for ch, v in ratios.items()} for serial, ratios in cameras.items()}
        print(f"[프로필] 가장 작은 색 비율 {low} 이 1024(1배)가 되도록 모두 {k:.3f}배 올림 "
              f"(1배보다 작은 이득은 밝은 곳을 분홍색으로 만든다). 그만큼 밝아진다", flush=True)
    return cameras


def read_settings(mv, cam) -> list[tuple]:
    """RESTORE_ORDER 에 적힌 설정들의 지금 값을 읽어 [(종류, 이름, 값), ...] 으로 돌려준다.
    카메라 모델에 따라 없는 설정은 읽기에 실패하는데, 그런 것은 되돌릴 것도 없으므로 그냥 건너뛴다."""
    saved = []
    # 화이트밸런스 자동(Once/Continuous)이 켜져 있으면 색 선택(BalanceRatioSelector)을 바꿀 수 없다(오류 0x80000106).
    # 그러면 빨강 값만 세 번 읽게 되므로, 다른 값(자동 모드 포함)을 모두 읽은 "다음에" 자동을 끄고 색 비율을 읽는다.
    # (자동 모드의 원래 값은 위에서 읽어 둔 것으로 되돌리고, 어차피 open_camera 가 촬영 중에는 자동을 끈다)
    order = [item for item in RESTORE_ORDER if item[0] != "balance"] + [item for item in RESTORE_ORDER if item[0] == "balance"]
    for kind, key in order:
        if kind == "balance":
            cam.MV_CC_SetEnumValue("BalanceWhiteAuto", 0)
        if kind == "enum":
            value = mv.MVCC_ENUMVALUE()
            ok = cam.MV_CC_GetEnumValue(key, value) == 0
            current = value.nCurValue
        elif kind == "float":
            value = mv.MVCC_FLOATVALUE()
            ok = cam.MV_CC_GetFloatValue(key, value) == 0
            current = value.fCurValue
        elif kind == "int":
            value = mv.MVCC_INTVALUE()
            ok = cam.MV_CC_GetIntValue(key, value) == 0
            current = value.nCurValue
        else:   # "balance": 색마다 선택해 가며 세 값을 읽고, 선택은 원래 색으로 돌려놓는다
            selector = mv.MVCC_ENUMVALUE()
            ok = cam.MV_CC_GetEnumValue("BalanceRatioSelector", selector) == 0
            ratios = {}
            if ok:
                for channel in BALANCE_CHANNELS:
                    ratio = mv.MVCC_INTVALUE()
                    if (cam.MV_CC_SetEnumValue("BalanceRatioSelector", channel) == 0
                            and cam.MV_CC_GetIntValue(key, ratio) == 0):
                        ratios[channel] = ratio.nCurValue
                cam.MV_CC_SetEnumValue("BalanceRatioSelector", selector.nCurValue)
            current = {"selector": selector.nCurValue, "ratios": ratios}
            ok = ok and len(ratios) == len(BALANCE_CHANNELS)    # 세 색을 다 읽었을 때만 (일부만 읽으면 되돌리지 않는다)
        if ok:
            saved.append((kind, key, current))
    # 되돌릴 때는 RESTORE_ORDER 순서(값 → 모드)를 지킨다
    rank = {key: k for k, (_, key) in enumerate(RESTORE_ORDER)}
    return sorted(saved, key=lambda item: rank[item[1]])


def restore_settings(cam, saved: list[tuple]) -> list[str]:
    """read_settings 로 읽어 둔 값을 다시 써 넣는다. 써 넣지 못한 설정 이름 목록을 돌려준다."""
    failed = []
    for kind, key, value in saved:
        if kind == "enum":
            code = cam.MV_CC_SetEnumValue(key, value)
        elif kind == "float":
            code = cam.MV_CC_SetFloatValue(key, float(value))
        elif kind == "int":
            code = cam.MV_CC_SetIntValue(key, int(value))
        else:   # "balance"
            code = 0
            for channel, ratio in value["ratios"].items():
                code |= cam.MV_CC_SetEnumValue("BalanceRatioSelector", channel)
                code |= cam.MV_CC_SetIntValue(key, ratio)
            code |= cam.MV_CC_SetEnumValue("BalanceRatioSelector", value["selector"])
        if code != 0:
            failed.append(key)
    return failed


def open_camera(mv, device: dict, args):
    """카메라 한 대를 열고 촬영 방식·노출을 설정한 뒤 촬영 대기 상태로 만든다."""
    cam = mv.MvCamera()
    check(cam.MV_CC_CreateHandle(device["info"]), f"{device['serial']} 핸들 만들기")
    check(cam.MV_CC_OpenDevice(mv.MV_ACCESS_Exclusive, 0),
          f"{device['serial']} 열기 (MVS 프로그램이 이 카메라를 쓰고 있으면 먼저 닫아야 합니다)")

    # 무엇이든 바꾸기 전에 원래 값을 기억해 둔다 → close_camera 가 이것으로 되돌린다
    cam.serial = device["serial"]
    cam.saved_settings = read_settings(mv, cam)

    # 화이트밸런스: 이 리그의 카메라는 BalanceWhiteAuto=Once 로 저장돼 있다.
    # 이 상태에서는 촬영을 시작할 때마다 카메라가 "자기 화면"을 보고 색 비율을 새로 정한다(실제로 확인함:
    # 촬영 한 번에 빨강 비율이 1686 → 1690~1730 으로 카메라마다 다르게 바뀌었다).
    # 9대가 보는 장면이 서로 달라서 색이 카메라마다 제각각이 되고, 촬영할 때마다도 달라진다 → 이음새에서 색이 튄다.
    # 그래서 촬영하는 동안은 자동을 끄고, 지금 들어 있는 색 비율(9대 모두 같은 값)을 그대로 쓴다.
    cam.MV_CC_SetEnumValue("BalanceWhiteAuto", 0)   # 0 = 자동 끄기 (없는 모델이면 실패해도 무시)

    # 카메라 프로필(--profile): 카메라마다 색 비율(빨강·초록·파랑)을 따로 넣어 9대의 색과 밝기를 카메라 안에서 맞춘다.
    # 같은 모델이라도 센서·렌즈·조리개 눈금이 조금씩 달라 같은 흰색을 다르게 찍는다(실측: 밝기 0.85~1.19배, 색조 ±3%).
    # 카메라 안에서 맞추면 (1) 왼쪽 원본 9장부터 고르게 보이고 (2) 8비트로 잘리기 전에 곱해지므로 소프트웨어 보정보다 계단이 덜 생긴다.
    # 프로필 만드는 법: experiments/make_camera_profile.py. 닫을 때는 원래 값(9대 모두 1686)으로 되돌린다.
    profile = getattr(args, "profile_data", None)
    if profile and device["serial"] in profile:
        ratios = profile[device["serial"]]
        for channel, name in BALANCE_CHANNELS.items():           # 0=Red, 1=Green, 2=Blue
            check(cam.MV_CC_SetEnumValue("BalanceRatioSelector", channel), "색 선택")
            check(cam.MV_CC_SetIntValue("BalanceRatio", int(ratios[name])), f"{name} 색 비율 설정")

    # 촬영 방식: 트리거 모드를 켜면 "신호가 올 때만" 한 장씩 찍는다
    check(cam.MV_CC_SetEnumValue("TriggerMode", mv.MV_TRIGGER_MODE_ON), "트리거 모드 켜기")
    if args.trigger == "software":
        check(cam.MV_CC_SetEnumValue("TriggerSource", mv.MV_TRIGGER_SOURCE_SOFTWARE), "소프트웨어 트리거 선택")
    else:
        # 신호선 번호는 배선에 따라 다르다. 이 리그의 카메라에 저장돼 있던 값은 Line2 였다 (--trigger-line 참고)
        check(cam.MV_CC_SetEnumValueByString("TriggerSource", args.trigger_line),
              f"하드웨어 트리거({args.trigger_line}) 선택")
        cam.MV_CC_SetEnumValueByString("TriggerActivation", "RisingEdge")   # 신호가 올라가는 순간에 찍기

    # 노출·게인: 9대를 같은 수동 값으로 맞춰야 카메라 사이의 밝기 차이가 최소가 된다.
    # 값을 주지 않으면 카메라에 저장돼 있던 설정(자동일 수도 있음)을 그대로 쓴다.
    if args.exposure_us is not None:
        cam.MV_CC_SetEnumValue("ExposureAuto", 0)   # 0 = 자동 끄기
        time.sleep(0.2)                             # 자동을 끈 직후에는 값이 안 먹는 경우가 있어 잠깐 기다린다
        check(cam.MV_CC_SetFloatValue("ExposureTime", float(args.exposure_us)), "노출 시간 설정")
    if args.gain_db is not None:
        cam.MV_CC_SetEnumValue("GainAuto", 0)
        time.sleep(0.2)
        check(cam.MV_CC_SetFloatValue("Gain", float(args.gain_db)), "게인 설정")

    check(cam.MV_CC_StartGrabbing(), f"{device['serial']} 촬영 대기 시작")
    return cam


def close_camera(cam):
    """카메라를 닫는다. 닫지 않고 프로그램이 끝나면 다음 실행 때 "이미 사용 중"으로 열리지 않을 수 있다.
    닫기 전에 open_camera 에서 기억해 둔 원래 설정(트리거·노출·게인)으로 되돌린다."""
    cam.MV_CC_StopGrabbing()   # 촬영 대기 중에는 트리거 설정을 바꿀 수 없어서 먼저 멈춘다
    failed = restore_settings(cam, getattr(cam, "saved_settings", []))
    if failed:
        print(f"   [주의] {getattr(cam, 'serial', '?')}: 원래 값으로 되돌리지 못한 설정 {failed}"
              " (카메라 전원을 껐다 켜면 저장된 설정으로 돌아갑니다)")
    cam.MV_CC_CloseDevice()
    cam.MV_CC_DestroyHandle()


# ═══════════════════════════════════════════════════════════════════════════
#  한 장 찍기
# ═══════════════════════════════════════════════════════════════════════════

def decode_frame(mv, cam, frame) -> np.ndarray:
    """카메라가 보낸 날것의 데이터를 OpenCV 영상(BGR, 8비트)으로 바꾼다.

    카메라는 설정된 "픽셀 형식"에 따라 다른 모양의 데이터를 보낸다.
        Mono8          : 흑백. 픽셀당 1바이트.
        Bayer??8       : 컬러 카메라의 날것. 픽셀당 1바이트인데, 픽셀마다 R·G·B 중 한 색만 재서
                         바둑판처럼 번갈아 놓은 것이다. 주변 픽셀로 나머지 두 색을 채워 넣어야(디모자이크)
                         컬러 영상이 된다. 색이 놓인 순서가 4가지(RG/GR/GB/BG)라 맞는 것을 골라야 한다.
        RGB8 / BGR8    : 이미 컬러로 변환된 것. 픽셀당 3바이트.
        그 밖(10·12비트 등): 직접 풀지 않고 SDK의 변환 함수에 맡긴다.
    """
    info = frame.stFrameInfo
    width, height, length = info.nWidth, info.nHeight, info.nFrameLen
    raw = np.frombuffer(ctypes.string_at(frame.pBufAddr, length), np.uint8)   # 카메라 버퍼의 내용을 복사해 온다
    pixel_type = info.enPixelType

    if pixel_type == mv.PixelType_Gvsp_Mono8:
        return cv2.cvtColor(raw[:width * height].reshape(height, width), cv2.COLOR_GRAY2BGR)

    # 카메라 쪽 이름(왼쪽 위 2x2의 색 순서) → OpenCV의 변환 코드
    bayer = {
        mv.PixelType_Gvsp_BayerRG8: cv2.COLOR_BayerRGGB2BGR,
        mv.PixelType_Gvsp_BayerGR8: cv2.COLOR_BayerGRBG2BGR,
        mv.PixelType_Gvsp_BayerGB8: cv2.COLOR_BayerGBRG2BGR,
        mv.PixelType_Gvsp_BayerBG8: cv2.COLOR_BayerBGGR2BGR,
    }
    if pixel_type in bayer:
        return cv2.cvtColor(raw[:width * height].reshape(height, width), bayer[pixel_type])

    if pixel_type == mv.PixelType_Gvsp_BGR8_Packed:
        return raw[:width * height * 3].reshape(height, width, 3).copy()
    if pixel_type == mv.PixelType_Gvsp_RGB8_Packed:
        return cv2.cvtColor(raw[:width * height * 3].reshape(height, width, 3), cv2.COLOR_RGB2BGR)

    # 그 밖의 형식: SDK에 "BGR 8비트로 바꿔 줘"라고 시킨다. SDK 버전에 따라 함수 이름이 다르다.
    use_ex = hasattr(cam, "MV_CC_ConvertPixelTypeEx")
    param = (mv.MV_CC_PIXEL_CONVERT_PARAM_EX if use_ex else mv.MV_CC_PIXEL_CONVERT_PARAM)()
    ctypes.memset(ctypes.byref(param), 0, ctypes.sizeof(param))
    out_size = width * height * 3
    out_buffer = (ctypes.c_ubyte * out_size)()
    param.nWidth, param.nHeight = width, height
    param.pSrcData, param.nSrcDataLen = frame.pBufAddr, length
    param.enSrcPixelType = pixel_type
    param.enDstPixelType = mv.PixelType_Gvsp_BGR8_Packed
    param.pDstBuffer, param.nDstBufferSize = out_buffer, out_size
    convert = cam.MV_CC_ConvertPixelTypeEx if use_ex else cam.MV_CC_ConvertPixelType
    check(convert(param), f"픽셀 형식 변환 (형식 코드 0x{pixel_type & 0xFFFFFFFF:08x})")
    return np.frombuffer(out_buffer, np.uint8).reshape(height, width, 3).copy()


def grab_all(mv, cams: list, args) -> list[np.ndarray]:
    """모든 카메라에서 "같은 순간"의 영상을 한 장씩 받아 온다."""
    # 1) 소프트웨어 트리거라면 "찍어" 명령을 모든 카메라에 먼저 다 보낸다.
    #    (한 대씩 "명령 → 영상 받기"를 하면 카메라 사이의 시간차가 영상 전송 시간만큼 벌어지기 때문)
    if args.trigger == "software":
        for cam in cams:
            check(cam.MV_CC_SetCommandValue("TriggerSoftware"), "촬영 명령 보내기")

    # 2) 각 카메라에서 영상을 받는다. 하드웨어 트리거라면 외부 신호가 올 때까지 여기서 기다린다.
    images = []
    for cam in cams:
        frame = mv.MV_FRAME_OUT()
        ctypes.memset(ctypes.byref(frame), 0, ctypes.sizeof(frame))
        check(cam.MV_CC_GetImageBuffer(frame, args.timeout_ms),
              "영상 받기 (시간 초과라면: USB 대역폭 부족이거나, 하드웨어 트리거 신호가 안 들어오는 것)")
        try:
            images.append(decode_frame(mv, cam, frame))
        finally:
            cam.MV_CC_FreeImageBuffer(frame)   # 받은 버퍼는 반드시 돌려줘야 다음 영상을 받을 수 있다
    return images


# ═══════════════════════════════════════════════════════════════════════════
#  명령: 목록 / 위치 확인 / 촬영
# ═══════════════════════════════════════════════════════════════════════════

def command_list(devices: list[dict]):
    print(f"연결된 카메라 {len(devices)}대")
    for d in devices:
        print(f"   시리얼 {d['serial']}   모델 {d['model']}")


def command_identify(mv, devices: list[dict], args):
    """각 카메라로 한 장씩 찍어 시리얼번호 이름으로 저장한다 → 어느 카메라가 어느 자리인지 눈으로 확인하는 용도."""
    out = Path(args.out or "data/identify")
    cams = [open_camera(mv, d, args) for d in devices]
    try:
        images = grab_all(mv, cams, args)
    finally:
        for cam in cams:
            close_camera(cam)
    for device, image in zip(devices, images):
        save_image(out / f"{device['serial']}.png", image)
    print(f"{len(images)}장 저장 → {out}")

    if not Path(MAPPING_FILE).exists():
        # 초안: 시리얼번호 순서대로 왼쪽 위부터 채운다 (실제 위치와 다를 테니 반드시 고쳐야 한다)
        # 고치기 쉽도록 카메라 한 대를 한 줄에 적는다:   "시리얼번호": [행, 열]
        lines = [f'  "{d["serial"]}": [{n // GRID_COLS}, {n % GRID_COLS}]' for n, d in enumerate(devices)]
        Path(MAPPING_FILE).write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
        print(f"{MAPPING_FILE} 초안을 만들었습니다. 저장된 사진을 보고 각 시리얼번호의 [행, 열]을 실제 위치로 고치세요.")


def command_capture(mv, devices: list[dict], args):
    """cameras.json 의 배치대로 9대를 찍어 cam_행_열.png (여러 프레임이면 .mp4 도) 로 저장한다."""
    if not Path(MAPPING_FILE).exists():
        raise SystemExit(f"{MAPPING_FILE} 이 없습니다. 먼저 'python capture_hikrobot.py --identify' 를 실행하세요.")
    # utf-8-sig: 메모장으로 고쳐 저장하면 파일 맨 앞에 보이지 않는 표식(BOM)이 붙는데, 그것까지 읽어 넘기는 설정
    mapping = json.loads(Path(MAPPING_FILE).read_text(encoding="utf-8-sig"))

    # 격자의 각 자리에 어느 카메라가 오는지 정리하고, 빠진 자리나 겹친 자리가 없는지 확인한다
    by_serial = {d["serial"]: d for d in devices}
    ordered = {}
    for serial, (row, col) in mapping.items():
        if serial not in by_serial:
            raise SystemExit(f"{MAPPING_FILE} 에 있는 카메라 {serial} 이 연결되어 있지 않습니다. (--list 로 확인)")
        if (row, col) in ordered:
            raise SystemExit(f"{MAPPING_FILE}: 자리 [{row}, {col}] 에 카메라가 둘 이상 배정되어 있습니다.")
        ordered[(row, col)] = by_serial[serial]
    positions = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
    missing = [p for p in positions if p not in ordered]
    if missing:
        raise SystemExit(f"{MAPPING_FILE}: 카메라가 배정되지 않은 자리가 있습니다: {missing}")

    out = Path(args.out or "data/real")
    out.mkdir(parents=True, exist_ok=True)
    cams = [open_camera(mv, ordered[p], args) for p in positions]
    writers = []
    try:
        for n in range(args.frames):
            started = time.time()
            images = grab_all(mv, cams, args)

            if n == 0:   # 첫 프레임은 항상 정지 영상으로 저장 (캘리브레이션과 그림에 쓴다)
                for (r, c), image in zip(positions, images):
                    save_image(out / f"cam_{r}_{c}.png", image)
                print(f"정지 영상 {len(images)}장 저장 ({images[0].shape[1]}x{images[0].shape[0]}) → {out}")
                if args.frames > 1:
                    height, width = images[0].shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writers = [cv2.VideoWriter(str(out / f"cam_{r}_{c}.mp4"), fourcc, args.fps, (width, height))
                               for r, c in positions]
            for writer, image in zip(writers, images):
                writer.write(image)

            # 정해진 프레임 간격(1/fps 초)을 맞추기 위해 남는 시간만큼 쉰다
            if args.frames > 1:
                time.sleep(max(0.0, 1.0 / args.fps - (time.time() - started)))
                if (n + 1) % 10 == 0:
                    print(f"   {n + 1}/{args.frames} 프레임")
    finally:
        for writer in writers:
            writer.release()
        for cam in cams:
            close_camera(cam)
    if args.frames > 1:
        print(f"동영상 {NUM_CAMS}개 저장 ({args.frames} 프레임, {args.fps} fps)")


def main():
    parser = argparse.ArgumentParser(description="HIKROBOT 카메라 9대 촬영")
    parser.add_argument("--list", action="store_true", help="연결된 카메라 목록만 출력")
    parser.add_argument("--identify", action="store_true", help="카메라마다 한 장씩 찍어 시리얼번호 이름으로 저장")
    parser.add_argument("--out", help="저장 폴더 (기본: data/real, --identify 일 때는 data/identify)")
    parser.add_argument("--frames", type=int, default=1, help="찍을 프레임 수 (2 이상이면 동영상도 저장)")
    parser.add_argument("--fps", type=float, default=10.0, help="동영상을 찍을 때 초당 프레임 수")
    parser.add_argument("--exposure-us", type=float, help="노출 시간(마이크로초). 9대에 똑같이 적용")
    parser.add_argument("--gain-db", type=float, help="게인(dB). 9대에 똑같이 적용")
    parser.add_argument("--trigger", default="software", choices=["software", "hardware"], help="촬영 신호 방식")
    parser.add_argument("--trigger-line", default="Line2", choices=["Line0", "Line1", "Line2", "Line3"],
                        help="하드웨어 트리거 신호를 받을 단자 번호. 기본값 Line2는 이 리그의 카메라에 저장돼 있던 값이다"
                             " (실제 배선은 신호를 넣어 보지 않아 미확인)")
    parser.add_argument("--timeout-ms", type=int, default=3000, help="영상 한 장을 기다리는 최대 시간")
    parser.add_argument("--sdk-path", help="MvCameraControl_class.py 가 있는 MvImport 폴더 (자동으로 못 찾을 때)")
    parser.add_argument("--profile", help="카메라별 색 비율 프로필(JSON, experiments/make_camera_profile.py 로 만든다)")
    args = parser.parse_args()
    args.profile_data = load_profile(args.profile)

    mv = import_sdk(args.sdk_path)
    if hasattr(mv.MvCamera, "MV_CC_Initialize"):   # 새 버전 SDK(4.3 이상)는 시작할 때 초기화가 필요하다
        mv.MvCamera.MV_CC_Initialize()
    try:
        devices = list_devices(mv)
        if not devices:
            raise SystemExit("연결된 카메라가 없습니다. USB 연결과 전원을 확인하고, MVS 프로그램에서는 보이는지 확인하세요.")
        if args.list:
            command_list(devices)
        elif args.identify:
            command_identify(mv, devices, args)
        else:
            command_capture(mv, devices, args)
    finally:
        if hasattr(mv.MvCamera, "MV_CC_Finalize"):
            mv.MvCamera.MV_CC_Finalize()


if __name__ == "__main__":
    main()
