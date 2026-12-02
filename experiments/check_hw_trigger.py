"""
experiments/check_hw_trigger.py — 카메라 9대에 하드웨어 트리거 신호(Line2)가 들어오는지 짧게 확인한다

9대를 하드웨어 트리거 모드(Line2, 올라가는 순간)로 열고, 소프트웨어 촬영 명령은 보내지 않은 채 몇 초 기다린다.
그동안 각 카메라의 Line2 전압 상태(LineStatus)를 계속 읽고, 들어온 프레임 수를 센다. 닫을 때 원래 설정으로 되돌린다.
  - 프레임 0장 + Line2 가 계속 False → 신호원이 없다(또는 배선이 안 됨)
  - 9대 모두 같은 수의 프레임 → 신호가 있다. live_stitch 를 하드웨어 트리거로 바꾸면 9대가 같은 순간에 찍는다
    (지금은 소프트웨어 명령 9개가 6ms 에 걸쳐 나가서 찍는 순간이 카메라마다 다르다)
2026-12-03 확인: 6초 동안 9대 모두 0장, Line2 계속 False → 신호 없음.

 사용법:  python experiments/check_hw_trigger.py [기다릴 초, 기본 6]
"""
import ctypes
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from capture_hikrobot import import_sdk, list_devices, open_camera, close_camera  # noqa: E402

WAIT_S = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
mv = import_sdk()
devices = list_devices(mv)
args = types.SimpleNamespace(trigger="hardware", trigger_line="Line2", exposure_us=18000.0, gain_db=0.0,
                             timeout_ms=3000, profile_data=None)
cams = []
try:
    for d in devices:
        cams.append(open_camera(mv, d, args))
    # LineSelector 원래 값을 기억해 두고(끝나면 되돌림) Line2 를 골라 전압 상태를 읽는다
    orig_sel = []
    for cam in cams:
        e = mv.MVCC_ENUMVALUE(); cam.MV_CC_GetEnumValue("LineSelector", e); orig_sel.append(e.nCurValue)
        r = cam.MV_CC_SetEnumValueByString("LineSelector", "Line2")
        if r != 0:
            print(cam.serial, "LineSelector Line2 failed", hex(r))
    frames = {c.serial: [] for c in cams}
    levels = {c.serial: set() for c in cams}
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < WAIT_S:
        for cam in cams:
            b = ctypes.c_bool(False)
            if cam.MV_CC_GetBoolValue("LineStatus", b) == 0:
                levels[cam.serial].add(bool(b.value))
            fr = mv.MV_FRAME_OUT(); ctypes.memset(ctypes.byref(fr), 0, ctypes.sizeof(fr))
            if cam.MV_CC_GetImageBuffer(fr, 20) == 0:
                i = fr.stFrameInfo
                frames[cam.serial].append((time.perf_counter() - t0, i.nFrameNum, (i.nDevTimeStampHigh << 32) | i.nDevTimeStampLow))
                cam.MV_CC_FreeImageBuffer(fr)
    for cam, sel in zip(cams, orig_sel):
        cam.MV_CC_SetEnumValue("LineSelector", sel)
    print(f"waited {WAIT_S:.0f} s in hardware-trigger mode (Line2, rising edge)")
    for cam in cams:
        f = frames[cam.serial]
        print(f"  {cam.serial[-3:]}: frames {len(f):3d}   Line2 levels seen {sorted(levels[cam.serial])}"
              + (f"   first at {f[0][0]:.2f}s, last at {f[-1][0]:.2f}s" if f else ""))
finally:
    for cam in cams:
        close_camera(cam)
