"""
experiments/check_hw_trigger.py — 카메라 9대에 하드웨어 트리거 신호(Line2)가 들어오는지 짧게 확인한다

9대를 하드웨어 트리거 모드(Line2, 올라가는 순간)로 열고, 소프트웨어 촬영 명령은 보내지 않은 채 몇 초 기다린다.
그동안 각 카메라의 Line2 전압 상태(LineStatus)를 계속 읽고, 들어온 프레임 수를 센다. 닫을 때 원래 설정으로 되돌린다.
  - 프레임 0장 + Line2 가 계속 False → 신호원이 없다(또는 배선이 안 됨)
  - 9대 모두 같은 수의 프레임 → 신호가 있다. live_stitch 를 하드웨어 트리거로 바꾸면 9대가 같은 순간에 찍는다
    (지금은 소프트웨어 명령 9개가 6ms 에 걸쳐 나가서 찍는 순간이 카메라마다 다르다)
2026-12-03 확인: 리그에 수동 버튼이 있고 9대의 Line2 에 같이 연결돼 있다. 누르는 동안(약 0.4초) Line2 가 9대에서
  2ms 안에 함께 켜지고, 한 번 누를 때 9대가 한 장씩 찍힌다(6번 → 6장씩, 받은 시각 차이 0.01초 이내).
  버튼을 안 누르면 신호가 없다(처음 6초 확인에서 0장이었던 이유). 한 번에 한 장이라 실시간 영상(초당 10장)에는 못 쓴다.

버튼 같은 신호원을 시험할 때는 길게 기다리게 하고 그동안 버튼을 몇 번 누른다:  python experiments/check_hw_trigger.py 120
  카메라마다 받는 스레드를 따로 두고, 그동안 9대의 입력 단자 전압(LineStatusAll, 단자별 비트)을 계속 읽어 바뀐 순간을 기록한다.

 사용법:  python experiments/check_hw_trigger.py [기다릴 초, 기본 6]
"""
import ctypes
import sys
import threading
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
stop = threading.Event()


def grab_loop(cam, out, t0):
    """하드웨어 신호로 찍힌 프레임을 받는 대로 (받은 시각, 프레임 번호, 카메라 시계) 로 기록한다."""
    while not stop.is_set():
        fr = mv.MV_FRAME_OUT(); ctypes.memset(ctypes.byref(fr), 0, ctypes.sizeof(fr))
        if cam.MV_CC_GetImageBuffer(fr, 300) == 0:
            i = fr.stFrameInfo
            out.append((time.perf_counter() - t0, i.nFrameNum, (i.nDevTimeStampHigh << 32) | i.nDevTimeStampLow))
            cam.MV_CC_FreeImageBuffer(fr)


def line_bits(cam):
    """입력·출력 단자 전체의 전압을 비트로 읽는다 (bit k = Line k). 못 읽으면 None."""
    v = mv.MVCC_INTVALUE()
    return int(v.nCurValue) if cam.MV_CC_GetIntValue("LineStatusAll", v) == 0 else None


try:
    for d in devices:
        cams.append(open_camera(mv, d, args))
    frames = {c.serial: [] for c in cams}
    t0 = time.perf_counter()
    threads = [threading.Thread(target=grab_loop, args=(c, frames[c.serial], t0), daemon=True) for c in cams]
    for th in threads:
        th.start()
    print(f"{WAIT_S:.0f}초 동안 기다립니다 (Line2 하드웨어 트리거, 올라가는 순간). 버튼이 있으면 지금 눌러 보세요.", flush=True)
    last = {c.serial: line_bits(c) for c in cams}
    first = dict(last)
    changes = {c.serial: [] for c in cams}
    while time.perf_counter() - t0 < WAIT_S:
        for cam in cams:
            b = line_bits(cam)
            if b is not None and b != last[cam.serial]:
                changes[cam.serial].append((round(time.perf_counter() - t0, 3), b))
                last[cam.serial] = b
        time.sleep(0.005)
    stop.set()
    for th in threads:
        th.join(1.0)
    print(f"\n{WAIT_S:.0f}초 결과 (단자 상태는 비트: bit0=Line0, bit1=Line1, bit2=Line2 ...)")
    for cam in cams:
        f, ch = frames[cam.serial], changes[cam.serial]
        print(f"  {cam.serial[-3:]}: 프레임 {len(f):3d}장   처음 단자 상태 {first[cam.serial]}   바뀐 횟수 {len(ch)}"
              + (f"   처음 바뀐 것 {ch[:6]}" if ch else ""))
    if any(frames.values()):
        print("\n 받은 시각(초) — 카메라별:")
        for cam in cams:
            print(f"  {cam.serial[-3:]}: " + " ".join(f"{x[0]:.2f}" for x in frames[cam.serial][:20]))
        # 같은 번째 프레임끼리 카메라 시계 차이는 카메라마다 시계 기준이 달라 의미가 없으므로, 받은 시각만 비교한다
finally:
    stop.set()
    for cam in cams:
        close_camera(cam)
