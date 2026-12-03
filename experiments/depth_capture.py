"""
experiments/depth_capture.py — 과제 1-2(깊이 추정) 촬영 도구: 두 카메라 화면을 보면서 9대를 원본 해상도로 찍는다

과제 1-2 는 카메라 2대(기본: 가운데 cam_1_1 + 오른쪽 cam_1_2, 가로 간격 105mm)로 깊이를 구한다.
보정(K)에서는 체커보드 전체가 두 카메라 모두에 들어와야 하므로, 화면에 두 카메라만 크게 띄우고
체커보드 안쪽 모서리(기본 9x6)를 찾으면 초록, 못 찾으면 빨강으로 표시한다.

    스페이스 : 지금 9대를 원본 해상도(3072x2048)로 한 번에 찍어 저장한다 (판을 잠깐 멈춘 상태에서)
    [ / ]    : 노출 줄이기 / 늘리기 (밝은 곳이 255 에 닿는 비율 clip% 가 0 에 가깝게)
    q, Esc   : 끝내기 — 카메라 설정은 원래 값으로 되돌린다 (창을 그냥 닫아도 된다)

 저장: data/depth/<세트>/shot_NN/cam_행_열.png  +  data/depth/<세트>/capture_log.json (조건과 장마다의 모서리 검출 결과)

 사용법 (video-stitching 폴더에서):
   python experiments/depth_capture.py K                       # 보정용 체커보드, 15~20장
   python experiments/depth_capture.py P_110 --note "판까지 1.10m"
   python experiments/depth_capture.py S --no-board --note "상자 0.98m, 책 1.12m, 판 1.21m"

 카메라 9대는 늘 같이 찍는다(나중에 어떤 쌍이든 고를 수 있게). 미리보기는 빠르게 하려고 두 대만 찍는다.
 화이트밸런스 자동은 끄고, 카메라 색 프로필(experiments/camera_profile.json)을 넣는다. 닫을 때 모두 원래 값으로 돌아간다.
"""

import argparse
import ctypes
import json
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from capture_hikrobot import (check, close_camera, decode_frame, import_sdk, list_devices,  # noqa: E402
                              load_profile, open_camera)
from live_view import arrange  # noqa: E402
from stitch import save_image  # noqa: E402

PREVIEW_SCALE = 0.25          # 미리보기와 모서리 찾기는 1/4 크기(768x512)에서
WINDOW = "depth capture (space: save 9 cams, [ ]: exposure, q: quit)"


def grab(mv, cams: list, timeout_ms: int) -> list[np.ndarray]:
    """주어진 카메라들에 촬영 명령을 먼저 다 보내고(같은 순간), 한 장씩 받아 BGR 로 돌려준다."""
    for cam in cams:
        check(cam.MV_CC_SetCommandValue("TriggerSoftware"), "촬영 명령")
    images = []
    for cam in cams:
        frame = mv.MV_FRAME_OUT()
        ctypes.memset(ctypes.byref(frame), 0, ctypes.sizeof(frame))
        check(cam.MV_CC_GetImageBuffer(frame, timeout_ms), "영상 받기")
        try:
            images.append(decode_frame(mv, cam, frame))
        finally:
            cam.MV_CC_FreeImageBuffer(frame)
    return images


def find_board(image: np.ndarray, board: tuple[int, int], robust: bool = True):
    """1/4 크기에서 체커보드 안쪽 모서리를 찾는다. 찾으면 원본 좌표의 모서리 배열, 못 찾으면 None."""
    small = cv2.resize(image, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, board, flags)
    if not found and robust:
        # 흐리거나(초점 밖) 어두울 때 더 잘 찾는 방법으로 한 번 더 (조금 느리다. 무늬가 많은 장면에서는 1초 넘게 걸리기도 한다)
        found, corners = cv2.findChessboardCornersSB(gray, board, cv2.CALIB_CB_NORMALIZE_IMAGE)
    return corners.reshape(-1, 1, 2) / PREVIEW_SCALE if found else None


# 두 카메라가 함께 보는 범위 (가로로 이웃한 쌍, 거리 1.1m 기준).
# 이웃 간격 105mm, 초점거리 약 10417px(25mm / 2.4µm) → 1.1m 에서 두 영상은 가로로 약 994px 어긋난다.
# 왼쪽 카메라에서는 x ≥ 994, 오른쪽 카메라에서는 x ≤ 3072 - 994 인 곳이 함께 보이는 곳이다(1.0m 면 1094, 1.2m 면 911).
OVERLAP_SHIFT = {1.0: 1094, 1.1: 994, 1.2: 911}


def set_overlap_shift(shift_at_1100: float):
    """쌍의 간격이 105mm 가 아닐 때(예: 1x4): 1.1m 에서 두 영상이 어긋나는 픽셀 수를 주면 1.0/1.2m 선도 그에 맞춘다."""
    OVERLAP_SHIFT.update({1.0: shift_at_1100 * 1.1 / 1.0, 1.1: shift_at_1100, 1.2: shift_at_1100 * 1.1 / 1.2})


def draw_overlap(small, side: str):
    """미리보기에 함께 보는 범위의 경계선을 그린다. side = 'left'(왼쪽 카메라) 또는 'right'."""
    w = small.shape[1] / PREVIEW_SCALE
    for z, shift in OVERLAP_SHIFT.items():
        x = shift if side == "left" else w - shift
        xs = int(x * PREVIEW_SCALE)
        thick = 3 if z == 1.1 else 1
        cv2.line(small, (xs, 40), (xs, small.shape[0] - 40), (0, 255, 255), thick)
    label_x = int((OVERLAP_SHIFT[1.1] if side == "left" else 8 / PREVIEW_SCALE) * PREVIEW_SCALE) + 6
    cv2.putText(small, "put the whole board on this side" if side == "left" else "", (label_x, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if side == "right":
        xr = int((w - OVERLAP_SHIFT[1.1]) * PREVIEW_SCALE)
        cv2.putText(small, "put the whole board on this side", (max(6, xr - 270), 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1)


def brightness(image: np.ndarray) -> tuple[float, float]:
    """(밝기 상위 1% 값, 255 에 닿은 화소 비율 %)"""
    sub = image[::4, ::4]
    return float(np.percentile(sub, 99)), float((sub >= 254).any(axis=2).mean() * 100)


def tile(image, name, corners, board, show_board, exposure_ms, side=None):
    small = cv2.resize(image, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE, interpolation=cv2.INTER_AREA)
    p99, clip = brightness(image)
    if side:
        draw_overlap(small, side)
    if show_board:
        if corners is not None:
            cv2.drawChessboardCorners(small, board, (corners * PREVIEW_SCALE).astype(np.float32), True)
        color = (0, 200, 0) if corners is not None else (0, 0, 255)
        status = "board OK" if corners is not None else "board NOT found"
        cv2.rectangle(small, (0, 0), (small.shape[1] - 1, small.shape[0] - 1), color, 6)
    else:
        color, status = (255, 255, 255), ""
    cv2.putText(small, f"{name}  {status}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    hint = "  TOO DARK: press ]" if p99 < 60 else ("  TOO BRIGHT: press [" if clip > 0.1 else "")
    cv2.putText(small, f"exposure {exposure_ms:.0f} ms   p99 {p99:.0f}   clip {clip:.2f}%{hint}", (12, small.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if hint else (255, 255, 255), 2)
    return small


def main():
    parser = argparse.ArgumentParser(description="과제 1-2 촬영: 두 카메라를 보며 9대를 원본 해상도로 찍기")
    parser.add_argument("set_name", help="세트 이름 (예: K, P_110, P_120, S). data/depth/<세트> 에 저장")
    parser.add_argument("--pair", help="화면에 띄울 두 카메라 (행_열). 기본: 3x3 은 1_1,1_2 (가운데 + 오른쪽), --mapping 을 주면 0_0,0_1")
    parser.add_argument("--overlap-shift", type=float,
                        help="경계선용: 이 쌍이 1.1m 에서 가로로 어긋나는 픽셀 수(원본 해상도). 기본 994 (3x3 이웃 105mm)")
    parser.add_argument("--mapping", help="시리얼 → [행, 열] 배치 파일 (예: experiments/cameras_1x4.json). 주지 않으면 cameras.json(3x3, 9대). 저장은 이 파일에 있는 카메라 모두")
    parser.add_argument("--board", default="9x6", help="체커보드 안쪽 모서리 수 (가로x세로)")
    parser.add_argument("--no-board", action="store_true", help="체커보드를 찾지 않는다 (P, S 세트)")
    parser.add_argument("--exposure-us", type=float, default=72000.0, help="시작 노출(µs). 원본 해상도, F4 에서 흰 판 기준 72ms")
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--profile", default=str(ROOT / "experiments" / "camera_profile.json"),
                        help="카메라별 색 비율 프로필 (''이면 쓰지 않음)")
    parser.add_argument("--note", default="", help="기록에 남길 메모 (줄자로 잰 거리 등)")
    parser.add_argument("--out", default=str(ROOT / "data" / "depth"))
    parser.add_argument("--timeout-ms", type=int, default=3000)
    args = parser.parse_args()

    board = tuple(int(v) for v in args.board.lower().split("x"))
    if args.overlap_shift:
        set_overlap_shift(args.overlap_shift)
    pair_text = args.pair or ("0_0,0_1" if args.mapping else "1_1,1_2")
    pair = [tuple(int(v) for v in p.split("_")) for p in pair_text.split(",")]
    out = Path(args.out) / args.set_name
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "capture_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {"set": args.set_name, "shots": []}

    mv = import_sdk()
    devices = list_devices(mv)
    if args.mapping:
        mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8-sig"))      # {"시리얼": [행, 열]}
        by_serial = {d["serial"]: d for d in devices}
        missing = [s for s in mapping if s not in by_serial]
        if missing:
            raise SystemExit(f"{args.mapping} 의 카메라가 연결되어 있지 않습니다: {missing}")
        slots = {tuple(rc): by_serial[s] for s, rc in mapping.items()}
    else:
        slots = arrange(devices)
        if len(slots) != 9:
            raise SystemExit(f"카메라가 9대가 아닙니다 ({len(slots)}대). 1x4 등은 --mapping 을 주세요")
    cam_args = types.SimpleNamespace(trigger="software", trigger_line="Line2", exposure_us=args.exposure_us,
                                     gain_db=args.gain_db, timeout_ms=args.timeout_ms,
                                     profile_data=load_profile(args.profile) if args.profile else None)
    positions = sorted(slots)
    cams = {}
    exposure = args.exposure_us
    try:
        for p in positions:
            cams[p] = open_camera(mv, slots[p], cam_args)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1536, 512)
        print(f"[{args.set_name}] 스페이스 = 9대 저장, [ ] = 노출, q = 끝. 저장 위치 {out}", flush=True)
        while True:
            images = grab(mv, [cams[p] for p in pair], args.timeout_ms)
            found = [None if args.no_board else find_board(im, board) for im in images]
            # 가로로 이웃한 쌍(같은 행, 열이 1 차이)이면 함께 보는 범위의 경계선을 그린다
            horizontal = pair[0][0] == pair[1][0] and pair[1][1] - pair[0][1] == 1
            sides = ["left", "right"] if horizontal else [None, None]
            view = np.hstack([tile(im, f"cam_{p[0]}_{p[1]}", c, board, not args.no_board, exposure / 1000, side)
                              for im, p, c, side in zip(images, pair, found, sides)])
            cv2.putText(view, f"saved {len(log['shots'])}", (view.shape[1] - 170, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("["), ord("]")):
                exposure = float(np.clip(exposure * (0.8 if key == ord("[") else 1.25), 1000, 2_000_000))
                for cam in cams.values():
                    check(cam.MV_CC_SetFloatValue("ExposureTime", exposure), "노출 바꾸기")
                print(f"   노출 {exposure / 1000:.1f} ms", flush=True)
            if key == ord(" "):
                started = time.time()
                full = grab(mv, [cams[p] for p in positions], args.timeout_ms)       # 9대를 같은 순간에
                n = len(log["shots"]) + 1
                shot_dir = out / f"shot_{n:02d}"
                shot_dir.mkdir(parents=True, exist_ok=True)
                for p, im in zip(positions, full):
                    save_image(shot_dir / f"cam_{p[0]}_{p[1]}.png", im)
                record = {"shot": shot_dir.name, "time": datetime.now().isoformat(timespec="seconds"),
                          "exposure_us": exposure, "gain_db": args.gain_db}
                if not args.no_board:     # 저장한 영상에서 다시 찾는다 (미리보기와 순간이 다를 수 있으므로)
                    record["board_found"] = {f"cam_{p[0]}_{p[1]}": find_board(full[positions.index(p)], board) is not None
                                             for p in positions}
                    pair_ok = all(record["board_found"][f"cam_{p[0]}_{p[1]}"] for p in pair)
                    record["pair_ok"] = pair_ok
                log["shots"].append(record)
                log.update({"board": args.board, "pair": pair_text, "mapping": args.mapping, "profile": args.profile, "note": args.note,
                            "image_size": [full[0].shape[1], full[0].shape[0]]})
                log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
                ok = "" if args.no_board else ("  두 카메라 모두 체커보드 OK" if record["pair_ok"] else "  ※ 한쪽에서 체커보드를 못 찾음")
                print(f"   저장 {shot_dir.name} ({time.time() - started:.1f}초){ok}", flush=True)
    finally:
        cv2.destroyAllWindows()
        for cam in cams.values():
            close_camera(cam)
    print(f"끝: {len(log['shots'])}장 → {out}")


if __name__ == "__main__":
    main()
