"""
experiments/capture_1x4.py — 1x4 리그 깊이 촬영 도구 (계획: experiments/depth_1x4_plan.md)

카메라 4대(experiments/cameras_1x4.json, 리그 뒤에서 왼→오 [0,0]~[0,3])를 늘 같은 순간에, 원본 3072x2048 PNG 로 찍는다.
--mapping cameras.json 을 주면 3x3 9대도 같은 방식으로 찍는다(시야각 실험: capture_fov.bat). 미리보기는 배치대로 격자로 놓는다.
칸마다 "focus" = 영상 가운데 512x512 의 라플라시안 분산(클수록 선명). 같은 장면에서 초점 링을 돌려 가장 큰 값에 맞춘다.
화면에는 4대를 나란히 띄우고, 체커보드를 찾으면 카메라마다 초록/빨강으로, 판의 기울기(도)와 함께 보여 준다.
아래 띠에는 6개 쌍(0-1, 1-2, 2-3, 0-2, 1-3, 0-3)마다 "두 카메라 모두 찾은 장 수 / 그중 20도 넘게 기울인 장 수"를
누적해서 보여 준다(쌍마다 12장 이상, 그중 절반 이상 기울인 것이 목표 → 채우면 초록).

    스페이스 : 4대를 같은 순간에 찍어 저장 (--burst N 이면 연달아 N 장: P0x5 처럼 건드리지 않고 여러 장)
               --delay 초 를 주면 스페이스 뒤 그만큼 기다렸다 찍는다(손을 빼고 물러날 시간). 기다리는 중 스페이스 = 취소
    --overlap: 이웃 카메라끼리(가로·세로) 몇 % 겹치는지와 어긋난 각도를 칸 경계에 실시간으로 표시한다 (각도를 벌린 리그를 맞출 때).
               초록 = 30% 이상 겹치고 같은 점 20개 이상(스티칭 가능), 주황 = 15~30% 또는 같은 점이 적음, 빨강 = 15% 미만이나 못 맞춤
    1 ~ 9    : 그 카메라(배치 순서: 1 = 왼쪽 위 … 9 = 오른쪽 아래)의 가운데를 원본 크기(1:1)로 크게 보기 — 초점 확인용. 0 이나 같은 숫자 = 격자로
               (격자 미리보기는 속도 때문에 1/6 로 줄인 그림이라 흐려 보인다. 저장은 늘 원본 3072x2048 PNG)
    [ / ]    : 노출 줄이기 / 늘리기 (계획: 세트 사이에 값을 바꾸지 않는다. 바꾸면 기록에 남는다)
    q, Esc   : 끝내기 — 카메라 설정은 원래 값으로 되돌린다

 저장 (사용자 지시: 전부 남긴다. 지우지 않는다)
    data/depth_1x4/<세트>/shot_NN/cam_0_c.png     원본 4장 (색 복원한 BGR, 무손실 PNG)
    data/depth_1x4/<세트>/shot_NN/shot.json       그 장의 시각·노출·카메라별 체커보드 검출·기울기
    data/depth_1x4/<세트>/shot_NN/preview.jpg     그 순간의 미리보기 화면
    data/depth_1x4/<세트>/set.json                세트 기록: 시리얼·자리·노출·게인·화이트밸런스(카메라별 색 비율)·픽셀 형식·
                                                   장면 설명(--desc)·자로 잰 값(--measure)·특이 사항(--note)·장마다의 요약·쌍별 누적

 사용법 (video-stitching 폴더에서):
    python experiments/capture_1x4.py K --desc "체커보드 8mm, 다섯 자리 x 6자세" --square-mm 8.0
    python experiments/capture_1x4.py P0 --no-board --burst 5 --desc "무늬 판, 초점 거리, 리그와 나란히" --measure "줄자=920mm"
    python experiments/capture_1x4.py T --no-board --desc "판 + 상자 + ArUco" --measure "상자 두께=45.5mm"
"""

import argparse
import json
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from capture_hikrobot import close_camera, check, import_sdk, list_devices, load_profile, open_camera  # noqa: E402
from depth_capture import brightness, find_board, grab  # noqa: E402

TILE_W = 512                      # 미리보기 한 칸의 가로 (3072 의 1/6)
NEED_SHOTS, NEED_TILT_DEG = 12, 20.0
WINDOW = "1x4 capture (space: save, [ ]: exposure, q: quit)"


def board_tilt(corners: np.ndarray, board: tuple[int, int], square_mm: float, focal_px: float, size) -> float:
    """체커보드가 카메라 정면에서 몇 도 기울었는가 (공칭 초점거리로 solvePnP). 대략값이면 된다."""
    obj = np.array([[x, y, 0] for y in range(board[1]) for x in range(board[0])], np.float32) * square_mm
    K = np.array([[focal_px, 0, (size[0] - 1) / 2], [0, focal_px, (size[1] - 1) / 2], [0, 0, 1]], np.float64)
    ok, rvec, _ = cv2.solvePnP(obj, corners.reshape(-1, 1, 2).astype(np.float32), K, None)
    if not ok:
        return float("nan")
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    return float(np.degrees(np.arccos(min(1.0, abs(normal[2])))))


def pair_stats(shots: list[dict], names: list[str]) -> dict:
    """쌍마다 (두 카메라 모두 찾은 장 수, 그중 20도 넘게 기울인 장 수)."""
    stats = {}
    for a, b in combinations(range(len(names)), 2):
        both = [s for s in shots if s.get("found", {}).get(names[a]) and s["found"].get(names[b])]
        tilted = [s for s in both if max(s["tilt"].get(names[a]) or 0, s["tilt"].get(names[b]) or 0) > NEED_TILT_DEG]
        stats[f"{a}-{b}"] = {"both": len(both), "tilted": len(tilted)}
    return stats


def draw_countdown(view, left):
    """--delay 로 기다리는 동안 남은 초를 화면 가운데에 크게 그린다."""
    h, w = view.shape[:2]
    text = str(max(0, int(np.ceil(left))))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 6, 14)
    org = ((w - tw) // 2, (h + th) // 2 - 40)
    cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 6, (0, 0, 0), 24)
    cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, 6, (0, 0, 255), 14)
    cv2.putText(view, "SAVE IN (space: cancel)", (w // 2 - 190, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)


def focus_measure(im) -> float:
    """영상 가운데 512x512 의 라플라시안 분산. 장면이 같을 때만 비교된다(초점 링을 돌리며 가장 큰 값을 찾는 용도)."""
    h, w = im.shape[:2]
    crop = cv2.cvtColor(im[h // 2 - 256:h // 2 + 256, w // 2 - 256:w // 2 + 256], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(crop, cv2.CV_32F).var())


OVERLAP_SCALE = 1 / 6            # 겹침 계산은 1/6 크기(512x341)에서 한다
FOCAL_PX = 10417.0               # 각도 환산용: 25mm / 2.4µm
_LOCAL = threading.local()       # SIFT 객체는 스레드마다 따로 (여러 스레드가 하나를 같이 쓰지 않게)


def _features(im):
    if not hasattr(_LOCAL, "sift"):
        _LOCAL.sift = cv2.SIFT_create(1500)
    small = cv2.resize(im, None, fx=OVERLAP_SCALE, fy=OVERLAP_SCALE, interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    kp, desc = _LOCAL.sift.detectAndCompute(gray, None)
    return np.float32([k.pt for k in kp]), desc, gray.shape[::-1]


def _pair_overlap(fa, fb):
    """두 카메라 영상의 겹침. A 의 점을 B 로 옮기는 호모그래피로 A 의 테두리를 B 에 그려, B 화면 넓이 중 몇 %가 A 와 겹치는지."""
    (pa, da, (w, h)), (pb, db, _) = fa, fb
    if da is None or db is None or len(pa) < 10 or len(pb) < 10:
        return {"inliers": 0}
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        return {"inliers": len(good)}
    src = pa[[m.queryIdx for m in good]]; dst = pb[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or np.linalg.det(H[:2, :2]) <= 0:
        return {"inliers": 0}
    inliers = int(mask.sum())
    rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    quad = cv2.perspectiveTransform(rect[None], H)[0]
    if not cv2.isContourConvex(quad.astype(np.float32)):
        return {"inliers": inliers}
    area, _ = cv2.intersectConvexConvex(quad, rect)
    centre = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0]
    dx, dy = (centre - [w / 2, h / 2]) / OVERLAP_SCALE                    # 원본 픽셀
    return {"inliers": inliers, "overlap": round(float(area / (w * h) * 100), 1),
            "angle_x": round(float(np.degrees(np.arctan(dx / FOCAL_PX))), 2),
            "angle_y": round(float(np.degrees(np.arctan(dy / FOCAL_PX))), 2)}


def neighbor_overlaps(images, names, grid, pool=None):
    """격자에서 가로·세로로 이웃한 쌍마다 겹침(%)·같은 점 수·어긋난 각도. {"cam_0_0-cam_0_1": {...}, ...}"""
    feats = list(pool.map(_features, images)) if pool is not None else [_features(im) for im in images]
    at = {tuple(rc): k for k, rc in enumerate(grid)}
    pairs = [(at[(r, c)], at[(r, c + 1)]) for (r, c) in at if (r, c + 1) in at] +             [(at[(r, c)], at[(r + 1, c)]) for (r, c) in at if (r + 1, c) in at]
    jobs = [(feats[a], feats[b]) for a, b in pairs]
    results = list(pool.map(lambda j: _pair_overlap(*j), jobs)) if pool is not None else [_pair_overlap(*j) for j in jobs]
    return {f"{names[a]}-{names[b]}": res for (a, b), res in zip(pairs, results)}


def draw_overlaps(view, overlaps, names, grid, tile_w, tile_h):
    """칸 경계 가운데에 겹침 %와 각도를 그린다. 초록 = 스티칭 가능(30% 이상, 같은 점 20개 이상)."""
    pos = {n: tuple(rc) for n, rc in zip(names, grid)}
    for key, o in overlaps.items():
        a, b = key.split("-")
        (ra, ca), (rb, cb) = pos[a], pos[b]
        if ra == rb:                                       # 가로 이웃: 세로 경계선 위
            x, y, angle = (ca + 1) * tile_w, ra * tile_h + tile_h // 2, o.get("angle_x")
        else:                                              # 세로 이웃: 가로 경계선 위
            x, y, angle = ca * tile_w + tile_w // 2, (ra + 1) * tile_h, o.get("angle_y")
        ov, n = o.get("overlap"), o.get("inliers", 0)
        if ov is None:
            text, color = f"-- ({n})", (0, 0, 255)
        else:
            text = f"{ov:.0f}% {abs(angle):.1f}d"
            color = (0, 200, 0) if ov >= 30 and n >= 20 else (0, 160, 255) if ov >= 15 else (0, 0, 255)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(view, (x - tw // 2 - 6, y - th // 2 - 8), (x + tw // 2 + 6, y + th // 2 + 8), (0, 0, 0), -1)
        cv2.rectangle(view, (x - tw // 2 - 6, y - th // 2 - 8), (x + tw // 2 + 6, y + th // 2 + 8), color, 2)
        cv2.putText(view, text, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def zoom_view(im, name, shape):
    """숫자 키로 고른 카메라의 가운데를 원본 크기(1:1)로 잘라, 격자 화면과 같은 크기로 보여 준다 (초점 확인용)."""
    H, W = shape[:2]
    ch, cw = min(H - 110, im.shape[0]), min(W, im.shape[1])
    y0, x0 = (im.shape[0] - ch) // 2, (im.shape[1] - cw) // 2
    view = np.zeros((H, W, 3), np.uint8)
    view[:ch, :cw] = im[y0:y0 + ch, x0:x0 + cw]
    cv2.putText(view, f"{name}  1:1 center crop   focus {focus_measure(im):.0f}", (10, H - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(view, "0 or same number: back to grid", (10, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    return view


def render(images, names, found, tilts, show_board, exposure_ms, stats, saved, burst, grid=None, pool=None, accent=(0, 255, 255)):
    """grid = 카메라마다 (행, 열). 행이 2개 이상이면 그 배치대로 격자에 놓는다(3x3). 없으면 한 줄.
    pool 을 주면 칸 만들기(줄이기·밝기·초점 값)를 카메라마다 동시에 한다 (9대면 0.25초 → 약 0.06초)."""
    def make_tile(job):
        im, name = job
        t = cv2.resize(im, (TILE_W, TILE_W * im.shape[0] // im.shape[1]), interpolation=cv2.INTER_AREA)
        p99, clip = brightness(im)
        cv2.putText(t, f"focus {focus_measure(im):.0f}", (t.shape[1] - 130, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, accent, 2)
        color = (255, 255, 255)
        if show_board:
            c = found.get(name)
            color = (0, 200, 0) if c is not None else (0, 0, 255)
            if c is not None:
                cv2.drawChessboardCorners(t, BOARD, (c * TILE_W / im.shape[1]).astype(np.float32), True)
            cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), color, 4)
            tilt = tilts.get(name)
            label = f"{name} " + (f"tilt {tilt:4.1f}" if tilt is not None and tilt == tilt else "NOT found")
        else:
            label = name
        cv2.putText(t, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(t, f"p99 {p99:.0f} clip {clip:.2f}%", (8, t.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255) if clip > 0.1 or p99 < 60 else (255, 255, 255), 1)
        return t
    jobs = list(zip(images, names))
    tiles = list(pool.map(make_tile, jobs)) if pool is not None else [make_tile(j) for j in jobs]
    if grid and max(r for r, _ in grid) > 0:
        rows, cols = max(r for r, _ in grid) + 1, max(c for _, c in grid) + 1
        th, tw = tiles[0].shape[:2]
        top = np.zeros((rows * th, cols * tw, 3), np.uint8)
        for t, (r, c) in zip(tiles, grid):
            top[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
            cv2.rectangle(top, (c * tw, r * th), ((c + 1) * tw - 1, (r + 1) * th - 1), (60, 60, 60), 1)
    else:
        top = np.hstack(tiles)
    panel = np.zeros((110, top.shape[1], 3), np.uint8)
    cv2.putText(panel, f"exposure {exposure_ms:.0f} ms   saved {saved}   burst {burst}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, accent, 2)
    if show_board:
        x = 10
        for key, s in stats.items():
            ok = s["both"] >= NEED_SHOTS and s["tilted"] * 2 >= s["both"]
            cv2.putText(panel, f"{key}: {s['both']:2d} ({s['tilted']:2d} tilted)", (x, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 220, 0) if ok else (0, 160, 255), 2)
            x += top.shape[1] // 6
    return np.vstack([top, panel])


def main():
    global BOARD
    parser = argparse.ArgumentParser(description="1x4 리그 깊이 촬영 (4대 동시, 원본 PNG, 전부 저장)")
    parser.add_argument("set_name", help="세트 이름 (K, P0, P-50, P+50, T, S1, S2, K_end ...)")
    parser.add_argument("--desc", default="", help="장면 설명")
    parser.add_argument("--measure", default="", help='자로 잰 값들 (예: "줄자=920mm; 상자 두께=45.5mm")')
    parser.add_argument("--note", default="", help="특이 사항")
    parser.add_argument("--no-board", action="store_true", help="체커보드를 찾지 않는다 (P, T, S)")
    parser.add_argument("--board", default="9x6", help="체커보드 안쪽 모서리 수 '가로x세로'")
    parser.add_argument("--square-mm", type=float, default=8.0, help="칸 한 변 mm (기울기 표시용. 보정에는 실측값을 따로 준다)")
    parser.add_argument("--focal-px", type=float, default=10708.0, help="공칭 초점거리 px (기울기 표시용)")
    parser.add_argument("--burst", type=int, default=1, help="스페이스 한 번에 연달아 찍을 장 수")
    parser.add_argument("--auto-shot", type=float, default=0.0,
                        help="창이 뜨고 이 초가 지나면 스스로 한 번 찍고 끝낸다 (사람이 화면 밖으로 나간 배경 찍기 등)")
    parser.add_argument("--overlap", action="store_true", help="이웃 카메라끼리의 겹침 %%·각도를 칸 경계에 실시간으로 표시 (각도 맞추기용)")
    parser.add_argument("--delay", type=float, default=0.0, help="스페이스를 누르고 몇 초 뒤에 찍을지 (기다리는 중 스페이스 = 취소)")
    parser.add_argument("--exposure-us", type=float, default=72000.0)
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--profile", default=str(ROOT / "experiments" / "camera_profile.json"))
    parser.add_argument("--mapping", default=str(ROOT / "experiments" / "cameras_1x4.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "depth_1x4"))
    parser.add_argument("--timeout-ms", type=int, default=3000)
    args = parser.parse_args()

    BOARD = tuple(int(v) for v in args.board.lower().split("x"))
    out = Path(args.out) / args.set_name
    out.mkdir(parents=True, exist_ok=True)
    record_path = out / "set.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {"set": args.set_name, "shots": [], "sessions": []}

    mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8-sig"))
    mv = import_sdk()
    by_serial = {d["serial"]: d for d in list_devices(mv)}
    missing = [s for s in mapping if s not in by_serial]
    if missing:
        raise SystemExit(f"연결되지 않은 카메라: {missing}")
    order = sorted(mapping.items(), key=lambda kv: tuple(kv[1]))           # [(시리얼, [행, 열]), ...] 왼→오
    names = [f"cam_{r}_{c}" for _, (r, c) in order]
    grid = [tuple(rc) for _, rc in order]
    profile = load_profile(args.profile) if args.profile else None
    cam_args = types.SimpleNamespace(trigger="software", trigger_line="Line2", exposure_us=args.exposure_us,
                                     gain_db=args.gain_db, timeout_ms=args.timeout_ms, profile_data=profile)
    session = {"start": datetime.now().isoformat(timespec="seconds"), "desc": args.desc, "measure": args.measure,
               "note": args.note, "exposure_us": args.exposure_us, "gain_db": args.gain_db, "delay_s": args.delay,
               "cameras": [{"name": n, "serial": s, "position": rc, "balance_ratio": (profile or {}).get(s)}
                           for n, (s, rc) in zip(names, order)],
               "pixel_format": "BayerRG8 → OpenCV COLOR_BayerRGGB2BGR, 8비트 BGR PNG",
               "white_balance": "자동 끔(BalanceWhiteAuto=Off), 카메라별 BalanceRatio = profile", "profile": args.profile,
               "board": None if args.no_board else {"inner": args.board, "square_mm_for_display": args.square_mm}}
    record["sessions"].append(session)
    pool = ThreadPoolExecutor(max_workers=max(4, min(9, len(mapping))))
    cams = []
    exposure = args.exposure_us
    try:
        cams = [open_camera(mv, by_serial[s], cam_args) for s, _ in order]
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        delay_txt = f", 스페이스 {args.delay:.0f}초 뒤 저장(다시 스페이스 = 취소)" if args.delay > 0 else ""
        print(f"[{args.set_name}] 스페이스 = 4대 저장(burst {args.burst}{delay_txt}), [ ] = 노출, q = 끝. 저장 → {out}", flush=True)

        def detect(images, robust=False):
            """미리보기는 빠른 검출만(robust=False), 저장한 장은 느려도 정밀하게(robust=True). 4대를 동시에 처리한다."""
            found, tilts = {}, {}
            if not args.no_board:
                results = list(pool.map(lambda im: find_board(im, BOARD, robust), images))
                for im, name, c in zip(images, names, results):
                    found[name] = c
                    tilts[name] = board_tilt(c, BOARD, args.square_mm, args.focal_px, (im.shape[1], im.shape[0])) if c is not None else None
            return found, tilts

        sized = False
        save_at = None                    # --delay: 저장할 시각 (None = 기다리는 중 아님)
        zoom = None                       # 숫자 키로 고른 카메라 (None = 격자)
        if args.auto_shot > 0:
            save_at = time.time() + args.auto_shot
            print(f"   {args.auto_shot:.0f}초 뒤 저절로 찍고 끝냅니다 (화면 밖으로 나가 주세요)", flush=True)
        overlaps, overlap_job = None, None
        overlap_exec, overlap_pool = (ThreadPoolExecutor(max_workers=1), ThreadPoolExecutor(max_workers=6)) if args.overlap else (None, None)
        loop_ms, last = 0.0, time.perf_counter()
        while True:
            images = grab(mv, cams, args.timeout_ms)
            found, tilts = detect(images)
            stats = pair_stats(record["shots"], names)
            view = render(images, names, found, tilts, not args.no_board, exposure / 1000, stats, len(record["shots"]), args.burst, grid, pool)
            if args.overlap:              # 겹침 계산(약 0.3초)은 따로 돌리고, 끝난 가장 최근 결과를 그린다 (화면이 느려지지 않게)
                if overlap_job is not None and overlap_job.done():
                    overlaps, overlap_job = overlap_job.result(), None
                if overlap_job is None:
                    overlap_job = overlap_exec.submit(neighbor_overlaps, images, names, grid, overlap_pool)
            if overlaps:
                draw_overlaps(view, overlaps, names, grid, TILE_W, TILE_W * images[0].shape[0] // images[0].shape[1])
            if zoom is not None:
                view = zoom_view(images[zoom], names[zoom], view.shape)
            now = time.perf_counter()
            loop_ms = (now - last) * 1000 if loop_ms == 0 else 0.8 * loop_ms + 0.2 * (now - last) * 1000
            last = now
            cv2.putText(view, f"{loop_ms:.0f} ms/frame", (view.shape[1] - 230, view.shape[0] - 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)
            if save_at is not None:
                draw_countdown(view, save_at - time.time())
            cv2.imshow(WINDOW, view)
            if not sized:                 # 처음 한 번: 창을 화면(1900x1000 이내)에 맞춘 크기로 (기본 창은 아주 작게 뜬다)
                scale = min(1.0, 1900 / view.shape[1], 1000 / view.shape[0])
                cv2.resizeWindow(WINDOW, int(view.shape[1] * scale), int(view.shape[0] * scale))
                sized = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if ord("1") <= key <= ord("9") and key - ord("1") < len(images):
                zoom = None if zoom == key - ord("1") else key - ord("1")
            if key == ord("0"):
                zoom = None
            if key in (ord("["), ord("]")):
                exposure = float(np.clip(exposure * (0.8 if key == ord("[") else 1.25), 1000, 2_000_000))
                for cam in cams:
                    check(cam.MV_CC_SetFloatValue("ExposureTime", exposure), "노출 바꾸기")
                session.setdefault("exposure_changes", []).append({"time": datetime.now().isoformat(timespec="seconds"), "exposure_us": exposure})
                print(f"   노출 {exposure / 1000:.1f} ms (기록에 남김)", flush=True)
            trigger = False
            if key == ord(" "):
                if args.delay <= 0:
                    trigger = True
                elif save_at is None:
                    save_at = time.time() + args.delay
                    print(f"   {args.delay:.0f}초 뒤 저장 (다시 스페이스 = 취소)", flush=True)
                else:
                    save_at = None
                    print("   취소", flush=True)
            if save_at is not None and time.time() >= save_at:
                save_at = None
                trigger = True
            if trigger:
                for _ in range(args.burst):
                    started = time.time()
                    shot_images = grab(mv, cams, args.timeout_ms)          # 4대를 같은 순간에
                    n = len(record["shots"]) + 1
                    shot_dir = out / f"shot_{n:02d}"
                    shot_dir.mkdir(parents=True, exist_ok=True)
                    futures = [pool.submit(cv2.imwrite, str(shot_dir / f"{name}.png"), im) for name, im in zip(names, shot_images)]
                    s_found, s_tilts = detect(shot_images, robust=True)    # 저장한 그 영상에서 다시, 정밀하게 찾는다
                    shot = {"shot": shot_dir.name, "time": datetime.now().isoformat(timespec="seconds"),
                            "exposure_us": exposure, "gain_db": args.gain_db,
                            "found": {k: v is not None for k, v in s_found.items()},
                            "tilt": {k: (None if v is None or v != v else round(v, 1)) for k, v in s_tilts.items()},
                            "brightness_p99": {name: round(brightness(im)[0], 1) for name, im in zip(names, shot_images)},
                            "focus": {name: round(focus_measure(im), 1) for name, im in zip(names, shot_images)}}
                    if args.overlap:
                        shot["overlap"] = neighbor_overlaps(shot_images, names, grid, overlap_pool)
                    preview = render(shot_images, names, s_found, s_tilts, not args.no_board, exposure / 1000,
                                     pair_stats(record["shots"] + [shot], names), n, args.burst, grid, pool)
                    if shot.get("overlap"):
                        draw_overlaps(preview, shot["overlap"], names, grid, TILE_W, TILE_W * shot_images[0].shape[0] // shot_images[0].shape[1])
                    cv2.imwrite(str(shot_dir / "preview.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    (shot_dir / "shot.json").write_text(json.dumps(shot, ensure_ascii=False, indent=1), encoding="utf-8")
                    for f in futures:
                        f.result()
                    record["shots"].append(shot)
                    record["pair_stats"] = pair_stats(record["shots"], names)
                    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
                    found_txt = "" if args.no_board else "  찾음: " + " ".join(f"{k[-3:]}{'O' if v else 'x'}" for k, v in shot["found"].items())
                    print(f"   저장 {shot_dir.name} ({time.time() - started:.1f}초){found_txt}", flush=True)
                if args.auto_shot > 0:
                    break
    finally:
        cv2.destroyAllWindows()
        pool.shutdown(wait=True)
        for cam in cams:
            close_camera(cam)
        session["end"] = datetime.now().isoformat(timespec="seconds")
        record["pair_stats"] = pair_stats(record["shots"], names) if not args.no_board else record.get("pair_stats")
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"끝: {len(record['shots'])}장 → {out}")


BOARD = (9, 6)

if __name__ == "__main__":
    main()
