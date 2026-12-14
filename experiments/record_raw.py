"""
experiments/record_raw.py — 카메라 9대(cameras.json 배치)의 원본 영상을 그대로 녹화한다 (스티칭 없이, 캘리브레이션 없이)

live_stitch.py 는 캘리브레이션이 있어야 켜지는데, 장면에 무늬가 없거나(민무늬 벽) 배치를 바꾼 직후에는 캘리브레이션을 할 수 없다.
그럴 때 9대 영상을 먼저 녹화해 두고, 나중에 여러 프레임에서 같은 점을 모아 캘리브레이션하거나(예: 무늬 종이를 들고 칸 경계를 지나가게)
스티칭 영상을 만든다(후처리).

화면: 3x3 격자(배치대로) + 이웃끼리 겹침 %·각도(capture_1x4.py --overlap 과 같은 계산) + 녹화 상태.
녹화는 시작 --delay 초 뒤부터 --seconds 초 동안 자동으로 하고, 끝나면 창이 닫힌다(q 로 일찍 끝낼 수 있다).

 저장 (data/fov/<이름>_<시각>/)
    raw/NNNN/cam_r_c.jpg  9대 원본(2x2 비닝 1536x1024, 색 복원, 카메라 색 프로필 적용), JPEG 92
    raw/index.json        프레임마다 받은 시각
    grid.mp4              화면 그대로(3x3 격자 + 겹침 표시) — 사람이 볼 용도
    record.json           설정(노출·게인·비닝·배치·색 비율)과 프레임 수·초당 프레임

 실행:  python experiments/record_raw.py --name VID --seconds 60
        (비닝 2 는 4화소를 더하므로 원본 크기 노출의 1/4 이면 같은 밝기: 원본 50ms → 12.5ms)
"""

import argparse
import json
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from capture_hikrobot import check, close_camera, import_sdk, list_devices, load_profile, open_camera  # noqa: E402
from live_stitch import Grabber  # noqa: E402
import capture_1x4 as C  # noqa: E402

WINDOW = "record raw 9 cams (q: stop)"


def main():
    parser = argparse.ArgumentParser(description="9대 원본 영상 녹화 (스티칭 없이)")
    parser.add_argument("--name", default="VID", help="저장 폴더 이름 앞부분")
    parser.add_argument("--seconds", type=float, default=60.0, help="녹화 길이(초)")
    parser.add_argument("--delay", type=float, default=3.0, help="창이 뜬 뒤 녹화를 시작하기까지(초)")
    parser.add_argument("--exposure-us", type=float, default=12500.0, help="노출 (비닝 2 기준. 원본 크기 노출의 1/4)")
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--binning", type=int, default=2, choices=[1, 2])
    parser.add_argument("--desc", default="", help="장면 설명")
    parser.add_argument("--no-overlap", action="store_true", help="겹침 표시를 끈다")
    parser.add_argument("--fast", action="store_true",
                        help="빠르게 받기: 겹침 표시·grid.mp4 를 끄고, 화면은 몇 세트마다 한 번만 그린다(저장은 받은 세트 전부). "
                             "보통은 화면 그리기·겹침 계산 때문에 초당 3.6세트 정도로 떨어진다")
    parser.add_argument("--show-every", type=int, default=3, help="--fast 에서 화면을 그리는 간격(세트)")
    parser.add_argument("--mapping", default=str(ROOT / "cameras.json"))
    parser.add_argument("--profile", default=str(ROOT / "experiments" / "camera_profile.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "fov"))
    parser.add_argument("--timeout-ms", type=int, default=3000)
    args = parser.parse_args()

    run_dir = Path(args.out) / f"{args.name}_{datetime.now().strftime('%H%M%S')}"
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8-sig"))
    order = sorted(mapping.items(), key=lambda kv: tuple(kv[1]))
    names = [f"cam_{r}_{c}" for _, (r, c) in order]
    grid = [tuple(rc) for _, rc in order]
    profile = load_profile(args.profile) if args.profile else None
    cam_args = types.SimpleNamespace(trigger="software", trigger_line="Line2", exposure_us=args.exposure_us,
                                     gain_db=args.gain_db, timeout_ms=args.timeout_ms, profile_data=profile)
    record = {"start": datetime.now().isoformat(timespec="seconds"), "desc": args.desc, "exposure_us": args.exposure_us,
              "gain_db": args.gain_db, "binning": args.binning, "seconds": args.seconds, "fast": args.fast,
              "cameras": [{"name": n, "serial": s, "position": rc, "balance_ratio": (profile or {}).get(s)} for n, (s, rc) in zip(names, order)]}

    mv = import_sdk()
    by_serial = {d["serial"]: d for d in list_devices(mv)}
    missing = [s for s in mapping if s not in by_serial]
    if missing:
        raise SystemExit(f"연결되지 않은 카메라: {missing}")
    cams, grabber, writer = [], None, None
    save_pool = ThreadPoolExecutor(max_workers=6)
    tile_pool = ThreadPoolExecutor(max_workers=9)
    overlap_exec, overlap_pool = ThreadPoolExecutor(max_workers=1), ThreadPoolExecutor(max_workers=4)
    index = []
    try:
        cams = [open_camera(mv, by_serial[s], cam_args) for s, _ in order]       # 원래 설정을 기억해 두고 닫을 때 되돌린다
        for cam in cams:                                                          # 비닝은 촬영 대기 중에는 못 바꾼다
            cam.MV_CC_StopGrabbing()
            check(cam.MV_CC_SetEnumValue("BinningHorizontal", args.binning), "가로 비닝")
            check(cam.MV_CC_SetEnumValue("BinningVertical", args.binning), "세로 비닝")
            check(cam.MV_CC_StartGrabbing(), "촬영 대기 시작")
        grabber = Grabber(mv, cams, args.timeout_ms)
        grabber.start()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        opened = time.time()
        rec_from, rec_until = opened + args.delay, opened + args.delay + args.seconds
        seq, sized, overlaps, job = 0, False, None, None
        print(f"[녹화] {args.delay:.0f}초 뒤부터 {args.seconds:.0f}초 → {run_dir}", flush=True)
        while True:
            if grabber.error:
                raise grabber.error
            item = grabber.take_latest(seq)
            if item is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                time.sleep(0.002)
                continue
            seq, frames, received_at = item
            now = time.time()
            recording = rec_from <= now < rec_until
            if recording:
                n = len(index)
                folder = run_dir / "raw" / f"{n:04d}"
                folder.mkdir(exist_ok=True)
                for name, im in zip(names, frames):
                    save_pool.submit(cv2.imwrite, str(folder / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                index.append({"frame": n, "received_at": received_at})
            if args.fast and seq % args.show_every and not (now >= rec_until):
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue
            view = C.render(frames, names, {}, {}, False, args.exposure_us / 1000, {}, len(index), 1, grid, tile_pool)
            if not args.no_overlap and not args.fast:
                if job is not None and job.done():
                    overlaps, job = job.result(), None
                if job is None:
                    job = overlap_exec.submit(C.neighbor_overlaps, frames, names, grid, overlap_pool)
                if overlaps:
                    C.draw_overlaps(view, overlaps, names, grid, C.TILE_W, C.TILE_W * frames[0].shape[0] // frames[0].shape[1])
            h = view.shape[0]
            if now < rec_from:
                status, color = f"REC in {rec_from - now:.1f}s", (0, 200, 255)
            elif recording:
                status, color = f"REC {now - rec_from:4.1f}/{args.seconds:.0f}s  frames {len(index)}", (0, 0, 255)
                cv2.circle(view, (view.shape[1] - 30, h - 80), 12, (0, 0, 255), -1)
            else:
                status, color = "done", (0, 200, 0)
            cv2.putText(view, status, (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            if recording and not args.fast:
                if writer is None:
                    writer = cv2.VideoWriter(str(run_dir / "grid.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (view.shape[1], view.shape[0]))
                writer.write(view)
            cv2.imshow(WINDOW, view)
            if not sized:
                scale = min(1.0, 1900 / view.shape[1], 1000 / view.shape[0])
                cv2.resizeWindow(WINDOW, int(view.shape[1] * scale), int(view.shape[0] * scale))
                sized = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 or now >= rec_until:
                break
    finally:
        if grabber is not None:
            grabber.stop_event.set()
            grabber.join(timeout=5)
        cv2.destroyAllWindows()
        save_pool.shutdown(wait=True)
        if writer is not None:
            writer.release()
        for cam in cams:
            close_camera(cam)
        overlap_exec.shutdown(wait=True)
        if len(index) > 1:
            span = index[-1]["received_at"] - index[0]["received_at"]
            record["fps"] = round((len(index) - 1) / span, 2) if span > 0 else None
        record.update({"end": datetime.now().isoformat(timespec="seconds"), "frames": len(index)})
        (run_dir / "raw" / "index.json").write_text(json.dumps({"frames": index}, indent=1), encoding="utf-8")
        (run_dir / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[녹화] {len(index)}세트, 초당 {record.get('fps')} → {run_dir}", flush=True)


if __name__ == "__main__":
    main()
