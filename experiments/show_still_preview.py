"""
experiments/show_still_preview.py — 카메라 없이, 저장해 둔 9장(한 세트)을 촬영 도구와 같은 3x3 화면으로 띄운다

카메라가 연결되지 않은 상태에서 "촬영 화면" 사진을 찍어야 할 때 쓴다(사용자 요청 2026-12-15: 지난번 빈 배경을 띄워 달라).
그림은 capture_1x4.py 의 미리보기와 같은 함수(render)로 그린다: 배치대로 3x3, 칸마다 이름·focus·p99.
움직이지 않는 저장 영상이고 저장은 하지 않는다. q / Esc / 창 닫기로 끝.

 실행:  python experiments/show_still_preview.py data/fov/BG/shot_01
        python experiments/show_still_preview.py data/fov/BG/shot_01 --pair 1_1,1_2   (1x2: depth_capture.py 와 같은 두 칸 화면)
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import capture_1x4 as C  # noqa: E402
import depth_capture as D  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="저장한 9장을 촬영 도구와 같은 3x3 화면으로 띄우기 (카메라 없이)")
    parser.add_argument("folder", help="cam_행_열.png(또는 .jpg) 가 있는 폴더 (예: data/fov/BG/shot_01)")
    parser.add_argument("--exposure-ms", type=float, help="화면 아래에 적을 노출 (기본: 그 폴더 shot.json 의 값)")
    parser.add_argument("--title", help="창 제목 (기본: 촬영 도구와 같게)")
    parser.add_argument("--pair", help="두 카메라만 1x2 로 (예: 1_1,1_2). depth_capture.py 의 화면과 같게 그린다")
    parser.add_argument("--guides", action="store_true",
                        help="촬영 때의 노란 안내(1x2 경계선·'put the whole board…'·saved, 3x3 focus 글자)를 그린다. 기본은 끔(사진용)")
    parser.add_argument("--bg", type=int, default=128, help="창이 그림보다 길쭉할 때 남는 곳(위아래·좌우)을 채울 회색 밝기 0~255")
    args = parser.parse_args()

    folder = Path(args.folder)
    files = sorted(p for p in folder.iterdir() if re.fullmatch(r"cam_\d_\d\.(png|jpg)", p.name))
    names = [p.stem for p in files]
    grid = [(int(n[4]), int(n[6])) for n in names]
    images = [cv2.imread(str(p)) for p in files]
    exposure = args.exposure_ms
    if exposure is None and (folder / "shot.json").exists():
        exposure = json.loads((folder / "shot.json").read_text(encoding="utf-8")).get("exposure_us", 0) / 1000
    if exposure is None and (folder.parent.parent / "record.json").exists():          # record_raw.py 녹화의 한 프레임(raw/NNNN)
        exposure = json.loads((folder.parent.parent / "record.json").read_text(encoding="utf-8")).get("exposure_us", 0) / 1000
    if args.pair:
        pair = [tuple(int(v) for v in p.split("_")) for p in args.pair.split(",")]
        by_pos = dict(zip(grid, images))
        horizontal = pair[0][0] == pair[1][0] and pair[1][1] - pair[0][1] == 1
        sides = ["left", "right"] if horizontal and args.guides else [None, None]     # 노란 경계선·안내 글자는 --guides 일 때만
        view = np.hstack([D.tile(by_pos[p], f"cam_{p[0]}_{p[1]}", None, (9, 6), False, exposure or 0, side) for p, side in zip(pair, sides)])
        if args.guides:
            cv2.putText(view, "saved 0", (view.shape[1] - 170, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        args.title = args.title or D.WINDOW
    else:
        view = C.render(images, names, {}, {}, False, exposure or 0, {}, 0, 1, grid,
                        accent=(0, 255, 255) if args.guides else (255, 255, 255))           # 노란 글자 대신 흰 글자
        args.title = args.title or C.WINDOW

    # 창 크기를 바꾸거나 최대화하면 그림 비율과 창 비율이 달라 위아래(또는 좌우)가 빈다. OpenCV 는 그 자리를 흰색 등으로 두므로,
    # 창 크기에 맞춘 회색 바탕 위에 그림을 가운데 놓아 직접 그린다 (사용자 요청: "위아래가 회색으로 되게끔")
    cv2.namedWindow(args.title, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
    scale = min(1.0, 1900 / view.shape[1], 1000 / view.shape[0])
    cv2.resizeWindow(args.title, int(view.shape[1] * scale), int(view.shape[0] * scale))
    print(f"{folder} 의 {len(images)}장을 띄웠습니다 (저장 영상, 카메라 없음). q / Esc / 창 닫기로 끝", flush=True)
    shown = None
    while True:
        try:
            _, _, ww, wh = cv2.getWindowImageRect(args.title)
        except cv2.error:
            ww, wh = view.shape[1], view.shape[0]
        if ww > 0 and wh > 0 and (ww, wh) != shown:
            canvas = np.full((wh, ww, 3), args.bg, np.uint8)
            k = min(ww / view.shape[1], wh / view.shape[0])
            rw, rh = max(1, int(view.shape[1] * k)), max(1, int(view.shape[0] * k))
            fitted = cv2.resize(view, (rw, rh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
            y0, x0 = (wh - rh) // 2, (ww - rw) // 2
            canvas[y0:y0 + rh, x0:x0 + rw] = fitted
            cv2.imshow(args.title, canvas)
            shown = (ww, wh)
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(args.title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
