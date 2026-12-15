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
    args = parser.parse_args()

    folder = Path(args.folder)
    files = sorted(p for p in folder.iterdir() if re.fullmatch(r"cam_\d_\d\.(png|jpg)", p.name))
    names = [p.stem for p in files]
    grid = [(int(n[4]), int(n[6])) for n in names]
    images = [cv2.imread(str(p)) for p in files]
    exposure = args.exposure_ms
    if exposure is None and (folder / "shot.json").exists():
        exposure = json.loads((folder / "shot.json").read_text(encoding="utf-8")).get("exposure_us", 0) / 1000
    if args.pair:
        pair = [tuple(int(v) for v in p.split("_")) for p in args.pair.split(",")]
        by_pos = dict(zip(grid, images))
        horizontal = pair[0][0] == pair[1][0] and pair[1][1] - pair[0][1] == 1
        sides = ["left", "right"] if horizontal else [None, None]
        view = np.hstack([D.tile(by_pos[p], f"cam_{p[0]}_{p[1]}", None, (9, 6), False, exposure or 0, side) for p, side in zip(pair, sides)])
        cv2.putText(view, "saved 0", (view.shape[1] - 170, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        args.title = args.title or D.WINDOW
    else:
        view = C.render(images, names, {}, {}, False, exposure or 0, {}, 0, 1, grid)
        args.title = args.title or C.WINDOW

    cv2.namedWindow(args.title, cv2.WINDOW_NORMAL)
    cv2.imshow(args.title, view)
    scale = min(1.0, 1900 / view.shape[1], 1000 / view.shape[0])
    cv2.resizeWindow(args.title, int(view.shape[1] * scale), int(view.shape[0] * scale))
    print(f"{folder} 의 {len(images)}장을 띄웠습니다 (저장 영상, 카메라 없음). q / Esc / 창 닫기로 끝", flush=True)
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(args.title, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
