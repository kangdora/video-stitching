"""
experiments/show_still_preview.py — 카메라 없이, 저장해 둔 9장(한 세트)을 촬영 도구와 같은 3x3 화면으로 띄운다

카메라가 연결되지 않은 상태에서 "촬영 화면" 사진을 찍어야 할 때 쓴다(사용자 요청 2026-12-15: 지난번 빈 배경을 띄워 달라).
그림은 capture_1x4.py 의 미리보기와 같은 함수(render)로 그린다: 배치대로 3x3, 칸마다 이름·focus·p99.
움직이지 않는 저장 영상이고 저장은 하지 않는다. q / Esc / 창 닫기로 끝.

 실행:  python experiments/show_still_preview.py data/fov/BG/shot_01
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import capture_1x4 as C  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="저장한 9장을 촬영 도구와 같은 3x3 화면으로 띄우기 (카메라 없이)")
    parser.add_argument("folder", help="cam_행_열.png(또는 .jpg) 가 있는 폴더 (예: data/fov/BG/shot_01)")
    parser.add_argument("--exposure-ms", type=float, help="화면 아래에 적을 노출 (기본: 그 폴더 shot.json 의 값)")
    parser.add_argument("--title", default=C.WINDOW, help="창 제목 (기본: 촬영 도구와 같게)")
    args = parser.parse_args()

    folder = Path(args.folder)
    files = sorted(p for p in folder.iterdir() if re.fullmatch(r"cam_\d_\d\.(png|jpg)", p.name))
    names = [p.stem for p in files]
    grid = [(int(n[4]), int(n[6])) for n in names]
    images = [cv2.imread(str(p)) for p in files]
    exposure = args.exposure_ms
    if exposure is None and (folder / "shot.json").exists():
        exposure = json.loads((folder / "shot.json").read_text(encoding="utf-8")).get("exposure_us", 0) / 1000
    view = C.render(images, names, {}, {}, False, exposure or 0, {}, 0, 1, grid)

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
