"""
experiments/extract_corners_1x4.py — 1x4 보정 세트(K)의 모든 장에서 4대 모두의 체커보드 모서리를 찾아 JSON 하나로 모은다

depth_calibrate.py 는 고른 쌍(--cams)의 두 카메라만 찾고 corners.json 을 덮어써서, 쌍을 바꿀 때마다 이전 것이 사라진다.
분석 쪽에서 영상 없이 6개 쌍을 다시 계산할 수 있게, 같은 검출 함수(depth_calibrate.find_corners: SB → 실패하면 고전+cornerSubPix)로
4대 모두의 좌표를 한 번에 저장한다. 함께 자세를 한눈에 보는 작은 모음 사진도 만든다.

 실행:  python experiments/extract_corners_1x4.py data/depth_1x4/K --out experiments/depth_1x4/results/K_corners_all.json
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import depth_calibrate as DC  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="K 세트의 4대 모서리 좌표를 JSON 으로")
    parser.add_argument("folder")
    parser.add_argument("--pattern", default="9x6")
    parser.add_argument("--out", required=True)
    parser.add_argument("--montage", help="자세 모음 사진 경로 (기본: --out 옆에 _montage.jpg)")
    args = parser.parse_args()
    pattern = tuple(int(v) for v in args.pattern.split("x"))
    folder = Path(args.folder)
    shots = sorted(p for p in folder.glob("shot_*") if p.is_dir())
    cams = sorted(p.stem for p in shots[0].glob("cam_*.png"))

    def work(job):
        shot, cam = job
        gray = cv2.imread(str(shot / f"{cam}.png"), cv2.IMREAD_GRAYSCALE)
        corners, method = DC.find_corners(gray, pattern)
        return shot.name, cam, (None if corners is None else np.round(corners, 3).tolist()), method, gray.shape[::-1]

    jobs = [(s, c) for s in shots for c in cams]
    result = {"set": str(folder), "pattern": list(pattern), "cameras": cams, "method": "depth_calibrate.find_corners (SB, 실패 시 고전+cornerSubPix)",
              "image_size": None, "shots": {}}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for k, (shot, cam, corners, method, size) in enumerate(pool.map(work, jobs), start=1):
            result["image_size"] = list(size)
            result["shots"].setdefault(shot, {})[cam] = {"corners": corners, "method": method}
            if k % 20 == 0:
                print(f"   {k}/{len(jobs)}", flush=True)
    counts = {c: sum(1 for s in result["shots"].values() if s[c]["corners"] is not None) for c in cams}
    result["found_per_camera"] = counts
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"저장 → {args.out}  ({len(shots)}장 x {len(cams)}대, 찾은 수 {counts})")

    # 자세 모음: 장마다 촬영 때 저장한 preview.jpg(4대 나란히) 를 줄여 3열로 붙인다
    tiles = []
    for shot in shots:
        im = cv2.imread(str(shot / "preview.jpg")) if (shot / "preview.jpg").exists() else None
        if im is None:
            continue
        t = cv2.resize(im, (512, int(im.shape[0] * 512 / im.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.putText(t, shot.name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    rows = [np.hstack(tiles[i:i + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[i:i + 3]))) for i in range(0, len(tiles), 3)]
    montage = np.vstack(rows)
    out_m = args.montage or str(Path(args.out).with_name(Path(args.out).stem + "_montage.jpg"))
    cv2.imwrite(out_m, montage, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"모음 사진 → {out_m} ({montage.shape[1]}x{montage.shape[0]})")


if __name__ == "__main__":
    main()
