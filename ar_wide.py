"""
ar_wide.py — 넓게 이어 붙인 실제 장면(통합 영상) 위에 가상 물체를 놓은 사진과 영상을 만든다

═══════════════════════════════════════════════════════════════════════════
 무엇을 만드는가
═══════════════════════════════════════════════════════════════════════════

 9대의 정지 영상 한 벌과 그 캘리브레이션을 받아서

   input_grid.jpg        : 원본 9장을 3x3 으로 늘어놓은 그림 ("Input (3x3)")
   stitched_ar.jpg       : 통합 영상 + 가상 물체. 가운데 카메라 한 대가 보는 범위(노란 점선)와 시야각을 함께 표시
   stitched_ar_clean.jpg : 같은 그림에서 표시를 뺀 것
   ar_wide.mp4           : "원본 3x3 | 통합 영상 + 가상 물체". 가상 물체가 시간에 따라 돈다

 를 만든다. 가상 물체는 가운데 카메라 한 대로는 보이지 않는 자리(다른 카메라들이 넓혀 준 영역)에 놓는다.
 "여러 카메라를 이어 붙여 넓어진 화면 전체를 증강현실의 무대로 쓴다"는 것을 한 장으로 보여 주려는 것이다.

 ※ 영상의 배경은 정지 영상 한 벌이다. 즉 "한 순간의 통합 영상 위에서 가상 물체만 움직이는" 영상이고,
    카메라에서 받은 영상을 그 자리에서 이어 붙인 실시간 녹화가 아니다. 실시간 녹화는 카메라 PC 의 live_stitch.py 가 한다.

═══════════════════════════════════════════════════════════════════════════
 원리 (자세한 설명은 ar_overlay.py 맨 위)
═══════════════════════════════════════════════════════════════════════════

 통합 영상은 "가운데 카메라와 같은 자리에 있고 센서만 훨씬 넓은 카메라 한 대"가 찍은 영상으로 볼 수 있다.
 그래서 3차원 공간의 점 (x, y, z) 는 핀홀 식 하나로 통합 영상의 픽셀에 대응한다:

        픽셀 = ( f·x/z + cx − 원점_x,  f·y/z + cy − 원점_y )

 가상 물체는 기준 평면(캘리브레이션을 맞춘 평면. 여기서는 연구실 칸막이)보다 lift 만큼 앞에 띄워 놓고,
 그림자를 그 평면에 떨어뜨린다. 물체의 크기와 거리는 실제 길이(mm)로 준다.

 통합 영상에서 "빈 곳 없이 잘라 쓸 수 있는 직사각형"은 fov_compare.measure_fov 가 구한 안쪽 직사각형이다.
 결과 그림은 그 직사각형으로 잘라서 가장자리가 들쭉날쭉하지 않게 한다.

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    python ar_wide.py <세트 폴더> -c <calibration.json> --plane-m 4.0
        --plane-m 4.0      기준 평면까지의 거리 m (가상 물체의 그림자가 떨어지는 면)
        --focal-px 5241    픽셀 단위 초점거리. 주지 않으면 캘리브레이션에 적힌 값, 그것도 없으면 렌즈 제원으로 계산
        --objects "cube:0.13,0.52:320 torus:0.86,0.33:420"
                           물체들 "종류:가로,세로:크기mm". 가로·세로는 잘라 낸 그림에서의 위치 0~1 (0,0 = 왼쪽 위)
        --lift 500         평면에서 물체 중심까지 띄우는 거리 mm
        --blend seam       겹친 곳을 처리하는 방식 (seam = 한 카메라만 고름 / feather = 섞음)
        --seconds 12 --fps 15   영상 길이와 속도.  --no-video 면 사진만

 그림 안의 글자가 영어인 이유: OpenCV 의 글자 그리기(cv2.putText)가 한글을 지원하지 않는다.
"""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

import ar_overlay as A
import fov_compare as F
import stitch as S

FONT = cv2.FONT_HERSHEY_SIMPLEX


def input_grid(frames: list[np.ndarray], height: int, gap: int = 6) -> np.ndarray:
    """원본 9장을 3x3 으로 늘어놓는다 (흰 띠로 구분, 칸마다 카메라 이름). 보정하지 않은 그대로 보여 준다."""
    rows, cols = S.GRID_ROWS, S.GRID_COLS
    thumb_h = (height - gap * (rows - 1)) // rows
    thumb_w = int(round(thumb_h * frames[0].shape[1] / frames[0].shape[0]))
    grid = np.full((thumb_h * rows + gap * (rows - 1), thumb_w * cols + gap * (cols - 1), 3), 255, np.uint8)
    size = thumb_h / 300                                            # 글자 크기는 칸 크기에 비례
    for k, frame in enumerate(frames):
        row, col = divmod(k, cols)
        x, y = col * (thumb_w + gap), row * (thumb_h + gap)
        grid[y:y + thumb_h, x:x + thumb_w] = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        # 글자는 어두운 반투명 바탕 위에 쓴다. (굵은 검은 글자 위에 얇은 글자를 겹치는 방식은 쓰지 않는다:
        #  이 OpenCV 는 굵기에 따라 글자 폭이 달라져서 두 글자가 어긋난다.)
        F.outlined_text(grid, f"cam({row},{col})", (x + int(12 * size), y + int(38 * size)), size, (255, 255, 255))
    F.outlined_text(grid, "Input (3x3)", (int(12 * size), grid.shape[0] - int(18 * size)), 1.2 * size, (0, 255, 255))
    return grid


def corner_label(image: np.ndarray, text: str):
    """그림 왼쪽 아래에 노란 글자 (지난 결과물 그림들과 같은 모양)."""
    size = image.shape[1] / 1900
    F.outlined_text(image, text, (int(16 * size), image.shape[0] - int(20 * size)), 1.1 * size, (0, 255, 255))


def footer(image: np.ndarray, text: str) -> np.ndarray:
    """그림 아래에 어두운 띠를 붙이고 한 줄을 쓴다."""
    size = image.shape[1] / 1900
    thick = max(1, int(round(size * 2)))
    (tw, _), _ = cv2.getTextSize(text, FONT, size, thick)
    size *= min(1.0, (image.shape[1] - 40) / max(tw, 1))            # 길면 한 줄에 들어가게 줄인다
    band = np.full((int(round(70 * image.shape[1] / 1900)), image.shape[1], 3), 20, np.uint8)
    cv2.putText(band, text, (int(20 * image.shape[1] / 1900), int(band.shape[0] * 0.68)), FONT, size, (255, 255, 255),
                max(1, int(round(size * 2))), cv2.LINE_AA)
    return np.vstack([image, band])


def to_h264(path: Path):
    """cv2 가 쓴 mp4(mp4v)를 H.264 로 다시 담는다. ffmpeg 이 있을 때만. (mp4v 는 일부 재생기와 문서 도구에서 안 열린다.)"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("   ffmpeg 이 없어 mp4v 그대로 둔다 (일부 재생기에서 안 열릴 수 있다)")
        return
    temp = path.with_name(path.stem + "_h264.mp4")
    done = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "20", str(temp)])
    if done.returncode == 0:
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="넓게 이어 붙인 통합 영상 위에 가상 물체를 놓은 사진과 영상")
    parser.add_argument("folder", help="cam_행_열.* 9장이 있는 폴더")
    parser.add_argument("-c", "--calibration", required=True, help="stitch.py 형식의 calibration.json")
    parser.add_argument("--plane-m", type=float, required=True, help="기준 평면까지의 거리 m")
    parser.add_argument("--pitch-mm", default="105", help="이웃 카메라의 간격 mm (시야각 표시에 쓴다)")
    parser.add_argument("--focal-px", type=float, help="픽셀 단위 초점거리 (기본: 캘리브레이션에 적힌 값 또는 렌즈 제원)")
    parser.add_argument("--objects", default="cube:0.13,0.52:320 torus:0.86,0.33:420",
                        help='물체들 "종류:가로,세로:크기mm". 가로·세로는 잘라 낸 그림에서의 위치 0~1')
    parser.add_argument("--lift", type=float, default=500.0, help="평면에서 물체 중심까지 띄우는 거리 mm")
    parser.add_argument("--spin", type=float, default=0.9, help="물체가 도는 속도 (초당 라디안)")
    parser.add_argument("--blend", default="seam", choices=["seam", "feather", "none"])
    parser.add_argument("--out", default="output/ar_wide", help="결과를 둘 폴더")
    parser.add_argument("--width", type=int, default=1920, help="영상의 가로 픽셀 수")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--still-time", type=float, default=1.2, help="사진에 쓸 순간 (초). 물체가 보기 좋게 돌아간 때를 고른다")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = [S.read_first_frame(p) for p in S.find_camera_files(args.folder)]
    calibration = S.load_calibration(args.calibration)
    S.check_frame_size(frames[0], calibration)
    width, height = calibration["image_size"]

    # 시야: 가운데 카메라 1대의 범위와 통합 영상의 안쪽 직사각형
    fov = F.measure_fov(calibration, F.parse_pitch(args.pitch_mm), args.plane_m)

    print("[합성] 통합 영상")
    layout = S.build_layout(calibration, "homography", frames=frames)
    panorama = S.stitch_frame(frames, layout, args.blend)
    ox, oy = layout["origin"]

    # 잘라 낼 범위: 안쪽 직사각형 (가운데 좌표계 → 캔버스 픽셀)
    rx0, ry0, rx1, ry1 = fov["stitched"]["rect"]
    x0, y0 = int(math.ceil(rx0 - ox)), int(math.ceil(ry0 - oy))
    x1, y1 = int(math.floor(rx1 - ox)), int(math.floor(ry1 - oy))

    # 가상 카메라와 물체들
    focal = args.focal_px or calibration.get("fan", {}).get("focal_px") or F.focal_pixels(width, args.plane_m * 1000)
    camera = A.VirtualCamera.for_stitched(layout, focal)
    scene = A.ArScene(camera, args.plane_m * 1000)
    for item in args.objects.split():
        kind, where, size = item.split(":")
        fx, fy = (float(v) for v in where.split(","))
        scene.add(kind, (x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)), size=float(size), lift=args.lift, spin=args.spin)
        print(f"   물체 {kind}: 크기 {float(size):.0f}mm, 평면 앞 {args.lift:.0f}mm (카메라에서 {args.plane_m * 1000 - args.lift:.0f}mm)")

    def render(t: float, annotate: bool) -> np.ndarray:
        """t 초 시점의 "통합 영상 + 가상 물체"를 잘라 낸 그림으로 돌려준다."""
        image = panorama.copy()
        scene.draw(image, t)
        if annotate:
            A.draw_single_camera_view(image, camera, layout)
        return image[y0:y1, x0:x1]

    # ── 사진 ──
    grid = input_grid(frames, 1400)
    S.save_image(out / "input_grid.jpg", grid)
    clean = render(args.still_time, annotate=False).copy()
    corner_label(clean, "Stitched + virtual objects")
    S.save_image(out / "stitched_ar_clean.jpg", clean)
    marked = render(args.still_time, annotate=True).copy()
    gain = fov["gain"]
    marked = footer(marked, f"Stitched 3x3: {fov['stitched']['deg'][0]:.1f} x {fov['stitched']['deg'][1]:.1f} deg "
                            f"(single camera {fov['center']['deg'][0]:.1f} x {fov['center']['deg'][1]:.1f} deg, "
                            f"width x{gain['width']:.2f}, area x{gain['area']:.2f})  + virtual objects")
    S.save_image(out / "stitched_ar.jpg", marked)

    info = {"folder": str(args.folder), "calibration": str(args.calibration), "plane_m": args.plane_m, "focal_px": focal,
            "blend": args.blend, "objects": args.objects, "lift_mm": args.lift,
            "center_deg": fov["center"]["deg"], "stitched_deg": fov["stitched"]["deg"], "gain": gain,
            "crop_canvas": [x0, y0, x1, y1], "note": "배경은 정지 영상 한 벌. 실시간 녹화가 아니다"}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out / 'input_grid.jpg'}, {out / 'stitched_ar.jpg'}, {out / 'stitched_ar_clean.jpg'}")

    # ── 영상 ──
    if args.no_video:
        return
    # 화면 구성: 왼쪽에 원본 3x3, 오른쪽에 통합 영상 + 가상 물체 (같은 높이). 전체 가로가 --width 가 되게 높이를 정한다.
    gap = 18
    aspect_grid = grid.shape[1] / grid.shape[0]
    aspect_view = (x1 - x0) / (y1 - y0)
    panel_h = int((args.width - gap) / (aspect_grid + aspect_view)) // 2 * 2
    left = cv2.resize(grid, (int(round(panel_h * aspect_grid)), panel_h), interpolation=cv2.INTER_AREA)
    view_w = args.width - gap - left.shape[1]
    total = int(round(args.seconds * args.fps))
    path = out / "ar_wide.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, panel_h))
    print(f"[영상] {total} 프레임, {args.width}x{panel_h}")
    for n in range(total):
        view = cv2.resize(render(n / args.fps, annotate=True), (view_w, panel_h), interpolation=cv2.INTER_AREA)
        corner_label(view, "Stitched + virtual objects")
        frame = np.full((panel_h, args.width, 3), 255, np.uint8)
        frame[:, :left.shape[1]] = left
        frame[:, left.shape[1] + gap:] = view
        writer.write(frame)
    writer.release()
    to_h264(path)
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
