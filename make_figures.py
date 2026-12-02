"""
make_figures.py — 과제 1-1의 결과물 3종을 한 번에 만든다

    결과물 1. 원본 영상 vs 스티칭된 영상        → fig1_input_vs_stitched.png  (+ 동영상이 있으면 .mp4)
    결과물 2. 특징점 매칭 결과                  → fig2_feature_matching.png   (+ 수치 표 .csv)
    결과물 3. 알고리즘별 중첩 영역 확대 비교     → fig3_algorithm_comparison.png, fig3_zoom_only.png (+ 수치 표 .csv)
              비교 대상: (a) Homography  (b) APAP  (c) 이음새 방식 또는 딥러닝 결과  (d) 우리 방식
              우리 방식의 부산물인 시차(깊이) 지도 → fig3_parallax_map.png
              가짜 데이터라면 정답 그림과 비교한 점수표 → fig3_scores_vs_truth.csv

실행
    python make_figures.py data/images                      # 정지 영상 9장으로 그림 3종
    python make_figures.py data/images --video data/video   # + 원본 vs 스티칭 비교 동영상까지
    python make_figures.py data/real                        # 실제 카메라로 찍은 폴더도 똑같이

    선택 옵션
    --warp / --blend     결과물 1에 쓸 "대표" 방식 (기본: sweep + seam = 우리 방식)
    --calibration-from 파일   다른 세트로 해 둔 캘리브레이션(calibration.json)을 이 장면에 쓴다.
                         "무늬 많은 평면만 찍은 세트"로 캘리브레이션하고 "물체를 놓은 세트"에 적용할 때 쓴다.
                         (물체가 있는 장면으로 직접 캘리브레이션하면 기준 평면이 흐트러진다 — stitch.adapt_to_scene 설명 참고)
    --deep 그림파일      다른 프로그램(예: 딥러닝 UDIS++)으로 만든 스티칭 결과. 주면 결과물 3의 (c) 자리에 넣는다
    --deep-name 이름     그 그림에 붙일 이름 (기본: "UDIS++ (deep learning)")
    --zoom x,y,w,h       결과물 3에서 확대할 위치를 직접 지정 (파노라마 픽셀 좌표). 생략하면 자동 선택
    --out 폴더           출력 폴더 (기본: output/figures)

이 파일은 "그림을 보기 좋게 배치하는 일"만 한다. 스티칭 계산은 전부 stitch.py 의 함수를 불러서 쓴다.
그림 안의 글자가 영어인 이유: OpenCV의 글자 그리기 함수(cv2.putText)가 한글을 지원하지 않기 때문.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

import evaluate as E
import parallax_sweep as ps
import stitch as S

# 결과물 3에서 비교할 알고리즘: (정렬 방식, 블렌딩 방식, 그림에 적을 이름)
# 과제 자료의 예시 그림이 "(a) Homography (b) APAP (c) 딥러닝 (d) Our model" 구성이라 그에 맞췄다.
#   (a)(b) 기존 방식은 논문들이 흔히 보여 주는 대로 단순 평균(feather)으로 섞는다 → 어긋남이 그대로 드러난다.
#   (c)    딥러닝 결과 그림을 --deep 으로 주면 그것을 넣고, 없으면 "호모그래피 + 이음새" 방식을 넣는다.
#   (d)    우리 방식: 리그 구조를 이용한 시차 보정 + 이음새.
ALGORITHMS = [
    ("homography", "feather", "(a) Homography"),
    ("apap",       "feather", "(b) APAP"),
    ("homography", "seam",    "(c) Homography + seam cutting"),
    ("sweep",      "seam",    "(d) Ours: rig-aware plane sweep"),
]
# 표에만 넣을 추가 조합 (그림에는 안 넣는다): "우리 방식의 효과가 정렬에서 오는지 이음새에서 오는지" 구분하려고
EXTRA_SCORED = [("sweep", "feather", "Ours without seam (sweep + feather)")]

# 결과물 2에서 비교할 특징점 방식과, 대표로 보여줄 카메라 쌍 (가운데-오른쪽, 가운데-아래, 왼쪽 위 구석)
FEATURE_METHODS = ["sift", "orb"]
SHOWN_PAIRS = [(4, 5), (4, 7), (0, 1)]


# ═══════════════════════════════════════════════════════════════════════════
#  그림 배치 도우미 (영상을 줄이고, 설명 글자를 붙이고, 나란히 놓는 함수들)
# ═══════════════════════════════════════════════════════════════════════════

def fit_width(image: np.ndarray, width: int) -> np.ndarray:
    """가로가 width 픽셀이 되도록 비율을 유지하며 크기를 바꾼다."""
    scale = width / image.shape[1]
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC   # 줄일 때와 늘릴 때 알맞은 방식이 다르다
    return cv2.resize(image, (width, max(1, int(round(image.shape[0] * scale)))), interpolation=interpolation)


def fit_height(image: np.ndarray, height: int) -> np.ndarray:
    """세로가 height 픽셀이 되도록 비율을 유지하며 크기를 바꾼다."""
    return fit_width(image, max(1, int(round(image.shape[1] * height / image.shape[0]))))


def add_caption(image: np.ndarray, text: str, font_scale: float = 1.0) -> np.ndarray:
    """영상 아래에 흰 띠를 붙이고 가운데에 설명 글자를 적는다. (논문 그림의 "(a) ..." 같은 캡션)"""
    thickness = max(1, int(round(font_scale * 2)))
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    strip = np.full((int(text_h * 2.6), image.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, text, (max(0, (image.shape[1] - text_w) // 2), int(text_h * 1.8)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return np.vstack([image, strip])


def stack(images: list[np.ndarray], horizontal: bool, gap: int = 20) -> np.ndarray:
    """영상들을 흰 여백(gap)을 두고 가로 또는 세로로 이어 붙인다. 크기가 다르면 흰색으로 채워 맞춘다."""
    if horizontal:
        height = max(img.shape[0] for img in images)
        padded = [np.vstack([img, np.full((height - img.shape[0], img.shape[1], 3), 255, np.uint8)]) for img in images]
        spacer = np.full((height, gap, 3), 255, np.uint8)
    else:
        width = max(img.shape[1] for img in images)
        padded = [np.hstack([img, np.full((img.shape[0], width - img.shape[1], 3), 255, np.uint8)]) for img in images]
        spacer = np.full((gap, width, 3), 255, np.uint8)
    parts = []
    for n, img in enumerate(padded):
        if n > 0:
            parts.append(spacer)
        parts.append(img)
    return np.hstack(parts) if horizontal else np.vstack(parts)


def label(image: np.ndarray, text: str, font_scale: float = 1.0) -> np.ndarray:
    """영상 왼쪽 위에 작은 이름표를 적는다 (검은 테두리 + 흰 글자라 어떤 배경에서도 읽힌다)."""
    image = image.copy()
    thickness = max(1, int(round(font_scale * 2)))
    origin = (int(12 * font_scale), int(36 * font_scale))
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness * 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return image


def input_grid(frames: list[np.ndarray], thumb_width: int) -> np.ndarray:
    """카메라 9장을 실제 배치대로 3x3으로 늘어놓는다."""
    rows = []
    for r in range(S.GRID_ROWS):
        thumbs = [label(fit_width(frames[S.cam_index(r, c)], thumb_width), f"cam({r},{c})", thumb_width / 520)
                  for c in range(S.GRID_COLS)]
        rows.append(stack(thumbs, horizontal=True, gap=8))
    return stack(rows, horizontal=False, gap=8)


# ═══════════════════════════════════════════════════════════════════════════
#  결과물 1. 원본 영상 vs 스티칭된 영상
# ═══════════════════════════════════════════════════════════════════════════

def figure1_image(frames: list[np.ndarray], panorama: np.ndarray, method_name: str) -> np.ndarray:
    """왼쪽에 원본 9장(3x3), 오른쪽에 스티칭 결과를 같은 높이로 나란히 놓는다."""
    grid = input_grid(frames, 520)
    pano = fit_height(panorama, grid.shape[0])
    left = add_caption(grid, f"(a) Input images: 3x3 camera array, {frames[0].shape[1]}x{frames[0].shape[0]} each", 1.1)
    right = add_caption(pano, f"(b) Stitched image: {panorama.shape[1]}x{panorama.shape[0]}  [{method_name}]", 1.1)
    return stack([left, right], horizontal=True, gap=30)


def figure1_video(video_folder: str, layout: dict, blend: str, out_path: Path, height: int = 900):
    """원본 9개 동영상(3x3)과 스티칭된 동영상을 좌우로 나란히 재생하는 비교 동영상을 만든다.

    캘리브레이션은 이미 끝난 것(layout)을 그대로 쓰고, 프레임마다 "워핑 → 섞기"만 반복한다.
    """
    captures = [cv2.VideoCapture(str(p)) for p in S.find_camera_files(video_folder)]
    fps = captures[0].get(cv2.CAP_PROP_FPS) or 15.0
    writer, count = None, 0
    while True:
        frames = []
        for cap in captures:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if len(frames) < S.NUM_CAMS:
            break
        panorama = S.stitch_frame(frames, layout, blend)
        grid = fit_height(input_grid(frames, 400), height)
        side = stack([label(grid, "Input (3x3)", 1.0), label(fit_height(panorama, height), "Stitched", 1.0)],
                     horizontal=True, gap=16)
        side = side[:side.shape[0] - side.shape[0] % 2, :side.shape[1] - side.shape[1] % 2]   # 코덱용으로 짝수 크기
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (side.shape[1], side.shape[0]))
        writer.write(side)
        count += 1
    for cap in captures:
        cap.release()
    if writer is not None:
        writer.release()
    return count


# ═══════════════════════════════════════════════════════════════════════════
#  결과물 2. 특징점 매칭 결과
# ═══════════════════════════════════════════════════════════════════════════

def figure2(frames: list[np.ndarray], out_dir: Path) -> np.ndarray:
    """특징점 방식(SIFT, ORB)별로 이웃 카메라 쌍의 매칭 결과를 그린다.

    그림: 행 = 방식, 열 = 대표 카메라 쌍 3개. 선 하나가 "같은 지점"이라고 판정된 짝 하나(inlier)이고,
          초록 사각형은 오른쪽 영상이 왼쪽 영상의 어디에 겹치는지를 호모그래피로 계산해 그린 것이다.
          선들이 서로 나란하고 초록 사각형이 찌그러지지 않았으면 매칭이 올바른 것이다.
    표(csv): 12쌍 전부에 대해 특징점 수, 짝 수, inlier 수, 재투영 오차, 걸린 시간.
    """
    height, width = frames[0].shape[:2]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    rows_for_figure, table = [], []

    for method in FEATURE_METHODS:
        start = time.time()
        features = [S.detect_features(f, method) for f in frames]
        detect_seconds = (time.time() - start) / len(frames)   # 영상 한 장당 특징점 찾는 시간

        panels = []
        for i, j in S.neighbor_pairs():
            start = time.time()
            result = S.match_pair(features[i], features[j], method)
            match_seconds = time.time() - start
            n_i, n_j = len(features[i][0]), len(features[j][0])
            if result is None:
                table.append([method.upper(), f"{i}-{j}", n_i, n_j, 0, 0, "", "", f"{detect_seconds:.2f}", f"{match_seconds:.2f}"])
                continue
            ratio = result["inliers"] / result["matches"]
            table.append([method.upper(), f"{i}-{j}", n_i, n_j, result["matches"], result["inliers"],
                          f"{ratio:.2f}", f"{result['error']:.2f}", f"{detect_seconds:.2f}", f"{match_seconds:.2f}"])

            if (i, j) in SHOWN_PAIRS:
                picture = S.draw_matches(frames[i], frames[j], result["points_i"], result["points_j"])
                # 오른쪽 영상(j)의 테두리가 왼쪽 영상(i) 위에서 어디에 놓이는지 (H는 j → i 변환)
                outline = S.apply_homography(result["H"], corners).astype(np.int32)
                cv2.polylines(picture, [outline], True, (0, 255, 0), max(2, width // 300), cv2.LINE_AA)
                picture = fit_width(picture, 1100)
                panels.append(add_caption(picture, f"{method.upper()}  cam{i}-cam{j}: {result['matches']} matches, "
                                                   f"{result['inliers']} inliers ({ratio:.0%}), err {result['error']:.2f}px", 0.75))
        if panels:
            rows_for_figure.append(stack(panels, horizontal=True, gap=16))

    with open(out_dir / "fig2_feature_stats.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "pair", "keypoints_i", "keypoints_j", "matches", "inliers",
                         "inlier_ratio", "reproj_error_px", "detect_sec_per_image", "match_sec"])
        writer.writerows(table)

    # 화면에도 방식별 평균을 요약해서 보여 준다
    print("   방식   평균 짝 수   평균 inlier   평균 오차(px)   특징점 찾기(초/장)")
    for method in FEATURE_METHODS:
        rows = [r for r in table if r[0] == method.upper() and r[4] > 0]
        if rows:
            print(f"   {method.upper():5s} {np.mean([r[4] for r in rows]):9.0f} {np.mean([r[5] for r in rows]):12.0f} "
                  f"{np.mean([float(r[7]) for r in rows]):13.2f} {float(rows[0][8]):14.2f}   ({len(rows)}/12쌍 성공)")
        else:
            print(f"   {method.upper():5s} 모든 쌍 실패")
    return stack(rows_for_figure, horizontal=False, gap=16)


# ═══════════════════════════════════════════════════════════════════════════
#  결과물 3. 알고리즘별 중첩 영역 확대 비교
# ═══════════════════════════════════════════════════════════════════════════

def overlap_disagreement(frames: list[np.ndarray], layout: dict) -> tuple[np.ndarray, np.ndarray]:
    """겹치는 영역에서 "카메라들이 서로 얼마나 다르게 보고 있는가"를 픽셀마다 잰다.

    한 픽셀을 여러 카메라가 볼 때, 정렬이 완벽하다면 모두 같은 밝기를 내놓는다.
    정렬이 어긋난 곳(시차 등)에서는 카메라마다 다른 것을 내놓으므로 밝기가 제각각이다.
    → 픽셀마다 카메라들 밝기의 표준편차를 구하면 "어긋남 지도"가 된다. 값이 큰 곳 = 이중상이 생길 곳.

    밝기 그 자체가 아니라 "주변 평균을 뺀 무늬"를 비교한다. 실제 렌즈는 가장자리가 어둡게 찍혀서(비네팅)
    정렬이 완벽해도 카메라마다 밝기가 조금씩 다른데, 그 차이까지 어긋남으로 세면 정렬의 좋고 나쁨이 묻혀 버린다.
    무늬(가장자리, 글자)의 위치가 어긋났는지만 보려는 것이다.

    표준편차는 (제곱의 평균) − (평균의 제곱)의 제곱근이므로, 캔버스에 합·제곱합·개수 세 장을 쌓으면 구할 수 있다.

    반환: (어긋남 지도 [h, w], 두 대 이상이 보는 영역인지 여부 [h, w])
    """
    canvas_w, canvas_h = layout["canvas_size"]
    total = np.zeros((canvas_h, canvas_w), np.float32)      # 밝기의 합
    total_sq = np.zeros((canvas_h, canvas_w), np.float32)   # 밝기 제곱의 합
    count = np.zeros((canvas_h, canvas_w), np.float32)      # 그 픽셀을 보는 카메라 수
    window = max(15, int(canvas_w * 0.012) | 1)             # "주변"의 크기: 캔버스 가로의 1.2% (홀수)
    for image, cam in zip(S.warp_all(frames, layout), layout["cameras"]):
        seen = (cam["weight"] > 0.02).astype(np.float32)    # 영상 맨 가장자리는 제외
        gray = image.mean(axis=2)
        # 주변 평균 빼기: 영상이 있는 픽셀만 평균에 넣으려고 "합 ÷ 개수" 꼴로 계산한다
        size = (window, window)
        gray = gray - cv2.blur(gray * seen, size) / np.maximum(cv2.blur(seen, size), 1e-3)
        ys = slice(cam["y"], cam["y"] + cam["h"])
        xs = slice(cam["x"], cam["x"] + cam["w"])
        total[ys, xs] += gray * seen
        total_sq[ys, xs] += gray * gray * seen
        count[ys, xs] += seen
    overlap = count >= 2
    safe = np.maximum(count, 1)
    variance = np.maximum(total_sq / safe - (total / safe) ** 2, 0)
    return np.sqrt(variance) * overlap, overlap


def choose_zoom(disagreement: np.ndarray, zoom_w: int, zoom_h: int) -> tuple[int, int, int, int]:
    """확대해서 보여줄 위치를 자동으로 고른다: 기본 방식에서 어긋남이 가장 심한 곳.

    어긋남 지도를 확대 창 크기로 평균 내면(blur) "그 창 안의 평균 어긋남"이 되고, 그 최댓값 위치가 답이다.
    """
    averaged = cv2.blur(disagreement, (zoom_w, zoom_h))
    half_w, half_h = zoom_w // 2, zoom_h // 2
    averaged[:half_h, :] = averaged[-half_h:, :] = 0   # 창이 그림 밖으로 나가는 위치는 제외
    averaged[:, :half_w] = averaged[:, -half_w:] = 0
    cy, cx = np.unravel_index(np.argmax(averaged), averaged.shape)
    return int(cx - half_w), int(cy - half_h), zoom_w, zoom_h


def panel_with_inset(panorama: np.ndarray, zoom: tuple[int, int, int, int], panel_width: int) -> np.ndarray:
    """파노라마를 줄여서 그리고, 확대할 위치에 빨간 사각형, 오른쪽 위에 그 부분을 크게 붙인다. (논문 그림 방식)"""
    x, y, w, h = zoom
    crop = panorama[y:y + h, x:x + w]
    scale = panel_width / panorama.shape[1]
    panel = fit_width(panorama, panel_width)
    line = max(3, panel_width // 350)
    cv2.rectangle(panel, (int(x * scale), int(y * scale)), (int((x + w) * scale), int((y + h) * scale)), (0, 0, 255), line)

    inset = fit_width(crop, int(panel_width * 0.36))
    cv2.rectangle(inset, (0, 0), (inset.shape[1] - 1, inset.shape[0] - 1), (0, 0, 255), line * 2)
    margin = int(panel_width * 0.01)
    panel[margin:margin + inset.shape[0], panel_width - margin - inset.shape[1]:panel_width - margin] = inset
    return panel


def locate_in_other(reference: np.ndarray, other: np.ndarray, zoom: tuple[int, int, int, int]):
    """우리 파노라마(reference)의 확대 창이 "다른 프로그램이 만든 결과 그림(other)"에서는 어디인지 찾는다.

    다른 프로그램의 결과는 그림 크기도, 좌표도 우리 것과 다르다. 그래서 두 그림 사이에서 특징점을 짝지어
    "우리 그림 → 그 그림" 호모그래피를 구하고, 확대 창의 네 모서리를 그 변환으로 옮긴다.
    옮겨진 네 점을 감싸는 직사각형이 그 그림에서 같은 곳을 가리키는 창이다. 못 찾으면 None.
    """
    def small(image):   # 특징점은 줄인 그림에서 찾아도 충분하다 (빠르다)
        scale = min(1.0, 1600 / image.shape[1])
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale

    ref_small, ref_scale = small(reference)
    other_small, other_scale = small(other)
    sift = cv2.SIFT_create(4000)
    kp_a, desc_a = sift.detectAndCompute(cv2.cvtColor(ref_small, cv2.COLOR_BGR2GRAY), None)
    kp_b, desc_b = sift.detectAndCompute(cv2.cvtColor(other_small, cv2.COLOR_BGR2GRAY), None)
    if desc_a is None or desc_b is None:
        return None
    pairs = [m for m, n in (pair for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2) if len(pair) == 2)
             if m.distance < 0.75 * n.distance]
    if len(pairs) < 20:
        return None
    src = np.float32([kp_a[m.queryIdx].pt for m in pairs]) / ref_scale       # 우리 그림의 원래 좌표
    dst = np.float32([kp_b[m.trainIdx].pt for m in pairs]) / other_scale     # 그 그림의 원래 좌표
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        return None
    x, y, w, h = zoom
    corners = cv2.perspectiveTransform(np.float32([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]]), H).reshape(4, 2)
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, other.shape[1]), min(y1, other.shape[0])
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def figure3(frames: list[np.ndarray], calibration: dict, zoom, out_dir: Path, truth: dict | None = None,
            deep: np.ndarray | None = None, deep_name: str = "UDIS++ (deep learning)"):
    """같은 9장을 여러 알고리즘으로 스티칭하고, 같은 위치를 확대해 나란히 비교한다.

    truth : 가짜 데이터의 정답 (evaluate.find_truth 의 결과). 있으면 정답 대비 점수표도 만든다.
    deep  : 다른 프로그램(딥러닝 등)이 만든 결과 그림. 있으면 (c) 자리에 넣는다.

    반환: (전체 비교 그림, 확대 부분만 모은 그림, 알고리즘별 파노라마 dict, 시차 지도 그림 또는 None)
    """
    assert ALGORITHMS[0][0] == "homography"   # 확대 위치를 기본 방식의 어긋남으로 정하므로 맨 먼저 계산돼야 한다
    wanted = ALGORITHMS + EXTRA_SCORED
    if deep is not None:
        # --deep 을 주면 그림의 (c) 칸은 그 그림이 차지한다. 원래 (c) 였던 방식은 그림에서는 빠지지만 점수표에는 남으므로,
        # 점수표에서 "(c)"라는 글자를 떼어 그림의 (c)(딥러닝)와 헷갈리지 않게 한다.
        # (딥러닝 결과는 카메라 두 대짜리이고 좌표계도 달라서 정답 대비 점수는 매기지 않는다.)
        wanted = [(warp, blend, name.split(") ", 1)[1]) if n == 2 else (warp, blend, name)
                  for n, (warp, blend, name) in enumerate(ALGORITHMS)] + EXTRA_SCORED
    panoramas, metrics, scores = {}, [], []
    truth_image = regions = parallax_picture = None

    # 정렬 방식마다 한 번씩만 배치(layout)를 만든다. 지도들이 메모리를 많이 쓰므로 하나 끝나면 지우고 다음으로.
    for warp in dict.fromkeys(w for w, _, _ in wanted):
        print(f"   [{warp}] 배치 계산 중...")
        layout = S.build_layout(calibration, warp, frames=frames, verbose=True)

        # "겹침 영역 어긋남": 블렌딩과 무관하게, 정렬이 얼마나 잘 됐는지만 재는 값. 정답이 없어도 잴 수 있다.
        disagreement, overlap = overlap_disagreement(frames, layout)
        values = disagreement[overlap]
        metrics.append([warp, f"{values.mean():.2f}", f"{np.percentile(values, 99):.1f}", f"{100 * (values > 20).mean():.2f}"])
        print(f"   정렬 {warp:10s}: 겹침 영역 어긋남 평균 {values.mean():.2f}, 상위 1% {np.percentile(values, 99):.1f}, "
              f"심하게 어긋난 면적 {100 * (values > 20).mean():.2f}%   (밝기 0~255 기준, 작을수록 좋음)")

        if warp == "homography" and zoom is None:
            zoom_w = int(layout["canvas_size"][0] * 0.20)
            zoom = choose_zoom(disagreement, zoom_w, int(zoom_w * 0.75))
            print(f"   확대 위치 (x, y, w, h) = {zoom}")
        if layout["parallax"] is not None:
            parallax_picture = ps.colorize_parallax(layout["parallax"], layout["canvas_size"])

        for warp_of, blend, name in wanted:
            if warp_of != warp:
                continue
            layout["seam_masks"] = None   # 이음새는 방식마다 새로 찾는다
            start = time.time()
            panorama = S.stitch_frame(frames, layout, blend)
            print(f"   {name}: 합성 {time.time() - start:.1f}초")
            panoramas[(warp, blend)] = panorama
            S.save_image(out_dir / f"panorama_{warp}_{blend}.jpg", panorama)
            if truth is not None:
                if regions is None:   # 채점 영역은 첫 결과(기본 방식)를 기준으로 한 번만 만들어 모두에게 똑같이 쓴다
                    truth_image, regions = E.make_regions(truth, layout, panorama)
                scores.append((name, E.score(panorama, truth_image, regions)))
        del layout

    with open(out_dir / "fig3_alignment_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["alignment", "overlap_disagreement_mean", "overlap_disagreement_p99", "area_over_20_percent"])
        writer.writerows(metrics)

    if scores:
        print("   정답 그림과의 비교 (MAE·BAD는 작을수록, PSNR·SSIM은 클수록 좋음)")
        with open(out_dir / "fig3_scores_vs_truth.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["algorithm", "region", "MAE", "PSNR_dB", "SSIM", "BAD_percent"])
            for name, by_region in scores:
                for region, v in by_region.items():
                    writer.writerow([name, region, f"{v['mae']:.2f}", f"{v['psnr']:.2f}", f"{v['ssim']:.4f}", f"{v['bad']:.2f}"])
                line = "   ".join(f"{region}: PSNR {v['psnr']:5.2f} SSIM {v['ssim']:.3f} BAD {v['bad']:5.2f}%"
                                  for region, v in by_region.items())
                print(f"   {name:36s} {line}")

    # 그림 조립: 칸마다 (파노라마, 확대 창, 이름)
    reference = panoramas[(ALGORITHMS[0][0], ALGORITHMS[0][1])]
    cells = [(panoramas[(warp, blend)], zoom, name) for warp, blend, name in ALGORITHMS]
    if deep is not None:
        deep_zoom = locate_in_other(reference, deep, zoom)
        if deep_zoom is None:
            print("   ※ --deep 그림에서 확대 위치를 찾지 못했습니다. 그 칸은 확대 없이 전체만 보여 줍니다.")
        cells[2] = (deep, deep_zoom, f"(c) {deep_name}")

    panels, crops = [], []
    for image, box, name in cells:
        panels.append(add_caption(panel_with_inset(image, box, 1500) if box else fit_width(image, 1500), name, 1.0))
        if box:
            x, y, w, h = box
            crops.append(add_caption(fit_width(image[y:y + h, x:x + w], 760), name, 0.8))
    # 칸마다 그림 비율이 다를 수 있으므로(딥러닝 결과 등) 높이를 맞춘 뒤 붙인다
    height = max(panel.shape[0] for panel in panels)
    panels = [cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
              for panel in panels]
    crop_height = min(crop.shape[0] for crop in crops)
    crops = [fit_height(crop, crop_height) for crop in crops]
    comparison = stack([stack(panels[:2], True, 24), stack(panels[2:], True, 24)], horizontal=False, gap=24)
    zoom_only = stack(crops, horizontal=True, gap=12)
    return comparison, zoom_only, panoramas, parallax_picture


# ═══════════════════════════════════════════════════════════════════════════
#  실행
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="과제 1-1 결과물 3종 그림 생성")
    parser.add_argument("folder", help="cam_행_열.* 파일 9개가 있는 폴더")
    parser.add_argument("--video", help="동영상 9개가 있는 폴더 (주면 원본 vs 스티칭 비교 동영상도 만든다)")
    parser.add_argument("--out", default="output/figures", help="출력 폴더")
    parser.add_argument("--warp", default="sweep", choices=["homography", "apap", "sweep"],
                        help="결과물 1의 정렬 방식 (sweep = 우리 방식)")
    parser.add_argument("--blend", default="seam", choices=["feather", "seam", "none"], help="결과물 1의 블렌딩 방식")
    parser.add_argument("--zoom", help="결과물 3의 확대 위치 'x,y,w,h' (생략하면 자동)")
    parser.add_argument("--deep", help="다른 프로그램(딥러닝 등)으로 만든 스티칭 결과 그림. 결과물 3의 (c) 자리에 넣는다")
    parser.add_argument("--deep-name", default="UDIS++ (deep learning)", help="--deep 그림에 붙일 이름")
    parser.add_argument("-c", "--calibration", default="calibration.json", help="캘리브레이션 저장 경로")
    parser.add_argument("--calibration-from",
                        help="다른 세트(무늬 많은 평면)로 해 둔 calibration.json. 주면 새로 캘리브레이션하지 않고 그것을 이 장면에 맞춰 쓴다")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [S.read_first_frame(p) for p in S.find_camera_files(args.folder)]
    zoom = tuple(int(v) for v in args.zoom.split(",")) if args.zoom else None
    truth = E.find_truth(args.folder)   # 가짜 데이터면 정답이 있고, 실제 촬영본이면 None
    deep = None
    if args.deep:
        deep = cv2.imdecode(np.fromfile(args.deep, np.uint8), cv2.IMREAD_COLOR)
        if deep is None:
            raise SystemExit(f"--deep 그림을 읽을 수 없습니다: {args.deep}")

    # 캘리브레이션 (SIFT 기준). 결과는 파일로도 저장해서 stitch.py image/video 가 그대로 쓸 수 있게 한다.
    print("[캘리브레이션]")
    if args.calibration_from:
        # 리그 캘리브레이션은 다른 세트의 것을 쓰고, 이 장면의 시차 정보만 다시 구한다
        base = S.load_calibration(args.calibration_from)
        S.check_frame_size(frames[0], base)
        calibration = S.adapt_to_scene(base, frames)
    else:
        calibration, _ = S.run_calibration(frames, "sift", debug_dir=None)
    Path(args.calibration).write_text(json.dumps(calibration), encoding="utf-8")

    print("\n[결과물 2] 특징점 매칭 결과")
    S.save_image(out_dir / "fig2_feature_matching.png", figure2(frames, out_dir))

    print("\n[결과물 3] 알고리즘별 중첩 영역 확대 비교")
    comparison, zoom_only, panoramas, parallax_picture = figure3(frames, calibration, zoom, out_dir, truth, deep, args.deep_name)
    S.save_image(out_dir / "fig3_algorithm_comparison.png", comparison)
    S.save_image(out_dir / "fig3_zoom_only.png", zoom_only)
    if parallax_picture is not None:
        S.save_image(out_dir / "fig3_parallax_map.png", parallax_picture)

    print("\n[결과물 1] 원본 영상 vs 스티칭된 영상")
    method_name = "Ours: rig-aware plane sweep + seam" if (args.warp, args.blend) == ("sweep", "seam") else f"{args.warp} + {args.blend}"
    panorama = panoramas.get((args.warp, args.blend))
    if panorama is None:   # 결과물 3에서 만들지 않은 조합이면 여기서 만든다
        panorama = S.stitch_frame(frames, S.build_layout(calibration, args.warp, frames=frames), args.blend)
    S.save_image(out_dir / "fig1_stitched.png", panorama)
    S.save_image(out_dir / "fig1_input_vs_stitched.png", figure1_image(frames, panorama, method_name))
    if args.video:
        # 동영상은 그 동영상의 첫 프레임으로 배치를 다시 만든다 (우리 방식의 시차 지도는 장면에 따라 달라지므로)
        first_frames = [S.read_first_frame(p) for p in S.find_camera_files(args.video)]
        S.check_frame_size(first_frames[0], calibration)
        layout = S.build_layout(calibration, args.warp, frames=first_frames, verbose=True)
        count = figure1_video(args.video, layout, args.blend, out_dir / "fig1_input_vs_stitched.mp4")
        print(f"   비교 동영상 {count} 프레임")

    print(f"\n완료 → {out_dir.resolve()}")
    for path in sorted(out_dir.iterdir()):
        print(f"   {path.name}")


if __name__ == "__main__":
    main()
