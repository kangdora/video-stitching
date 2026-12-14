"""
ar_postprocess.py — 녹화해 둔 9대의 원본 프레임으로 "손이 한 겹으로 보이고, 가상 공이 손에 가려지는" 스티칭 영상을 만든다 (후처리)

═══════════════════════════════════════════════════════════════════════════
 왜 필요한가
═══════════════════════════════════════════════════════════════════════════

 스티칭은 판(기준 평면)에 맞춰 9대의 영상을 겹친다. 판 위의 글자는 정확히 겹치지만, 판보다 앞에 있는 손은
 카메라마다 조금씩 다른 자리에 찍혀서(시차) 겹쳐 놓으면 두 겹, 세 겹으로 보인다. 실시간 화면에서는 이것을 고칠 시간이 없었다.
 녹화한 뒤에는 시간이 넉넉하므로, 프레임마다 손을 따로 떼어 한 자리로 모은 다음 다시 붙인다.

═══════════════════════════════════════════════════════════════════════════
 방법 (프레임마다)
═══════════════════════════════════════════════════════════════════════════

 ① 카메라별로 펴기
     9대의 영상을 각각 스티칭 캔버스(가운데 카메라 기준)로 옮기고 밝기·색을 보정한다. 아직 섞지는 않는다.

 ② 카메라별로 손 찾기 (빈 판과 비교)
     같은 조건에서 손 없이 찍어 둔 "빈 판"을 똑같이 펴 두고, 지금 프레임과 다른 곳을 찾는다.
     다른 곳에는 손(과 시계)도 있고 손의 그림자도 있다. 그림자는 판 위에 있는 것이라 떼어 내면 안 된다. 구별하는 근거:
       - 그림자는 판의 색이 그대로 어두워진 것이다 (빨강·초록·파랑의 비율이 거의 안 변한다)
       - 손은 색 자체가 다르다 (살색은 빨강의 비율이 높다)
       - 시계처럼 색이 없는 물체는 색으로는 그림자와 구별이 안 되지만, 빈 판에 없던 또렷한 무늬(모서리)가 새로 생긴다
     이렇게 고른 픽셀들의 틈을 메우고(시계는 손목과 손 사이에 끼어 있다) 작은 조각을 버리면 카메라별 손 영역이 된다.

 ③ 손이 얼마나 밀려 보이는지 구하기 (시차 κ)
     3x3 어레이에서는 판보다 앞에 있는 점이 카메라 k 의 영상에서  (제자리) − κ·b_k  에 찍힌다.
     b_k 는 카메라 k 의 기준선 벡터(캘리브레이션에 들어 있다), κ 는 "판에서 얼마나 튀어나왔는가"를 나타내는 숫자 하나다.
     (stitch.py 의 "우리 방식"과 같은 모델이다. 판까지의 거리가 Z0, 점까지의 거리가 Z 이면 κ = Z0/Z − 1)
     손 전체가 대략 같은 깊이에 있다고 보고, κ 후보를 하나씩 넣어 카메라별 손 영역을 κ·b_k 만큼 되밀어 본다.
     κ 가 맞으면 9대의 손 영역이 한 자리에 포개진다. 가장 잘 포개지는 κ 를 고른다.
     (앞 프레임의 κ 를 믿을 만하면 그 둘레부터 찾는다. 손의 깊이는 프레임 사이에 조금씩만 변하기 때문이다.)

 ③-2 카메라끼리 의견 맞추기
     ②는 카메라마다 따로 한 판정이라 서로 조금씩 다르다. κ 를 알았으니 9대의 판정을 한 자리에 모아 다수결을 한다.
     한 카메라가 손의 일부를 놓쳤어도 다른 카메라들이 그 자리를 손이라고 하면 손으로 보고,
     한 카메라만 손이라고 한 곳은 손에서 뺀다.

 ④ 다시 붙이기
     판:  카메라마다 "손이 아닌 픽셀"만 써서 섞는다. 한 카메라에서 손에 가려진 판은 다른 카메라가 보고 있으므로 판이 손 자국 없이 채워진다.
          (모든 카메라에서 손에 가려진 곳은 빈 판의 그림으로 채운다. 어차피 그 위에 손이 그려진다.)
     손:  카메라별 손 픽셀을 κ·b_k 만큼 옮겨 한 자리에 모아서 섞는다. 가운데 카메라가 본 위치에 손이 한 겹으로 그려진다.

 ⑤ 가상 공과 가림
     판 위에 공의 그림자와 공을 그리고, 그 위에 손을 덮는다. 그래서 손가락이 공 앞에 있는 것처럼 보인다.
     손이 공에 닿으면(공의 자리에 손이 일정 비율 이상 겹치면) 공이 초록색으로 바뀌고 고리가 생긴다.

═══════════════════════════════════════════════════════════════════════════
 정직하게 적어 두는 한계
═══════════════════════════════════════════════════════════════════════════
   - 실시간이 아니다. 녹화한 원본을 나중에 처리한 것이다.
   - 가림은 "손은 언제나 공 앞에 있다"고 가정한 2차원 처리다. 손과 공의 앞뒤를 픽셀마다 재서 정한 것이 아니다.
     (③의 κ 로 손 전체의 대략적인 깊이는 알 수 있어서 화면에 함께 출력하지만, 가림 판정에는 쓰지 않는다.)
   - "닿음"도 화면에서 겹친 넓이로 판정한다. 실제로 쥐었는지를 인식하는 것이 아니다.
   - 손 전체를 한 깊이로 본다. 손가락마다 깊이가 다르면 그 차이만큼은 가장자리가 흐려질 수 있다.
   - 손에 가려 어느 카메라에도 안 보인 판은 빈 판의 그림으로 채운다 (그 순간의 그림자는 들어 있지 않다).
   - 손 찾기는 "빈 판과 다르고, 그림자가 아니고, 살색이 섞인 덩어리"라는 색 기준이다. 조명·배경·손의 색이 달라지면
     위쪽의 기준값(DIFF_MIN, SKIN_MIN, 살색 범위)을 다시 맞춰야 한다. 장갑이나 살색이 아닌 물체는 찾지 못한다.

 확인한 것 (2026-12-04, 재조립한 3x3 리그의 녹화 20261204_001345 에서 고른 8프레임, 절반 크기 원본)
   - 8프레임 모두 손이 한 겹으로 나왔다. 포개진 정도 0.82~0.92, κ 0.138~0.231 (판에서 약 13~19cm 앞)
   - 손이 없는 프레임(빈 판을 넣어 시험)은 "손 없음"으로 나오고 공은 주황색 그대로다
   - 걸린 시간: 노트북 CPU 에서 프레임당 약 2.5초 (출력 가로 1280)
   - 연속한 프레임에서 손 가장자리가 떨리는지는 아직 못 봤다 (8프레임은 서로 떨어져 있다). 전체를 돌려 보고 확인해야 한다

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    python ar_postprocess.py <원본 폴더> --calibration calibration.json --reference <기준 프레임 폴더> --background <빈 판 폴더> --out result.mp4

    <원본 폴더>      NNNN/cam_행_열.jpg 구조 (프레임마다 폴더 하나, 이름순으로 처리)
    --reference      캘리브레이션에 쓴 정지 세트 9장 (밝기 맞춤에 쓴다. 절반 크기 사본이어도 된다)
    --background     손 없이 찍은 빈 판 9장. 세트가 여러 개(하위 폴더)면 평균해서 쓴다
    --side-by-side   "원본 9개 | 결과"를 나란히 놓은 영상도 저장할 경로
    --fps 8.4        출력 영상의 초당 프레임 수 (녹화할 때의 속도)
    --ball-pos 0.5,0.5 --ball-size 70 --ball-lift 35   공의 위치(화면의 0~1), 지름 mm, 판에서 공 중심까지 mm
    --no-ball        공 없이 손 두 겹만 없앤다
    --debug 폴더     프레임마다 "기존 방식 | 결과 | 찾은 손 영역" 비교 그림을 저장한다
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import ar_overlay as A
import fast_stitch as F
import stitch as S

# ───────── ② 손 찾기 ─────────
DIFF_MIN = 22.0        # 빈 판과 밝기가 이보다 크게 다르면 "무언가 달라졌다" (0~255 기준. 노이즈와 JPEG 얼룩은 이보다 작다)
CHROMA_MIN = 0.03      # 색의 비율(R, G, B 를 합으로 나눈 값)이 이보다 크게 달라지면 그림자가 아니라 물체다
SHADOW_RANGE = (0.15, 1.03)   # 그림자로 볼 밝기 비율의 범위 (빈 판 대비). 이보다 어두우면 그림자가 아니라 검은 물체로 본다
EDGE_MIN = 26.0        # 빈 판에 없던 모서리로 볼 밝기 기울기의 크기
CLOSE_SIZE = 19        # 고른 픽셀 사이의 틈을 메우는 크기 (화면 픽셀). 손목시계의 폭보다 조금 작게
MIN_AREA = 900         # 이보다 작은 조각은 버린다 (화면 픽셀 수)
SKIN_MIN = 0.25        # 조각 안에 살색 픽셀이 이 비율 이상 있어야 손으로 인정한다 (색 있는 면 위의 그림자 등을 걸러낸다)
# ───────── ③ 시차 ─────────
KAPPA_MAX = 0.60       # 찾아볼 κ 의 최댓값 (0.60 = 판에서 약 39cm 앞, 촬영 거리 1m 기준)
KAPPA_NEAR = 0.06      # 앞 프레임의 κ 를 알 때는 그 둘레 ±0.06 만 찾아본다 (손의 깊이는 프레임 사이에 조금씩만 변한다)
AGREE_GOOD = 0.6       # 포개진 정도가 이보다 낮으면 그 프레임의 κ 를 믿지 않는다
KAPPA_STEP = 0.003
# ───────── ④ 다시 붙이기 ─────────
EXCLUDE_GROW = 5       # 판을 섞을 때 손 영역을 이만큼 넓혀서 뺀다 (손 가장자리의 흐린 살색이 판에 묻지 않게)
# ───────── ⑤ 공 ─────────
TOUCH_MIN = 0.04       # 공의 자리에 손이 이 비율 이상 겹치면 "닿았다"
BALL_COLOR = (40, 90, 235)       # 평소의 공 색 (BGR, 주황빛 빨강)
BALL_TOUCHED = (70, 200, 70)     # 닿았을 때의 색 (초록)


def read_set(folder: Path) -> list[np.ndarray]:
    """폴더에서 cam_행_열 영상 9장을 읽는다."""
    return [S.read_first_frame(p) for p in S.find_camera_files(str(folder))]


def find_hand(current: np.ndarray, background: np.ndarray, seen: np.ndarray,
              skin_min: float = SKIN_MIN, min_area: int = MIN_AREA):
    """② 카메라 한 대의 편 그림에서 손(판 앞의 물체) 영역을 찾는다. current, background: [h, w, 3] float32.

    skin_min, min_area : 조각을 손으로 인정하는 기준 (살색 픽셀의 비율, 최소 넓이). 기본값은 맨팔을 찍은 녹화에 맞춘 것이다.
                         긴 소매를 입으면 손과 소매가 한 조각이 되어 살색 비율이 낮아지므로, 그때는 skin_min 을 낮춰 부른다.

    반환: (손 영역 [h, w] bool,  빈 판과 달라진 곳 [h, w] bool — 손과 그림자를 모두 포함)
    """
    cur = cv2.GaussianBlur(current, (3, 3), 0)
    bg = cv2.GaussianBlur(background, (3, 3), 0)
    changed = (np.abs(cur - bg).max(axis=2) > DIFF_MIN) & seen

    # 그림자 판정: 색의 비율은 그대로이고 밝기만 줄었는가
    sum_cur, sum_bg = cur.sum(axis=2) + 1.0, bg.sum(axis=2) + 1.0
    ratio = sum_cur / sum_bg
    chroma = np.abs(cur / sum_cur[..., None] - bg / sum_bg[..., None]).max(axis=2)
    shadow_like = (chroma < CHROMA_MIN) & (ratio > SHADOW_RANGE[0]) & (ratio < SHADOW_RANGE[1])

    # 색이 없는 물체(시계)를 위한 판정: 빈 판에 없던 또렷한 모서리가 생겼는가
    gray_cur, gray_bg = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY), cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)

    def edges(gray):
        return np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # 빈 판의 모서리는 주변으로 조금 넓혀서 뺀다 (1~2픽셀 어긋난 것을 새 모서리로 착각하지 않게)
    new_edge = (edges(gray_cur) - 1.5 * cv2.dilate(edges(gray_bg), np.ones((5, 5), np.uint8))) > EDGE_MIN * 4

    seed = changed & (~shadow_like | new_edge)
    mask = seed.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))                         # 점 같은 잡음 제거
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_SIZE, CLOSE_SIZE)))
    # 안쪽에 남은 구멍 메우기: 바깥에서부터 채워 들어가서 닿지 않는 곳이 구멍이다
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 2)
    mask = (padded != 0) | (flood == 0)
    mask = mask[1:-1, 1:-1].astype(np.uint8)
    # 조각마다 검사: 너무 작거나, 살색이 거의 없는 조각은 버린다.
    # 살색 기준(색상 H < 25, 채도 40~150, 밝기 > 25. OpenCV 의 HSV 눈금)은 실제 녹화의 손에서 잰 값이다.
    #   손은 조명을 덜 받아 꽤 어둡게 찍힌다(밝기의 중간값이 40~46). 그래서 밝기 기준을 높게 잡으면(60) 어두운 쪽 손이 통째로 빠진다.
    #   색상과 채도는 어두워도 그대로라서(중간값 H 11, S 115) 이 둘로 가린다. 밝기는 "거의 검정이라 색을 믿을 수 없는 픽셀"만 뺀다.
    # 시계는 살색이 아니지만 손목·손과 한 덩어리로 이어져 있어서 함께 남는다.
    hsv = cv2.cvtColor(np.clip(cur, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    skin = (hsv[..., 0] < 25) & (hsv[..., 1] > 40) & (hsv[..., 1] < 150) & (hsv[..., 2] > 25)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = []
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_area and skin[labels == label].mean() >= skin_min:
            keep.append(label)
    return np.isin(labels, keep) & seen, changed


def shifted(image: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """그림 전체를 offset(가로, 세로) 픽셀만큼 옮긴다. 소수점 이동도 된다(사이 값은 이웃 픽셀을 섞어 만든다)."""
    M = np.array([[1, 0, offset[0]], [0, 1, offset[1]]], np.float64)
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)


class Postprocessor:
    """한 번 준비해 두고(지도, 빈 판) 프레임마다 compose() 를 부른다."""

    def __init__(self, calibration: dict, reference: list[np.ndarray], background_sets: list[list[np.ndarray]],
                 width: int = 1280, input_scale: float = 0.5):
        layout = S.build_layout(calibration, "homography")
        # 밝기 맞춤용 기준 프레임은 캘리브레이션 해상도여야 한다. 절반 크기 사본이면 키워서 넘긴다 (밝기의 큰 흐름만 쓰므로 괜찮다)
        cal_w, cal_h = calibration["image_size"]
        reference = [f if f.shape[1] == cal_w else cv2.resize(f, (cal_w, cal_h), interpolation=cv2.INTER_LINEAR) for f in reference]
        self.stitcher = F.FastStitcher(layout, reference, "feather", width, input_scale, "cpu", equalize=True)
        self.layout, self.cams = layout, self.stitcher.cams
        self.size = self.stitcher.size                                   # (가로, 세로)
        self.scale = self.size[0] / layout["canvas_size"][0]             # 캔버스 → 화면의 배율
        # κ 가 1 일 때 카메라 k 의 영상이 화면에서 몇 픽셀 밀리는가 = 기준선 벡터 × 배율
        self.baseline = np.array(calibration["baselines"], np.float64) * self.scale
        for cam in self.cams:
            cam["seen"] = cam["share"] > 1e-4                            # 이 카메라의 영상이 있는 곳
        # 빈 판: 세트가 여러 개면 평균한다 (노이즈가 줄어든다)
        self.background = []
        for k in range(len(self.cams)):
            self.background.append(np.mean([self.warp(k, frames[k]) for frames in background_sets], axis=0).astype(np.float32))
        self.empty = self.blend(self.background)                         # 빈 판의 스티칭 그림

    def warp(self, k: int, frame: np.ndarray) -> np.ndarray:
        """① 카메라 k 의 프레임을 캔버스로 옮기고 밝기·색을 보정한다. 반환: 이 카메라가 차지하는 구역 크기의 [h, w, 3] float32"""
        cam = self.cams[k]
        moved = cv2.remap(frame, cam["fixed"][0], cam["fixed"][1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return moved.astype(np.float32) * cam["correct"]

    def blend(self, warped: list[np.ndarray]) -> np.ndarray:
        """기존 방식: 카메라별 그림을 몫(share)대로 그냥 섞는다 (손이 두 겹으로 나오는 방식. 비교용과 빈 판에 쓴다)."""
        canvas = np.zeros((self.size[1], self.size[0], 3), np.float32)
        for cam, image in zip(self.cams, warped):
            x0, y0, x1, y1 = cam["box"]
            canvas[y0:y1, x0:x1] += image * cam["share"][..., None]
        return canvas

    def on_canvas(self, k: int, patch: np.ndarray) -> np.ndarray:
        """카메라 k 의 구역 크기 그림을 화면 전체 크기의 그림 한가운데(제자리)에 놓는다."""
        x0, y0, x1, y1 = self.cams[k]["box"]
        full = np.zeros((self.size[1], self.size[0]) + patch.shape[2:], np.float32)
        full[y0:y1, x0:x1] = patch
        return full

    def estimate_kappa(self, masks: list[np.ndarray], hint: float | None = None):
        """③ 카메라별 손 영역이 가장 잘 포개지는 κ 를 찾는다. 반환: (κ, 포개진 정도 0~1)

        hint 를 주면(앞 프레임의 κ) 그 둘레만 찾아본다. 결과가 시원찮으면 전체를 다시 찾는다.

        포개진 정도 = (그 픽셀을 보는 카메라가 "모두" 손이라고 한 넓이) ÷ (하나라도 손이라고 한 넓이).
        두 대 이상이 보는 곳에서만 센다. κ 가 틀리면 손의 가장자리마다 의견이 갈려서 이 값이 작아진다.
        """
        small = 0.5                                                      # 절반 크기로 줄여서 계산 (빠르고, κ 를 고르는 데는 충분하다)
        size = (int(self.size[0] * small), int(self.size[1] * small))
        hands = [cv2.resize(self.on_canvas(k, m.astype(np.float32)), size, interpolation=cv2.INTER_AREA) for k, m in enumerate(masks)]
        views = [cv2.resize(self.on_canvas(k, c["seen"].astype(np.float32)), size, interpolation=cv2.INTER_AREA) for k, c in enumerate(self.cams)]

        def score(kappa):
            hand_count = np.zeros(size[::-1], np.float32)
            view_count = np.zeros(size[::-1], np.float32)
            for k in range(len(self.cams)):
                offset = kappa * self.baseline[k] * small
                hand_count += shifted(hands[k], offset)
                view_count += shifted(views[k], offset)
            shared = view_count > 1.5
            anyone = shared & (hand_count > 0.5)
            everyone = shared & (hand_count > view_count - 0.4)
            return float(everyone.sum()) / max(float(anyone.sum()), 1.0)

        if hint is not None:
            near = [hint + n * KAPPA_STEP for n in range(-int(KAPPA_NEAR / KAPPA_STEP), int(KAPPA_NEAR / KAPPA_STEP) + 1)]
            best = max((score(kappa), float(kappa)) for kappa in near if 0 <= kappa <= KAPPA_MAX)
            if best[0] >= AGREE_GOOD:
                return best[1], best[0]
        # 먼저 듬성듬성(5배 간격) 훑어서 가장 좋은 곳을 찾고, 그 둘레만 촘촘히 다시 본다 (전부 촘촘히 보는 것보다 3배쯤 빠르다)
        coarse = KAPPA_STEP * 5
        best = max((score(kappa), float(kappa)) for kappa in np.arange(0.0, KAPPA_MAX + 1e-9, coarse))
        fine = [best[1] + n * KAPPA_STEP for n in range(-4, 5) if n != 0 and 0 <= best[1] + n * KAPPA_STEP <= KAPPA_MAX]
        best = max([best] + [(score(kappa), float(kappa)) for kappa in fine])
        return best[1], best[0]

    def gather(self, warped: list[np.ndarray], masks: list[np.ndarray], kappa: float):
        """④의 "손" 부분: 카메라별 손 픽셀을 κ·b_k 만큼 옮겨 한 자리에 모은다.

        반환: (손의 색을 몫으로 가중해 더한 것 [h, w, 3],  손이라고 한 몫의 합 [h, w],  그 자리를 보는 카메라들의 몫의 합 [h, w])
        """
        height, width = self.size[1], self.size[0]
        color, hand, view = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
        for k, cam in enumerate(self.cams):
            offset = kappa * self.baseline[k]
            weight = cam["share"] * masks[k]
            color += shifted(self.on_canvas(k, warped[k] * weight[..., None]), offset)
            hand += shifted(self.on_canvas(k, weight), offset)
            view += shifted(self.on_canvas(k, cam["share"]), offset)
        return color, hand, view

    def compose(self, frames: list[np.ndarray], ball: dict | None = None, hint: float | None = None) -> dict:
        """프레임 한 세트(9장)를 처리한다. hint = 앞 프레임의 κ (있으면 그 둘레부터 찾는다).

        반환: {"result", "plain"(기존 방식), "mask"(손 영역), "kappa", "agree", "touch", "has_hand"}
        """
        warped = [self.warp(k, f) for k, f in enumerate(frames)]
        found = [find_hand(w, b, c["seen"]) for w, b, c in zip(warped, self.background, self.cams)]
        masks, changed = [f[0] for f in found], [f[1] for f in found]
        has_hand = sum(int(m.sum()) for m in masks) > 4 * MIN_AREA
        kappa, agree = self.estimate_kappa(masks, hint) if has_hand else (0.0, 1.0)

        height, width = self.size[1], self.size[0]
        hand_sum = hand_weight = view_weight = None
        if has_hand:
            # 카메라끼리 의견 맞추기: 한 카메라가 손의 일부를 놓쳤어도(흐리게 찍혔거나 색이 애매해서) 다른 카메라들이 그 자리를 손이라고 하면 손으로 본다.
            # 거꾸로, 한 카메라만 손이라고 하고 나머지가 아니라고 하면(그 카메라에만 보이는 얼룩) 손에서 뺀다.
            #   1. 지금의 손 영역들을 κ 로 모아 "손이라고 한 비율"(vote)을 구한다
            #   2. 그 비율을 카메라 k 의 자리로 되돌려 놓고(−κ·b_k), 비율이 높은 곳 중 빈 판과 달라진 곳을 손에 더한다
            _, hand_weight, view_weight = self.gather(warped, masks, kappa)
            vote = hand_weight / np.maximum(view_weight, 1e-6)
            vote[view_weight < 0.02] = 0
            for k, cam in enumerate(self.cams):
                x0, y0, x1, y1 = cam["box"]
                back = shifted(vote, -kappa * self.baseline[k])[y0:y1, x0:x1]
                masks[k] = ((masks[k] & (back > 0.2)) | ((back > 0.5) & changed[k])) & cam["seen"]
            hand_sum, hand_weight, view_weight = self.gather(warped, masks, kappa)

        plane_sum, plane_weight = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32)
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EXCLUDE_GROW + 1, 2 * EXCLUDE_GROW + 1))
        for k, cam in enumerate(self.cams):
            x0, y0, x1, y1 = cam["box"]
            # ④ 판: 손이 아닌 픽셀만 (손 영역은 조금 넓혀서 뺀다)
            clear = cam["share"] * (cv2.dilate(masks[k].astype(np.uint8), grow) == 0)
            plane_sum[y0:y1, x0:x1] += warped[k] * clear[..., None]
            plane_weight[y0:y1, x0:x1] += clear
        plane = np.where(plane_weight[..., None] > 0.02, plane_sum / np.maximum(plane_weight, 1e-6)[..., None], self.empty)

        if has_hand:
            # 손의 불투명도: 그 자리를 보는 카메라들(몫으로 가중) 중 손이라고 한 비율. 절반쯤을 넘으면 손이다. 경계는 부드럽게.
            vote = hand_weight / np.maximum(view_weight, 1e-6)
            alpha = np.clip((vote - 0.35) / 0.3, 0, 1) * (view_weight > 0.02)
            alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 1.0)
            hand = hand_sum / np.maximum(hand_weight, 1e-6)[..., None]
        else:
            alpha, hand = np.zeros((height, width), np.float32), np.zeros((height, width, 3), np.float32)

        touch = False
        if ball is not None:
            # ⑤ 공: 닿았는지 먼저 본다 (공의 자리에 손이 겹친 비율)
            cx, cy, radius = ball["center"][0], ball["center"][1], ball["radius"]
            yy, xx = np.mgrid[0:height, 0:width]
            disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= (radius * 1.05) ** 2
            touch = float(alpha[disk].mean()) > TOUCH_MIN
            draw_ball_shadow(plane, ball)
            draw_ball(plane, ball, BALL_TOUCHED if touch else BALL_COLOR, ring=touch)
        result = plane * (1 - alpha[..., None]) + hand * alpha[..., None]      # 손을 맨 위에 덮는다 (2차원 가림)

        mask_view = np.zeros((height, width), np.float32)                      # 디버그용: 카메라별 손 영역을 몫대로 합친 것
        for k, cam in enumerate(self.cams):
            x0, y0, x1, y1 = cam["box"]
            mask_view[y0:y1, x0:x1] += cam["share"] * masks[k]
        return {"result": np.clip(result, 0, 255).astype(np.uint8), "plain": np.clip(self.blend(warped), 0, 255).astype(np.uint8),
                "mask": mask_view, "alpha": alpha, "kappa": kappa, "agree": agree, "touch": touch, "has_hand": has_hand}


def draw_ball_shadow(image: np.ndarray, ball: dict):
    """공의 그림자를 판 위에 그린다. 공 중심에서 빛이 가는 방향으로 판까지 내려간 자리에 흐린 원을 어둡게 칠한다."""
    cx, cy = ball["center"] + ball["shadow_offset"]
    radius = ball["radius"]
    x0, y0, x1, y1 = int(cx - 2 * radius), int(cy - 2 * radius), int(cx + 2 * radius), int(cy + 2 * radius)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, image.shape[1]), min(y1, image.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    darkness = 0.45 * np.clip((1.15 - distance) / 0.5, 0, 1)             # 가운데는 진하고 가장자리로 갈수록 옅게
    image[y0:y1, x0:x1] *= (1 - darkness)[..., None]


def draw_ball(image: np.ndarray, ball: dict, color: tuple, ring: bool):
    """빛을 받는 공을 그린다. 원 안의 픽셀마다 "공 표면이 향하는 방향"을 구해 밝기를 정한다 (람베르트 음영 + 반짝이는 점)."""
    cx, cy, radius = ball["center"][0], ball["center"][1], ball["radius"]
    reach = radius * (1.35 if ring else 1.05)
    x0, y0, x1, y1 = max(int(cx - reach), 0), max(int(cy - reach), 0), min(int(cx + reach) + 1, image.shape[1]), min(int(cy + reach) + 1, image.shape[0])
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = (xx - cx) / radius, (yy - cy) / radius
    r2 = dx * dx + dy * dy
    nz = -np.sqrt(np.clip(1 - r2, 0, 1))                                   # 카메라 쪽을 향하는 면의 z 성분 (카메라는 +z 를 본다)
    light = -A.LIGHT                                                       # 표면에서 빛이 오는 쪽을 가리키는 방향
    diffuse = np.clip(dx * light[0] + dy * light[1] + nz * light[2], 0, 1)
    # 반짝이는 점: 빛이 반사되어 카메라로 돌아오는 방향에 가까울수록 밝다
    reflect_z = 2 * (dx * light[0] + dy * light[1] + nz * light[2]) * nz - light[2]
    shine = np.clip(-reflect_z, 0, 1) ** 40
    shade = 0.32 + 0.68 * diffuse
    patch = image[y0:y1, x0:x1]
    inside = np.clip((1 - np.sqrt(r2)) * radius + 0.5, 0, 1)[..., None]    # 가장자리 1픽셀은 부드럽게
    rendered = np.array(color, np.float32) * shade[..., None] + 255 * 0.7 * shine[..., None]
    patch[:] = patch * (1 - inside) + np.clip(rendered, 0, 255) * inside
    if ring:   # 닿았을 때의 고리: 공 바깥 1.18~1.28배 반지름의 띠
        distance = np.sqrt(r2)
        band = np.clip(1 - np.abs(distance - 1.23) / 0.05, 0, 1)[..., None] * 0.85
        patch[:] = patch * (1 - band) + np.array(BALL_TOUCHED, np.float32) * band


def make_ball(post: Postprocessor, calibration: dict, position: tuple[float, float], size_mm: float, lift_mm: float) -> dict:
    """공이 화면의 어디에 얼마나 크게 그려지는지 계산한다 (ar_overlay 의 가상 카메라 사용)."""
    focal = A.FOCAL_MM * A.FOCUS_MM / (A.FOCUS_MM - A.FOCAL_MM) / (A.PIXEL_UM / 1000.0)      # 캘리브레이션(원본) 해상도 기준 초점거리
    distance = A.plane_distance(calibration, focal)                                           # 카메라에서 판까지 (mm)
    camera = A.VirtualCamera.for_stitched(post.layout, focal, display_width=post.size[0])
    canvas_w, canvas_h = post.layout["canvas_size"]
    center3d = camera.unproject((canvas_w * position[0], canvas_h * position[1]), distance - lift_mm)
    center = camera.project(center3d[None])[0]
    edge = camera.project((center3d + [size_mm / 2, 0, 0])[None])[0]
    radius = float(edge[0] - center[0])
    # 그림자가 떨어지는 자리: 공 중심에서 빛의 방향으로 판까지 → 가로·세로로 lift × (Lx, Ly) / Lz mm
    mm_to_px = radius / (size_mm / 2)
    shadow = lift_mm * A.LIGHT[:2] / A.LIGHT[2] * mm_to_px
    return {"center": center, "radius": radius, "shadow_offset": shadow, "distance": distance, "lift": lift_mm}


def main():
    parser = argparse.ArgumentParser(description="녹화한 원본 프레임으로 손 두 겹을 없애고 가상 공을 입힌 영상을 만든다 (후처리)")
    parser.add_argument("raw", help="원본 폴더 (NNNN/cam_행_열.jpg)")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--reference", required=True, help="캘리브레이션에 쓴 정지 세트 폴더 (밝기 맞춤용)")
    parser.add_argument("--background", required=True, help="빈 판 폴더 (9장, 또는 세트별 하위 폴더)")
    parser.add_argument("--out", default="output/ar_post.mp4")
    parser.add_argument("--side-by-side", help="'원본 9개 | 결과' 영상을 저장할 경로")
    parser.add_argument("--width", type=int, default=1280, help="스티칭 결과의 가로 픽셀 수")
    parser.add_argument("--fps", type=float, default=8.4)
    parser.add_argument("--ball-pos", default="0.5,0.5", help="공의 위치 '가로,세로' (화면의 0~1)")
    parser.add_argument("--ball-size", type=float, default=70.0, help="공의 지름 mm")
    parser.add_argument("--ball-lift", type=float, default=35.0, help="판에서 공 중심까지 mm (지름의 절반이면 공이 판에 닿아 있다)")
    parser.add_argument("--no-ball", action="store_true")
    parser.add_argument("--debug", help="프레임마다 비교 그림을 저장할 폴더")
    args = parser.parse_args()

    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    sets = sorted(p for p in Path(args.raw).iterdir() if p.is_dir())
    if not sets:
        raise SystemExit(f"{args.raw} 안에 프레임 폴더가 없습니다.")
    first = read_set(sets[0])
    input_scale = first[0].shape[1] / calibration["image_size"][0]       # 원본을 절반 크기로 받았으면 0.5
    background = Path(args.background)
    background_sets = [read_set(p) for p in sorted(background.iterdir()) if p.is_dir()] or [read_set(background)]

    start = time.time()
    post = Postprocessor(calibration, read_set(Path(args.reference)), background_sets, args.width, input_scale)
    ball = None
    if not args.no_ball:
        ball = make_ball(post, calibration, tuple(float(v) for v in args.ball_pos.split(",")), args.ball_size, args.ball_lift)
        print(f"공: 화면 ({ball['center'][0]:.0f}, {ball['center'][1]:.0f}), 반지름 {ball['radius']:.0f}픽셀, 판까지 {ball['distance']:.0f}mm")
    print(f"준비 {time.time() - start:.1f}초, 출력 {post.size[0]}x{post.size[1]}, 프레임 {len(sets)}개, 빈 판 {len(background_sets)}세트")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, post.size)
    side_writer = None
    if args.debug:
        Path(args.debug).mkdir(parents=True, exist_ok=True)
    touched = 0
    hint = None            # 앞 프레임의 κ (믿을 만할 때만)
    for n, folder in enumerate(sets):
        frames = read_set(folder)
        made = post.compose(frames, ball, hint)
        hint = made["kappa"] if made["has_hand"] and made["agree"] >= AGREE_GOOD else None
        writer.write(made["result"])
        if args.side_by_side:
            view = F.side_by_side(frames, made["result"])
            if side_writer is None:
                side_writer = cv2.VideoWriter(args.side_by_side, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (view.shape[1], view.shape[0]))
            side_writer.write(view)
        touched += made["touch"]
        # 손의 대략적인 깊이: κ = Z0/Z − 1 이므로 판에서 Z0 − Z = Z0·κ/(1 + κ) mm 앞
        ahead = (ball["distance"] if ball else 1000.0) * made["kappa"] / (1 + made["kappa"])
        print(f"   {folder.name}: 손 {'있음' if made['has_hand'] else '없음'}, 시차 κ {made['kappa']:.3f} (판에서 약 {ahead:.0f}mm 앞), "
              f"포개진 정도 {made['agree']:.2f}{', 닿음' if made['touch'] else ''}")
        if args.debug:
            overlay = made["plain"].copy()
            overlay[made["mask"] > 0.5] = (0.5 * overlay[made["mask"] > 0.5] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
            cv2.imwrite(str(Path(args.debug) / f"{folder.name}.jpg"), np.hstack([made["plain"], made["result"], overlay]))
    writer.release()
    if side_writer is not None:
        side_writer.release()
    print(f"완료: {len(sets)}프레임 (닿음 {touched}프레임), {time.time() - start:.1f}초 → {out}")


if __name__ == "__main__":
    main()
