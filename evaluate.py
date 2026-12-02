"""
evaluate.py — 스티칭 결과를 "정답 그림"과 비교해 점수를 매긴다 (가짜 데이터 전용)

왜 필요한가
    "어느 알고리즘이 더 좋은가"를 눈으로만 판단하면 주관적이다. 가짜 데이터는 우리가 직접 만든 것이라
    정답을 알고 있으므로 숫자로 비교할 수 있다.

정답이란
    스티칭의 목표는 "가운데 카메라 자리에 아주 넓게 찍는 카메라 한 대가 있었다면 찍혔을 그림"을 만드는 것이다.
    make_test_data.py 가 바로 그 그림(scene_center.png)을 저장해 둔다.
    이것을 캔버스 좌표로 옮기면 스티칭 결과와 픽셀 단위로 겹쳐 놓고 비교할 수 있다.

    ※ 실제 카메라로 찍은 영상에는 정답이 없으므로 이 채점은 할 수 없다.
       그때는 make_figures.py 의 "겹침 영역 불일치"(카메라끼리 서로 얼마나 다른가)만 잴 수 있다.

점수의 종류
    MAE   : 픽셀 밝기 차이의 평균 (0~255 기준, 작을수록 좋다)
    PSNR  : 차이를 데시벨로 나타낸 것 (클수록 좋다. 3dB 오르면 오차 에너지가 절반)
    SSIM  : 무늬(구조)가 얼마나 비슷한가 (0~1, 클수록 좋다). 밝기보다 "모양이 맞는가"에 민감하다
    BAD % : 밝기 차이가 30을 넘는 픽셀의 비율 = 이중상이나 어긋남이 눈에 띄는 면적 (작을수록 좋다)

    영역별로 따로 잰다:
      all     : 그림 전체
      overlap : 두 대 이상의 카메라가 겹쳐 보는 곳 (스티칭의 솜씨가 드러나는 곳)
      cards   : 벽에서 튀어나온 카드와 그 주변 (시차 때문에 가장 어려운 곳)
"""

import json
from pathlib import Path

import cv2
import numpy as np

BAD_THRESHOLD = 30.0   # 밝기 차이가 이보다 크면 "눈에 띄게 틀린 픽셀"로 센다
CARD_MARGIN = 0.05     # 카드 주변을 얼마나 넓게 볼지: 카메라 영상 가로 길이의 5%


def find_truth(image_folder: str) -> dict | None:
    """영상 폴더에 딸린 정답 파일들을 찾는다. 없으면 None (= 실제 촬영본).

    make_test_data.py 는 <출력 폴더>/images, <출력 폴더>/video 에 영상을, <출력 폴더> 에 정답을 둔다.
    그래서 폴더 이름이 images 나 video 일 때만 한 단계 위를 찾아본다. 아무 폴더나 위로 올라가 찾으면,
    data/ 아래에 둔 실제 촬영 세트(data/setA4 등)가 data/ 의 가짜 데이터 정답을 자기 것으로 잘못 집는다.
    (실제 세트에서 의미 없는 점수표가 만들어져서 발견된 문제다.)
    """
    folders = [Path(image_folder)]
    if Path(image_folder).name in ("images", "video"):
        folders.append(Path(image_folder).parent)
    for folder in folders:
        truth_path, scene_path = folder / "ground_truth.json", folder / "scene_center.png"
        if truth_path.exists() and scene_path.exists():
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
            # 한글 경로에서도 읽히도록 np.fromfile + imdecode 를 쓴다
            truth["scene_center"] = cv2.imdecode(np.fromfile(str(scene_path), np.uint8), cv2.IMREAD_COLOR)
            return truth
    return None


def truth_on_canvas(truth: dict, layout: dict):
    """정답 그림과 카드 영역을 캔버스 좌표로 옮긴다.

    좌표 변환: 벽 그림 →(가운데 카메라의 정답 H)→ 가운데 카메라 픽셀 좌표 →(−origin)→ 캔버스
    스티칭 코드도 가운데 카메라 좌표계를 기준으로 삼으므로, 이렇게 옮기면 둘이 같은 좌표계에 놓인다.

    반환: (정답 그림 [h, w, 3],  정답이 있는 영역 [h, w] bool,  카드 주변 영역 [h, w] bool)
    """
    canvas_w, canvas_h = layout["canvas_size"]
    xmin, ymin = layout["origin"]
    center = len(truth["cameras"]) // 2
    H_center = np.array(truth["cameras"][center]["H_scene_to_cam"])
    M = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], np.float64) @ H_center

    scene = truth["scene_center"]
    image = cv2.warpPerspective(scene, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(scene.shape[:2], 255, np.uint8), M, (canvas_w, canvas_h)) > 250

    # 카드 영역: 벽 그림 위에 카드 자리를 (여유를 두고) 칠한 뒤 같은 변환으로 옮긴다
    cards = np.zeros(scene.shape[:2], np.uint8)
    margin = int(layout["image_size"][0] * CARD_MARGIN)
    for card in truth.get("cards", []):
        cv2.rectangle(cards, (card["x"] - margin, card["y"] - margin),
                      (card["x"] + card["w"] + margin, card["y"] + card["h"] + margin), 255, -1)
    cards = cv2.warpPerspective(cards, M, (canvas_w, canvas_h)) > 127
    return image, valid, cards


def overlap_mask(layout: dict) -> np.ndarray:
    """두 대 이상의 카메라가 겹쳐 보는 캔버스 영역."""
    canvas_w, canvas_h = layout["canvas_size"]
    count = np.zeros((canvas_h, canvas_w), np.uint8)
    for cam in layout["cameras"]:
        count[cam["y"]:cam["y"] + cam["h"], cam["x"]:cam["x"] + cam["w"]] += (cam["weight"] > 0.005).astype(np.uint8)
    return count >= 2


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SSIM(구조적 유사도)을 픽셀마다 계산한다. a, b는 흑백 float32.

    주변 11x11(가우시안 가중)의 평균·분산·공분산으로 "밝기, 대비, 구조"가 얼마나 같은지를 0~1로 나타낸다.
    (Wang 외, "Image Quality Assessment: From Error Visibility to Structural Similarity", 2004)
    """
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2   # 분모가 0이 되지 않게 하는 상수 (논문의 표준값)

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mean_a, mean_b = blur(a), blur(b)
    var_a = blur(a * a) - mean_a ** 2
    var_b = blur(b * b) - mean_b ** 2
    cov = blur(a * b) - mean_a * mean_b
    return ((2 * mean_a * mean_b + c1) * (2 * cov + c2)) / ((mean_a ** 2 + mean_b ** 2 + c1) * (var_a + var_b + c2))


def score(panorama: np.ndarray, truth_image: np.ndarray, regions: dict) -> dict:
    """스티칭 결과를 정답과 비교한다. regions = {"이름": 영역 마스크} → {"이름": {"mae", "psnr", "ssim", "bad"}}

    비교 전에 전체 밝기를 맞춘다: 스티칭 결과의 밝기 수준은 9대 카메라 밝기의 대략 평균이라서
    정답 그림(카메라 밝기 차이를 넣기 전의 원본)과는 전체적으로 몇 % 다르다.
    이건 정렬 솜씨와 무관하므로, 채널마다 "곱했을 때 정답에 가장 가까워지는 배율"을 구해 곱한 뒤 비교한다.
    """
    result = panorama.astype(np.float32)
    truth = truth_image.astype(np.float32)
    everywhere = regions["all"]
    for ch in range(3):
        p, t = result[..., ch][everywhere], truth[..., ch][everywhere]
        result[..., ch] *= float((p * t).sum() / max((p * p).sum(), 1e-6))   # 최소제곱 배율

    difference = np.abs(result - truth).mean(axis=2)                 # 픽셀별 밝기 차이 (세 채널 평균)
    squared = ((result - truth) ** 2).mean(axis=2)
    similarity = ssim_map(cv2.cvtColor(np.clip(result, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32),
                          cv2.cvtColor(truth_image, cv2.COLOR_BGR2GRAY).astype(np.float32))

    scores = {}
    for name, mask in regions.items():
        if not mask.any():
            continue
        mse = float(squared[mask].mean())
        scores[name] = {
            "mae": float(difference[mask].mean()),
            "psnr": float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9))),
            "ssim": float(similarity[mask].mean()),
            "bad": float((difference[mask] > BAD_THRESHOLD).mean() * 100),
        }
    return scores


def make_regions(truth: dict, layout: dict, panorama: np.ndarray):
    """채점할 영역들을 만든다. layout 은 기본(homography) 배치를 넣는다 — 모든 알고리즘에 같은 영역을 쓰려고."""
    truth_image, truth_valid, cards = truth_on_canvas(truth, layout)
    filled = panorama.max(axis=2) > 0                       # 스티칭 결과가 채워진 곳
    filled = cv2.erode(filled.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0   # 맨 가장자리는 제외
    everywhere = truth_valid & filled
    regions = {"all": everywhere, "overlap": everywhere & overlap_mask(layout), "cards": everywhere & cards}
    return truth_image, regions
