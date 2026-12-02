"""
make_test_data.py — 진짜 카메라가 없을 때 쓰는 "가짜 3x3 카메라 어레이" 데이터 생성기

═══════════════════════════════════════════════════════════════════════════
 무엇을 흉내 내나: 실제 리그 (HIKROBOT 카메라 9대가 평평한 판에 나란히 달린 구조)
═══════════════════════════════════════════════════════════════════════════

 9대가 모두 "같은 방향(정면)"을 보고, 위치만 가로·세로로 일정 간격씩 떨어져 있다고 가정한다.
 (광축이 평행한 배열. 사진상 각 카메라 아래의 스테이지가 이동용이라 이렇게 판단했다. 현장에서 확인 필요.)

 위에서 본 모습 (가운데 행의 카메라 3대, 벽을 향해 촬영):

            벽 (거리 D)
     ══════════════════════════════
       ├──── cam0 가 보는 폭 ────┤
              ├──── cam1 가 보는 폭 ────┤
                     ├──── cam2 가 보는 폭 ────┤
          ▲          ▲          ▲
        cam0       cam1       cam2
          └─간격 B──┘

 여기서 나오는 중요한 성질 두 가지 (README.md 에 수식과 표로 정리):

  (1) 겹침은 "거리"가 정한다.
      카메라 한 대가 벽에서 보는 폭 = D × (센서 폭 / 초점거리). 멀수록 넓게 본다.
      이웃 카메라는 그 폭을 B(간격)만큼 옆으로 옮겨서 보므로
          겹침 비율 = 1 − B / (한 대가 보는 폭)
      가까우면 겹침이 0이 되어 스티칭 자체가 불가능하고, 멀면 9대가 거의 같은 곳을 본다.

  (2) 벽보다 앞에 튀어나온 물체는 카메라마다 다른 위치에 찍힌다 (시차, parallax).
      호모그래피는 "평면 하나"만 정확히 맞출 수 있으므로, 벽에 맞추면 튀어나온 물체는
      겹치는 영역에서 이중으로 보인다. 알고리즘 비교(결과물 3)는 바로 이 부분을 보는 것이다.
      → 그래서 이 생성기는 벽 앞에 높이가 다른 "카드" 몇 장을 띄워서 시차를 일부러 만든다.

 그 밖에 실제 장비의 "지저분함"도 넣는다.
      장착 오차(카메라가 미세하게 틀어짐), 카메라별 밝기·색 차이, 센서 노이즈

 스티칭 코드(stitch.py)는 이 정답들을 모르는 채로 9장만 보고 맞춰야 한다.
 정답은 data/ground_truth.json 에 따로 저장해 두므로 나중에 채점할 수 있다.

실행
    python make_test_data.py                     # 기본: 벽 + 튀어나온 카드(시차 있음)
    python make_test_data.py --flat              # 카드 없이 벽만 (시차 없음, 가장 쉬운 경우)
    python make_test_data.py --distance 2000     # 촬영 거리를 2 m로 바꿔 보기 (겹침이 어떻게 변하나)
    python make_test_data.py --source a.jpg      # 내 사진을 "벽"으로 사용

결과물
    data/scene.png              벽 그림 원본
    data/images/cam_r_c.png     카메라 9대의 정지 영상 (r=행, c=열)
    data/video/cam_r_c.mp4      카메라 9대의 동영상 (공 하나가 벽 위를 움직임)
    data/ground_truth.json      각 카메라의 정답 변환행렬·밝기 계수와 리그 제원
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ───────────────────────── 리그 제원 ─────────────────────────
# ★추정★ 표시가 있는 값은 사진을 보고 어림한 것이다. 실제 값을 알게 되면 여기만 고치면 된다.
ROWS, COLS = 3, 3            # 카메라 배열 (3행 3열)
CAM_W, CAM_H = 3072, 2048    # 카메라 해상도. 실제 카메라(MV-CE060-10UC)에서 읽은 값. --size 로 변경 가능
FOCAL_MM = 25.0              # 렌즈 초점거리 (사진의 렌즈 표기 "25mm 1:2.0 1/1.8" 에서 확인)
PIXEL_UM = 2.4               # 센서의 픽셀 한 칸 크기(마이크로미터). MV-CE060-10UC 제원표 값. --pixel-um 으로 변경 가능
PITCH_X_MM = 105.0           # 이웃 카메라의 좌우 간격 (렌즈 중심 사이 거리). 사용자가 자로 잰 값 (약 10.5cm)
PITCH_Y_MM = 105.0           # 이웃 카메라의 상하 간격. 사용자가 자로 잰 값 (약 10.5cm)
DISTANCE_MM = 1100.0         # 카메라에서 벽까지의 거리. 실제 촬영 거리(약 110cm)에 맞췄다. --distance 로 변경 가능

# ───────────────────────── 지저분함의 크기 ─────────────────────────
JITTER = 0.03                # 장착 오차: 영상 네 모서리를 영상 크기의 ±3% 만큼 무작위로 이동
GAIN_RANGE = (0.80, 1.20)    # 카메라별 전체 밝기 배율 범위 (0.8 = 20% 어둡게)
TINT_RANGE = (0.95, 1.05)    # 카메라별 색(B,G,R 채널별) 배율 범위 → 화이트밸런스 차이 흉내
NOISE_SIGMA = 3.0            # 센서 노이즈의 표준편차 (0~255 밝기 기준)
VIGNETTE = 0.25              # 비네팅: 영상 모서리가 중심보다 25% 어둡다 (조리개를 활짝 열면 실제 렌즈에서 흔한 정도)
VIDEO_FRAMES = 30            # 동영상 프레임 수
VIDEO_FPS = 15               # 동영상 초당 프레임 수

# 벽 앞에 띄울 카드들: (가로 위치, 세로 위치, 벽에서 튀어나온 높이 mm)
# 위치는 벽 그림 전체에 대한 비율(0~1). 카메라들이 겹쳐 보는 영역에 오도록 골랐다.
CARDS = [
    (0.36, 0.36, 15.0),
    (0.63, 0.40, 30.0),
    (0.50, 0.66, 50.0),
    (0.30, 0.68, 20.0),
]


def rig_geometry(distance_mm: float) -> dict:
    """리그 제원과 촬영 거리로부터 "영상에서 몇 픽셀"에 해당하는 값들을 계산한다.

    핀홀 카메라의 기본 관계 (닮은 삼각형):

        센서 위의 길이        벽 위의 길이
        ─────────────  =  ─────────────
          초점거리 f          거리 D

    → 벽 위의 1 mm 는 센서 위에서 f/D mm 이고, 픽셀로는 (f/D) / (픽셀 크기) 칸이다.
    """
    focal_px = FOCAL_MM * 1000.0 / PIXEL_UM        # 초점거리를 "픽셀 칸 수"로 나타낸 값 (25mm / 2.4um ≈ 10417)
    mm_per_px = distance_mm / focal_px             # 벽 위에서 픽셀 한 칸이 차지하는 길이 (mm)

    # 이웃 카메라는 B mm 옆에 있으므로, 벽 그림에서 B / mm_per_px 픽셀만큼 옮겨진 영역을 본다.
    step_x = int(round(PITCH_X_MM / mm_per_px))
    step_y = int(round(PITCH_Y_MM / mm_per_px))
    overlap_x = 1 - step_x / CAM_W                 # 좌우 이웃과 겹치는 비율
    overlap_y = 1 - step_y / CAM_H                 # 상하 이웃과 겹치는 비율

    # 여백: 장착 오차로 모서리를 흔들어도 벽 그림 밖으로 나가지 않게 하는 용도
    margin = int(max(CAM_W, CAM_H) * JITTER) + 40
    scene_w = margin * 2 + step_x * (COLS - 1) + CAM_W   # 벽 그림 = 여백 + (간격 × 2칸) + 카메라 한 대 + 여백
    scene_h = margin * 2 + step_y * (ROWS - 1) + CAM_H

    return {"distance_mm": distance_mm, "focal_px": focal_px, "mm_per_px": mm_per_px,
            "step_x": step_x, "step_y": step_y, "overlap_x": overlap_x, "overlap_y": overlap_y,
            "margin": margin, "scene_w": scene_w, "scene_h": scene_h}


def random_color(rng) -> tuple:
    return tuple(int(v) for v in rng.integers(20, 236, size=3))


def make_scene(geo: dict, rng: np.random.Generator) -> np.ndarray:
    """카메라들이 바라볼 '벽 그림'을 무작위 도형과 글자로 그린다.

    왜 이렇게 복잡하게 그리나?
        스티칭은 두 영상에서 "같은 지점"을 찾아야 하는데, 밋밋한 그림(하얀 벽, 하늘)에는
        찾을 만한 특징점이 없다. 모서리·글자·무늬가 많을수록 특징점이 잘 잡힌다.
        (실제 촬영에서도 무늬가 많은 대상을 찍어야 한다는 뜻이기도 하다.)
    """
    w, h = geo["scene_w"], geo["scene_h"]
    s = CAM_W / 800.0   # 도형 크기 배율: 해상도가 커져도 영상 안에서 비슷한 비율로 보이게

    # 배경: 위치에 따라 색이 서서히 변하는 그라데이션
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    scene = np.dstack([
        80 + 100 * xs / w,    # B 채널: 오른쪽으로 갈수록 밝아짐
        90 + 80 * ys / h,     # G 채널: 아래로 갈수록 밝아짐
        140 - 60 * xs / w,    # R 채널: 오른쪽으로 갈수록 어두워짐
    ]).astype(np.uint8)

    # 무작위 도형 600개 (사각형 / 원 / 선)
    for _ in range(600):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        size = int(rng.integers(10, 70) * s)
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.rectangle(scene, (x, y), (x + size, y + size // 2 + 5), random_color(rng), -1)
        elif kind == 1:
            cv2.circle(scene, (x, y), size // 2, random_color(rng), -1)
        else:
            x2 = x + int(rng.integers(-120, 120) * s)
            y2 = y + int(rng.integers(-120, 120) * s)
            cv2.line(scene, (x, y), (x2, y2), random_color(rng), int(rng.integers(1, 5) * s))

    # 무작위 글자 250개 — 글자는 모서리가 많아서 특징점이 특히 잘 잡힌다
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
    for _ in range(250):
        text = "".join(rng.choice(list(letters), size=int(rng.integers(2, 6))))
        x, y = int(rng.integers(0, w - 100)), int(rng.integers(30, h))
        cv2.putText(scene, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    float(rng.uniform(0.6, 1.8) * s), random_color(rng), int(2 * s), cv2.LINE_AA)
    return scene


def make_cards(geo: dict, rng: np.random.Generator) -> list[dict]:
    """벽 앞에 떠 있는 카드들을 만든다. 카드마다 그림(sprite)과 시차 계수를 가진다.

    시차 계수 k 는 "벽에 비해 얼마나 더 움직여 보이는가"이다.
        벽(거리 D)의 한 점은 이웃 카메라로 넘어가면 영상에서 step 픽셀만큼 옮겨 보인다.
        카드(거리 D−h)는 더 가까우므로 step × D/(D−h) 픽셀만큼 옮겨 보인다.
        둘의 차이 = step × (D/(D−h) − 1) = step × k        ← 이만큼이 "벽 기준으로 어긋나는 양"

        예) D=1200mm, h=30mm → k = 1200/1170 − 1 ≈ 0.026 → step이 725px이면 약 19px 어긋남
    """
    cards = []
    base_w, base_h = int(CAM_W * 0.16), int(CAM_H * 0.17)   # 카드 기본 크기 (픽셀)
    for n, (fx, fy, height_mm) in enumerate(CARDS):
        k = geo["distance_mm"] / (geo["distance_mm"] - height_mm) - 1
        # 가까운 물체는 크게 찍힌다: 배율 D/(D−h) = 1 + k
        w, h = int(base_w * (1 + k)), int(base_h * (1 + k))

        # 카드 그림: 밝은 바탕 + 테두리 + 글자와 작은 도형 (특징점이 잡히도록)
        sprite = np.full((h, w, 3), (235, 235, 225), np.uint8)
        cv2.rectangle(sprite, (0, 0), (w - 1, h - 1), (30, 30, 30), 6)
        cv2.putText(sprite, f"CARD {n + 1}", (14, int(h * 0.38)), cv2.FONT_HERSHEY_SIMPLEX,
                    w / 260, (20, 20, 160), 4, cv2.LINE_AA)
        cv2.putText(sprite, f"{height_mm:.0f} mm", (14, int(h * 0.78)), cv2.FONT_HERSHEY_SIMPLEX,
                    w / 300, (120, 60, 20), 3, cv2.LINE_AA)
        for _ in range(12):
            x, y = int(rng.integers(10, w - 30)), int(rng.integers(10, h - 30))
            cv2.circle(sprite, (x, y), int(rng.integers(4, 12)), random_color(rng), -1)

        cards.append({"sprite": sprite, "k": k, "height_mm": height_mm,
                      "x": int(geo["scene_w"] * fx), "y": int(geo["scene_h"] * fy)})   # 카드 좌상단 (가운데 카메라 기준)
    return cards


def scene_seen_from(scene: np.ndarray, cards: list[dict], geo: dict, row: int, col: int) -> np.ndarray:
    """카메라 (row, col) 위치에서 본 장면을 만든다: 벽 그림 위에 카드를 "그 카메라에서 보이는 위치"에 붙인다.

    가운데 카메라(1,1)를 기준으로, 오른쪽 카메라일수록 가까운 물체는 벽에 대해 왼쪽으로 밀려 보인다.
    (달리는 차에서 가까운 가로수가 먼 산보다 빨리 뒤로 지나가는 것과 같은 원리)
        카드의 이동량 = −(col − 가운데 열) × step_x × k     (세로도 마찬가지)
    """
    view = scene.copy()
    for card in cards:
        dx = -(col - COLS // 2) * geo["step_x"] * card["k"]
        dy = -(row - ROWS // 2) * geo["step_y"] * card["k"]
        x, y = int(round(card["x"] + dx)), int(round(card["y"] + dy))
        h, w = card["sprite"].shape[:2]
        view[y:y + h, x:x + w] = card["sprite"]
    return view


def make_cameras(geo: dict, rng: np.random.Generator) -> list[dict]:
    """9대 가상 카메라 각각의 '정답'을 만든다: 변환행렬(H)과 밝기 계수(gain).

    H (호모그래피, 3x3 행렬)
        "벽 그림 위의 점 (x, y)가 이 카메라 영상의 어느 픽셀 (u, v)에 찍히는가"를 나타낸다.
        평면(벽)을 찍는 경우 카메라가 어떻게 틀어져 있든 이 관계는 3x3 행렬 하나로 정확히 표현된다.
        만드는 방법: "벽 그림에서 이 카메라가 보는 사각형의 네 모서리"가
                     "카메라 영상의 네 모서리"로 가도록 하는 행렬을 OpenCV에 계산시킨다.
    """
    image_corners = np.float32([[0, 0], [CAM_W, 0], [CAM_W, CAM_H], [0, CAM_H]])   # 좌상, 우상, 우하, 좌하

    cameras = []
    for r in range(ROWS):
        for c in range(COLS):
            # 이 카메라가 벽 그림에서 보는 영역의 좌상단: 이웃보다 step 픽셀씩 옮겨진 위치
            x0 = geo["margin"] + c * geo["step_x"]
            y0 = geo["margin"] + r * geo["step_y"]
            scene_corners = np.float32([
                [x0, y0], [x0 + CAM_W, y0], [x0 + CAM_W, y0 + CAM_H], [x0, y0 + CAM_H],
            ])
            # 장착 오차: 네 모서리를 제각각 조금씩 흔든다.
            # 네 모서리가 따로 움직이므로 이동·회전·확대·기울어짐(원근)이 전부 조금씩 섞인다.
            # (초점거리가 긴 렌즈는 카메라가 0.5도만 틀어져도 영상이 수십 픽셀 움직인다.)
            jitter = rng.uniform(-JITTER, JITTER, size=(4, 2)) * [CAM_W, CAM_H]
            scene_corners = (scene_corners + jitter).astype(np.float32)

            H = cv2.getPerspectiveTransform(scene_corners, image_corners)

            # 밝기/색 차이: (전체 밝기 배율) × (채널별 색 배율) → B, G, R 각각의 배율 3개
            gain = rng.uniform(*GAIN_RANGE) * rng.uniform(*TINT_RANGE, size=3)

            cameras.append({"row": r, "col": c, "H_scene_to_cam": H, "gain_bgr": gain})
    return cameras


def render(view: np.ndarray, camera: dict, rng: np.random.Generator) -> np.ndarray:
    """장면을 가상 카메라 한 대로 '촬영'한다."""
    # warpPerspective: 행렬 H에 따라 그림을 변형해서 (CAM_W, CAM_H) 크기로 잘라낸다.
    image = cv2.warpPerspective(view, camera["H_scene_to_cam"], (CAM_W, CAM_H))
    image = image.astype(np.float32) * camera["gain_bgr"]       # 밝기/색 차이 적용
    # 비네팅: 렌즈는 가장자리로 갈수록 빛을 덜 받아 어둡게 찍힌다.
    #   밝기 배율 = 1 − VIGNETTE × (중심에서의 거리 ÷ 모서리까지의 거리)²      → 중심 1.0, 모서리 0.75
    # 이웃 카메라는 같은 곳을 "한쪽은 중심부로, 다른 쪽은 가장자리로" 찍으므로, 보정하지 않으면 겹친 곳의 밝기가 다르다.
    ys, xs = np.mgrid[0:CAM_H, 0:CAM_W].astype(np.float32)
    rho2 = ((xs - CAM_W / 2) ** 2 + (ys - CAM_H / 2) ** 2) / ((CAM_W / 2) ** 2 + (CAM_H / 2) ** 2)
    image *= (1 - VIGNETTE * rho2)[..., None]
    image += rng.normal(0, NOISE_SIGMA, size=image.shape)        # 센서 노이즈 추가
    return np.clip(image, 0, 255).astype(np.uint8)               # 0~255 범위로 정리


def draw_ball(scene: np.ndarray, t: float) -> np.ndarray:
    """동영상용: 벽 그림 위에 움직이는 공을 그린다. t는 0(시작)~1(끝).

    공이 왼쪽에서 오른쪽으로 물결치며 지나가므로 여러 카메라의 경계를 넘나든다.
    공은 벽에 붙어 있으므로(시차 없음) 스티칭이 잘 됐다면 경계에서 끊기거나 두 개로 보이지 않아야 한다.
    """
    h, w = scene.shape[:2]
    radius = int(CAM_W * 0.035)
    frame = scene.copy()
    x = int(w * (0.10 + 0.80 * t))
    y = int(h * (0.50 + 0.35 * np.sin(t * 2 * np.pi)))
    cv2.circle(frame, (x, y), radius, (40, 220, 255), -1)
    cv2.circle(frame, (x, y), radius, (0, 0, 0), 6)
    cv2.putText(frame, "BALL", (x - int(radius * 0.75), y + int(radius * 0.2)),
                cv2.FONT_HERSHEY_SIMPLEX, radius / 55, (0, 0, 0), 4)
    return frame


def main():
    global CAM_W, CAM_H, PIXEL_UM   # --size, --pixel-um 옵션으로 덮어쓸 전역 상수들
    parser = argparse.ArgumentParser(description="3x3 카메라 어레이 가짜 데이터 생성")
    parser.add_argument("--source", help="벽 그림으로 쓸 내 사진 경로 (없으면 자동 생성)")
    parser.add_argument("--out", default="data", help="출력 폴더")
    parser.add_argument("--seed", type=int, default=0, help="난수 시드 (같은 값이면 항상 같은 데이터)")
    parser.add_argument("--distance", type=float, default=DISTANCE_MM, help="카메라에서 벽까지 거리(mm)")
    parser.add_argument("--flat", action="store_true", help="카드 없이 벽만 (시차 없음)")
    parser.add_argument("--size", default=f"{CAM_W}x{CAM_H}",
                        help="카메라 해상도 '가로x세로' (작게 주면 빨리 돌려 볼 수 있다. 예: 1920x1200)")
    parser.add_argument("--pixel-um", type=float, default=PIXEL_UM, help="센서 픽셀 크기(마이크로미터)")
    parser.add_argument("--no-video", action="store_true", help="동영상은 만들지 않음 (빠름)")
    args = parser.parse_args()

    # 해상도와 픽셀 크기는 이 파일의 여러 함수가 전역 상수로 쓰고 있으므로, 옵션으로 받은 값을 전역에 덮어쓴다.
    CAM_W, CAM_H = (int(v) for v in args.size.lower().split("x"))
    PIXEL_UM = args.pixel_um

    rng = np.random.default_rng(args.seed)
    geo = rig_geometry(args.distance)

    print(f"촬영 거리 {args.distance:.0f} mm → 벽 위 1픽셀 = {geo['mm_per_px']:.3f} mm, "
          f"카메라 한 대가 보는 범위 = {CAM_W * geo['mm_per_px']:.0f} x {CAM_H * geo['mm_per_px']:.0f} mm")
    print(f"이웃 카메라와의 겹침: 좌우 {geo['overlap_x']:.0%}, 상하 {geo['overlap_y']:.0%}")
    if geo["overlap_x"] < 0.10 or geo["overlap_y"] < 0.10:
        raise SystemExit("겹침이 10% 미만이라 스티칭할 수 없는 거리입니다. --distance 를 더 크게 주세요.")

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "video").mkdir(parents=True, exist_ok=True)

    # 1) 벽 그림과 카드 준비
    if args.source:
        scene = cv2.imread(args.source)
        if scene is None:
            raise SystemExit(f"사진을 읽을 수 없습니다: {args.source}")
        scene = cv2.resize(scene, (geo["scene_w"], geo["scene_h"]))
    else:
        scene = make_scene(geo, rng)
    # --flat 이어도 카드는 일단 만들고 버린다. 카드를 만들 때 난수를 쓰는데, 그 단계를 건너뛰면 그 뒤에 만드는
    # 카메라 9대의 장착 오차·밝기가 달라져서 "같은 리그로 물체만 치운 장면"이 되지 않기 때문이다.
    # (평면 세트로 캘리브레이션하고 물체 세트에 적용하는 시험을 하려면 두 세트의 리그가 같아야 한다.)
    cards = make_cards(geo, rng)
    if args.flat:
        cards = []
    cv2.imwrite(str(out / "scene.png"), scene)
    # 채점용 정답 그림: "가운데 카메라 자리에 아주 넓게 찍는 카메라 한 대가 있었다면 보였을 장면".
    # 스티칭의 목표가 바로 이 그림이므로, 알고리즘별 결과를 이것과 비교하면 점수를 매길 수 있다.
    # (카드는 가운데 카메라에서 본 위치에 놓인다. 다른 카메라들은 카드를 조금씩 밀린 위치에서 본다.)
    cv2.imwrite(str(out / "scene_center.png"), scene_seen_from(scene, cards, geo, ROWS // 2, COLS // 2))
    for card in cards:
        shift = geo["step_x"] * card["k"]
        print(f"카드(높이 {card['height_mm']:.0f} mm): 이웃 카메라 사이에서 벽 대비 약 {shift:.0f}px 어긋나 보임")

    # 2) 카메라 9대의 정답(H, gain) 만들기
    cameras = make_cameras(geo, rng)

    # 3) 정지 영상 9장 — 카메라마다 "그 위치에서 본 장면"을 만들어 촬영한다
    for cam in cameras:
        view = scene_seen_from(scene, cards, geo, cam["row"], cam["col"])
        cv2.imwrite(str(out / "images" / f"cam_{cam['row']}_{cam['col']}.png"), render(view, cam, rng))

    # 4) 동영상 9개 — 프레임마다 공 위치만 바뀐 장면을 9대가 "동시에" 찍는다.
    #    (모든 카메라가 같은 t의 장면을 찍으므로 완벽하게 동기화된 상황이다.)
    if not args.no_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writers = [
            cv2.VideoWriter(str(out / "video" / f"cam_{cam['row']}_{cam['col']}.mp4"),
                            fourcc, VIDEO_FPS, (CAM_W, CAM_H))
            for cam in cameras
        ]
        for n in range(VIDEO_FRAMES):
            frame_scene = draw_ball(scene, n / (VIDEO_FRAMES - 1))
            for cam, writer in zip(cameras, writers):
                view = scene_seen_from(frame_scene, cards, geo, cam["row"], cam["col"])
                writer.write(render(view, cam, rng))
        for writer in writers:
            writer.release()

    # 5) 정답 저장 (스티칭 코드는 이 파일을 쓰지 않는다. 채점용.)
    truth = {
        "rig": {"vignette": VIGNETTE, "focal_mm": FOCAL_MM, "pixel_um": PIXEL_UM, "pitch_mm": [PITCH_X_MM, PITCH_Y_MM],
                "distance_mm": args.distance, "overlap": [geo["overlap_x"], geo["overlap_y"]]},
        "scene_size": [geo["scene_w"], geo["scene_h"]],
        "step_px": [geo["step_x"], geo["step_y"]],   # 이웃 카메라 사이에 벽 그림이 옮겨지는 양 (픽셀)
        # 카드: 벽 그림 좌표에서의 위치·크기(가운데 카메라 기준)와 시차 계수 k
        "cards": [{"x": card["x"], "y": card["y"], "w": card["sprite"].shape[1], "h": card["sprite"].shape[0],
                   "k": card["k"], "height_mm": card["height_mm"]} for card in cards],
        "cameras": [
            {"row": cam["row"], "col": cam["col"],
             "H_scene_to_cam": cam["H_scene_to_cam"].tolist(),
             "gain_bgr": cam["gain_bgr"].tolist()}
            for cam in cameras
        ],
    }
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(f"벽 그림 {geo['scene_w']}x{geo['scene_h']}, 카메라 {CAM_W}x{CAM_H} x {ROWS * COLS}대 → {out.resolve()}")


if __name__ == "__main__":
    main()
