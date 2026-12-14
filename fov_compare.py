"""
fov_compare.py — 가운데 카메라 1대와 비교해 3x3 통합(스티칭) 영상의 시야가 얼마나 넓어졌는지 잰다

═══════════════════════════════════════════════════════════════════════════
 무엇을 재는가
═══════════════════════════════════════════════════════════════════════════

 스티칭 결과는 "가운데 카메라의 영상 좌표계"에 9대의 영상을 옮겨 붙인 그림이다 (stitch.py 참고).
 그래서 가운데 카메라의 영상은 그 좌표계에서 (0,0)~(가로,세로)의 직사각형이고,
 나머지 8대는 그 바깥으로 삐져나와 붙는다. 삐져나온 만큼이 "넓어진 시야"다.

        ┌──────────────────────────────┐
        │  3x3 통합 영상 (초록 테두리)   │
        │      ┌──────────────┐        │
        │      │ 가운데 카메라  │        │   ← 노란 테두리 = 가운데 카메라 1대가 보는 범위
        │      │   1대의 영상  │        │
        │      └──────────────┘        │
        └──────────────────────────────┘

 재는 값 세 가지

   (1) 배율 (단위 없음)
         가로 배율 = 통합 영상의 가로 픽셀 수 / 가운데 카메라의 가로 픽셀 수      (세로도 같은 방식)
         넓이 배율 = 가로 배율 x 세로 배율
       캘리브레이션 결과(호모그래피)만으로 정해지는 값이라 렌즈 제원이나 거리 가정이 들어가지 않는다.

   (2) 시야각 (도)
         가운데 카메라의 렌즈 자리에서 보았을 때, 그 범위의 왼쪽 끝과 오른쪽 끝이 이루는 각도.
             각도 = atan(오른쪽 끝까지의 픽셀 수 / f) − atan(왼쪽 끝까지의 픽셀 수 / f)
         f 는 픽셀 단위의 초점거리이고 렌즈 제원(25mm)과 픽셀 크기(2.4um)로 계산한다. 즉 "제원으로 계산한 값"이다.
         (이 카메라들은 체커보드 보정에서 초점거리가 ±4% 안에서만 정해졌으므로 각도에도 그만큼의 불확실함이 있다.
          배율 (1)에는 그 영향이 없다.)

   (3) 이론값과의 비교
         카메라 간격(mm)과 장면까지의 거리(m)를 알면 얇은 렌즈 공식으로 배율을 미리 계산할 수 있다 (predict 함수).
         재어 본 값이 이론값과 맞는지 보고, 거리가 멀어질 때 배율이 어떻게 줄어드는지 그래프로 그린다.

 "통합 영상의 범위"를 어떻게 정하는가
   9대의 영상을 합친 모양은 가장자리가 들쭉날쭉하다 (카메라마다 방향이 조금씩 다르기 때문).
   그래서 두 가지를 구한다.
     - 안쪽 직사각형 : 합쳐진 모양 "안에" 들어가는 가장 큰 직사각형. 빈 곳 없이 잘라 쓸 수 있는 범위다.
                       그림과 표의 대표값은 이것이다 (과장되지 않는 쪽).
     - 바깥 직사각형 : 합쳐진 모양을 "감싸는" 가장 작은 직사각형. 귀퉁이가 비어 있어도 포함한다.

═══════════════════════════════════════════════════════════════════════════
 왜 거리마다 값이 달라지는가 (이 리그의 구조)
═══════════════════════════════════════════════════════════════════════════

 이 리그는 9대가 같은 방향을 보고 나란히 놓여 있다 (광축이 평행). 그래서 통합 영상이 보는 범위는

        통합 영상의 폭 = 카메라 1대가 보는 폭 + 양 끝 카메라 사이의 거리(= 간격 x 2)

 이다. 카메라 1대가 보는 폭은 거리에 비례해서 커지는데, 더해지는 "간격 x 2"는 거리와 상관없이 그대로다.

        가로 배율 = 1 + (간격 x 2) / (카메라 1대가 보는 폭)

 그래서 가까울수록 배율이 크고, 멀어질수록 1배에 가까워진다.
   예) 간격 105mm, 25mm 렌즈:  1.1m 에서 약 1.66배,  4m 에서 약 1.18배  (가로 기준, predict 로 계산)

 카메라를 바깥쪽으로 조금씩 벌려 놓으면(부채꼴) 사정이 달라진다. 옆 카메라가 θ 도만큼 바깥을 보면
 그 카메라의 영상은 거리와 상관없이 θ 도만큼 옆으로 옮겨 붙으므로, 멀리서도 배율이 줄지 않는다.

        통합 범위의 한쪽 끝(거리 1 기준) = 간격 / 거리 + tan(θ + 카메라 1대의 반 시야각)
        가로 배율                        = 위 값 / tan(카메라 1대의 반 시야각)

 대신 벌린 만큼 이웃끼리 겹치는 부분이 줄어든다. 게다가 카메라 간격 때문에 생기는 어긋남(간격 / 거리)이 여기에 더해지므로
 "가까운 거리일수록 겹침이 더 작다". 즉 벌린 배치에는 쓸 수 있는 가장 가까운 거리가 있다 (predict --fan-deg 로 확인).
 벌린 각도는 손으로 잴 수 없으므로 영상에서 어림한다: 줄자로 잰 거리와 카메라 간격을 알면
        θ = atan(옆 카메라 영상이 옮겨진 픽셀 수 / f − 간격 / 거리)
 한 거리에서 어림한 θ 로 다른 거리의 배율을 예측해 보고 재어 본 값과 비교하면, 맞춰 넣은 값이 아닌 비교가 된다.

═══════════════════════════════════════════════════════════════════════════
 실행 방법
═══════════════════════════════════════════════════════════════════════════

   # 정지 세트 한 벌(cam_행_열.* 9장)에서 재기. -c 를 주지 않으면 그 세트로 캘리브레이션부터 한다
   python fov_compare.py measure data/real/setC3_plane_blackbg_profile2 --name C3 --pitch-mm 105 --distance-m 1.10

   # 거리별로 잰 결과들을 모아 표와 그래프로
   python fov_compare.py summary output/fov/*/fov.json --pitch-mm 105

   # 촬영 전에 이론값만 미리 보기
   python fov_compare.py predict --pitch-mm 105 --distances 0.8,1.1,2,3,4,6
   python fov_compare.py predict --pitch-mm 105 --fan-deg 9,5      # 옆으로 9도, 위아래로 5도씩 벌렸을 때

 measure 의 출력 (output/fov/<이름>/)
   fov.jpg       : 통합 영상 위에 가운데 카메라의 범위(노랑)와 통합 영상의 범위(초록), 시야각과 배율을 표시한 그림
   fov_pair.jpg  : 같은 축척으로 나란히 놓은 "가운데 카메라 1대 | 3x3 통합"
   fov.json      : 잰 숫자 전부
   calibration.json : -c 를 주지 않았을 때 새로 만든 캘리브레이션

 영상(동영상, 실시간 화면)에 표시하려면
   fov = measure_fov(calibration, ...) 로 한 번 재 두고, 프레임마다 draw_fov(화면, fov, 원점, 축척) 을 부른다.
   fast_stitch.py --fov 가 그렇게 쓰고 있다.

 그림 안의 글자가 영어인 이유: OpenCV 의 글자 그리기(cv2.putText)가 한글과 도(°) 기호를 지원하지 않는다.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

import stitch as S

# ───────────────────────── 카메라·렌즈 제원 ─────────────────────────
FOCAL_MM = 25.0                 # 렌즈 초점거리 (렌즈에 적힌 값)
PIXEL_UM = 2.4                  # 센서 픽셀 한 칸의 크기 (MV-CE060-10UC 제원 값. 장비에서 읽은 값은 아니다)
SENSOR_PX = (3072, 2048)        # 센서의 픽셀 수 (가로, 세로)
SENSOR_MM = (SENSOR_PX[0] * PIXEL_UM / 1000, SENSOR_PX[1] * PIXEL_UM / 1000)   # 센서의 크기 7.37 x 4.92 mm

# ───────────────────────── 계산 설정 ─────────────────────────
MASK_CELLS = 800                # 덮인 영역을 잴 때 쓰는 격자의 긴 변 칸 수 (한 칸 = 전체의 1/800 → 배율 오차 약 0.3% 이하)
MIN_OVERLAP = 0.2               # 이웃 카메라가 이 비율만큼은 겹쳐야 특징점으로 맞출 수 있다고 본다 (이론 곡선을 그리기 시작하는 거리)

# ───────────────────────── 그림 색 (OpenCV 는 B, G, R 순서) ─────────────────────────
YELLOW = (0, 220, 255)          # 가운데 카메라 1대의 범위
GREEN = (80, 230, 80)           # 3x3 통합 영상의 범위
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ═══════════════════════════════════════════════════════════════════════════
#  이론값: 얇은 렌즈 공식
# ═══════════════════════════════════════════════════════════════════════════

def focal_pixels(image_width: int, distance_mm: float | None = None) -> float:
    """픽셀 단위의 초점거리 f.  (영상에서 "몇 픽셀 떨어진 점이 몇 도 방향인가"를 정하는 값: 각도 = atan(픽셀 / f))

    image_width : 지금 다루는 영상의 가로 픽셀 수. 절반 크기로 줄인 사본(1536)이면 픽셀 한 칸이 두 배로 커진 셈이므로
                  그만큼 f 도 절반이 된다.
    distance_mm : 초점을 맞춘 거리. 가까운 곳에 초점을 맞추면 렌즈가 센서에서 조금 더 멀어진다 (얇은 렌즈 공식
                      1/거리 + 1/렌즈-센서 거리 = 1/초점거리
                  ). 1.1m 에서는 25mm → 25.6mm 로 2%쯤 달라진다. 거리를 모르면 25mm 그대로 쓴다.
    """
    pixel_mm = PIXEL_UM / 1000 * SENSOR_PX[0] / image_width
    lens_to_sensor = FOCAL_MM if distance_mm is None else FOCAL_MM * distance_mm / (distance_mm - FOCAL_MM)
    return lens_to_sensor / pixel_mm


def predict(distance_mm: float, pitch_mm: tuple[float, float], fan_deg: tuple[float, float] = (0.0, 0.0)) -> dict:
    """거리, 카메라 간격, 벌린 각도로 "얼마나 넓어질지"를 미리 계산한다 (간격과 각도가 고른 3x3 배열이라고 가정).

    fan_deg : 이웃 카메라 사이에 벌어진 각도 (가로, 세로). (0, 0) 이면 광축이 나란한 배열이다.

    기호 (가로 방향 기준, 세로도 같다. 길이는 모두 "거리 1 만큼 떨어진 평면에서의 길이"로 적는다 = 각도의 tan)
        t    = tan(카메라 1대의 반 시야각) = 센서 가로 / (2 x 렌즈-센서 거리)
        끝   = 간격 / 거리 + tan(θ + 반 시야각)        ← 맨 끝 카메라가 보는 범위의 바깥쪽 끝
        배율 = 끝 / t
        이웃끼리 겹침 = (t − 간격 / 거리 − tan(θ − 반 시야각)) / (2t)
                        가운데 카메라의 오른쪽 끝(t)에서 옆 카메라의 왼쪽 끝을 뺀 길이를 1대의 폭(2t)으로 나눈 값.
                        0 이하이면 영상 사이가 비어서 붙일 수 없다. 세로는 센서가 더 짧아서(4.92mm) 먼저 모자란다.

    θ = 0 이면 "통합 영상의 폭 = 1대의 폭 + 간격 x 2", "겹침 = 1 − 간격 / 1대의 폭" 과 같은 식이 된다.
    """
    lens_to_sensor = FOCAL_MM * distance_mm / (distance_mm - FOCAL_MM)             # 얇은 렌즈 공식 (focal_pixels 참고)
    reach = ((S.GRID_COLS - 1) / 2, (S.GRID_ROWS - 1) / 2)                         # 가운데에서 맨 끝 카메라까지 몇 칸인가 (3x3 이면 1칸)
    center_mm, stitched_mm, center_deg, stitched_deg, gains, overlaps = [], [], [], [], [], []
    for sensor, pitch, fan, steps in zip(SENSOR_MM, pitch_mm, fan_deg, reach):
        half = sensor / (2 * lens_to_sensor)                                       # t
        theta = math.radians(fan)
        edge = steps * pitch / distance_mm + math.tan(steps * theta + math.atan(half))
        center_mm.append(round(2 * half * distance_mm, 1))
        stitched_mm.append(round(2 * edge * distance_mm, 1))
        center_deg.append(math.degrees(2 * math.atan(half)))
        stitched_deg.append(math.degrees(2 * math.atan(edge)))
        gains.append(edge / half)
        overlaps.append((half - pitch / distance_mm - math.tan(theta - math.atan(half))) / (2 * half))
    return {"distance_m": distance_mm / 1000, "pitch_mm": list(pitch_mm), "fan_deg": list(fan_deg),
            "center_mm": center_mm, "stitched_mm": stitched_mm, "center_deg": center_deg, "stitched_deg": stitched_deg,
            "gain_width": gains[0], "gain_height": gains[1], "gain_area": gains[0] * gains[1], "overlap": overlaps}


def nearest_distance(pitch_mm: tuple[float, float], fan_deg: tuple[float, float] = (0.0, 0.0),
                     overlap: float = MIN_OVERLAP) -> float | None:
    """이웃 카메라가 가로·세로 모두 overlap 비율 이상 겹치는 가장 가까운 거리(mm). 어느 거리에서도 안 되면 None.

    겹침은 멀수록 커지므로(간격 / 거리 가 줄어든다) 가까운 쪽부터 1cm 씩 늘려 가며 처음 만족하는 거리를 찾는다.
    벌린 각도가 너무 크면 아무리 멀어도 겹침이 모자라서 None 이 된다.
    """
    for distance in np.arange(300.0, 20000.0, 10.0):
        if min(predict(float(distance), pitch_mm, fan_deg)["overlap"]) >= overlap:
            return float(distance)
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  측정: 캘리브레이션 결과에서 범위를 구한다
# ═══════════════════════════════════════════════════════════════════════════

def camera_outlines(calibration: dict) -> list[np.ndarray]:
    """카메라마다 "영상의 네 모서리가 가운데 카메라 좌표계의 어디로 가는가" ([4, 2] 배열 9개).

    호모그래피 H_k 가 바로 그 변환이다 (카메라 k의 픽셀 → 가운데 카메라의 픽셀). 가운데 카메라는 제자리다.
    """
    width, height = calibration["image_size"]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    return [np.asarray(S.apply_homography(np.array(H), corners), np.float64) for H in calibration["homographies"]]


def coverage(outlines: list[np.ndarray]):
    """9개의 사각형이 덮는 영역을 성긴 격자 위에 칠한다.

    반환: (칸마다 "몇 대의 카메라가 덮는가" [행, 열],  격자의 왼쪽 위 모서리가 가운데 좌표계에서 어디인가 (x, y),  한 칸의 크기(픽셀))

    사각형들을 합친 모양을 식으로 다루기는 번거롭다. 그래서 전체를 MASK_CELLS 칸짜리 모눈종이로 나누고
    칸의 중심이 사각형 안에 있으면 칠하는 방식으로 넓이와 모양을 구한다. 칸이 충분히 작으면 오차는 무시할 만하다.
    """
    points = np.concatenate(outlines)
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    cell = max(x1 - x0, y1 - y0) / MASK_CELLS
    cols, rows = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
    count = np.zeros((rows, cols), np.uint8)
    for outline in outlines:
        one = np.zeros((rows, cols), np.uint8)
        # 격자 좌표로 바꾼다. cv2.fillPoly 는 "칸의 중심이 정수 좌표"라고 보므로 반 칸을 빼 준다
        # (칸 i 는 i ~ i+1 구간을 차지하고 그 중심은 i + 0.5 다).
        cv2.fillPoly(one, [np.round((outline - [x0, y0]) / cell - 0.5).astype(np.int32)], 1)
        count += one
    return count, (float(x0), float(y0)), float(cell)


def largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """참/거짓 격자에서 "참인 칸만으로 이루어진" 가장 넓은 직사각형을 찾는다. 반환: (열 시작, 행 시작, 열 끝, 행 끝), 끝은 포함하지 않음.

    방법 (막대그래프에서 가장 큰 직사각형 찾기를 행마다 반복하는, 잘 알려진 풀이):
      - 행을 위에서 아래로 내려가며, 열마다 "이 칸에서 위로 참이 몇 칸 이어지는가"(높이)를 갱신한다.
        그러면 각 행에서 "이 행을 바닥으로 하는 직사각형"은 높이 막대그래프 안의 직사각형과 같다.
      - 막대그래프 안의 가장 큰 직사각형은 스택으로 한 번 훑어서 찾는다: 높이가 낮아지는 순간,
        그보다 높았던 막대들이 만들 수 있는 직사각형이 확정되므로 그때 넓이를 계산한다.
    """
    rows, cols = mask.shape
    heights = np.zeros(cols, np.int32)
    best_area, best = 0, (0, 0, 0, 0)
    for r in range(rows):
        heights = np.where(mask[r], heights + 1, 0)        # 참이면 위에서 이어진 높이 + 1, 거짓이면 끊김
        stack: list[tuple[int, int]] = []                  # (이 높이가 시작된 열, 높이) — 높이가 커지는 순서로 쌓인다
        for c in range(cols + 1):
            h = int(heights[c]) if c < cols else 0         # 맨 끝에 높이 0을 하나 더 두어 스택을 전부 비운다
            start = c
            while stack and stack[-1][1] >= h:
                start, top = stack.pop()                   # 여기서 끝나는 막대: start 열부터 c 열 직전까지, 높이 top
                if top * (c - start) > best_area:
                    best_area, best = top * (c - start), (start, r - top + 1, c, r + 1)
            stack.append((start, h))
    return best


def footprint_grid(calibration: dict):
    """카메라마다 영상의 한가운데가 가운데 좌표계에서 얼마나 옮겨지는지를 구하고, 거기에 가장 잘 맞는 "고른 격자"를 찾는다.

    리그가 완벽하다면(간격이 고르고 9대가 정확히 같은 방향) 옮겨진 양은

        옮겨진 양_k = (열 − 가운데 열) x u + (행 − 가운데 행) x v          u: 옆 카메라로 갈 때의 이동, v: 아래 카메라로 갈 때의 이동

    처럼 격자를 이룬다. 실제로는 카메라마다 방향이 조금씩 달라서 이 격자에서 벗어난다.
    벗어난 양(픽셀)을 각도로 바꾸면 "카메라들의 방향이 서로 얼마나 다른가"의 어림이 된다
    (카메라 자리가 1~2mm 어긋난 것도 섞여 들어가므로 순수한 방향 오차보다 조금 크게 나온다).

    반환: (옆으로 한 칸의 이동 픽셀 수, 아래로 한 칸의 이동 픽셀 수, 카메라별 벗어난 양 [9, 2])
    """
    width, height = calibration["image_size"]
    middle = np.float32([[width / 2, height / 2]])
    offsets = np.array([S.apply_homography(np.array(H), middle)[0] - middle[0] for H in calibration["homographies"]], np.float64)
    # 미지수: 상수항, u, v (x 성분과 y 성분 따로). 식 9개로 최소제곱법.
    design = np.array([[1.0, k % S.GRID_COLS - S.GRID_COLS // 2, k // S.GRID_COLS - S.GRID_ROWS // 2] for k in range(S.NUM_CAMS)])
    solution, *_ = np.linalg.lstsq(design, offsets, rcond=None)      # [3, 2]: 상수항 / u / v
    residual = offsets - design @ solution
    return float(np.linalg.norm(solution[1])), float(np.linalg.norm(solution[2])), residual


def measure_fov(calibration: dict, pitch_mm: tuple[float, float] | None = None, distance_m: float | None = None,
                fan_deg: tuple[float, float] | None = None) -> dict:
    """캘리브레이션 결과에서 "가운데 카메라 1대 대비 통합 영상의 범위"를 잰다.

    pitch_mm   : 이웃 카메라의 간격 (가로, 세로) mm. 자로 잰 값. 주면 거리를 어림하고 이론값과 비교한다.
    distance_m : 장면(기준 평면)까지의 거리 m. 줄자로 잰 값. 주지 않으면 간격과 영상에서 어림한다 (광축이 나란할 때만 맞는다).
    fan_deg    : 이웃 카메라 사이에 벌어진 각도 (가로, 세로). 이론값 계산에만 쓴다. 주지 않으면 나란한 배열(0, 0)로 계산한다.
                 간격과 줄자 거리를 둘 다 주면, 영상에서 어림한 벌림 각도를 결과의 "fan_deg_estimated" 에 적어 준다.

    거리를 어림하는 식: 옆 카메라로 한 칸 갈 때 영상이 b 픽셀 옮겨지고 실제 간격이 B mm 라면,
        배율 m = (b x 픽셀 크기) / B   이고   거리 = 초점거리 x (1 + 1/m)
    ※ 이렇게 어림한 거리로 이론값을 계산하면 재어 본 값과 거의 같게 나올 수밖에 없다 (같은 숫자에서 나왔으므로).
       이론과의 비교가 의미 있으려면 거리를 줄자로 따로 재야 한다. 그래서 결과에 거리의 출처를 적어 둔다.
    """
    width, height = calibration["image_size"]
    outlines = camera_outlines(calibration)
    count, (gx, gy), cell = coverage(outlines)
    covered = count > 0

    # 안쪽 직사각형: 가장자리 칸은 일부만 덮였을 수 있으므로 한 칸 깎아 내고 찾는다 (크게 나오지 않는 쪽으로)
    safe = cv2.erode(covered.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    c0, r0, c1, r1 = largest_rectangle(safe)
    rect = [gx + c0 * cell, gy + r0 * cell, gx + c1 * cell, gy + r1 * cell]            # 가운데 좌표계 (x0, y0, x1, y1)
    # 바깥 직사각형: 모서리 좌표에서 바로 구한다 (격자를 거치지 않으므로 정확)
    points = np.concatenate(outlines)
    bbox = [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]

    # 거리
    step_x, step_y, residual = footprint_grid(calibration)
    pixel_mm = PIXEL_UM / 1000 * SENSOR_PX[0] / width          # 이 영상에서 픽셀 한 칸의 크기 (줄인 사본이면 커진다)
    estimated = None
    if pitch_mm:
        estimated = [FOCAL_MM * (1 + pitch / (step * pixel_mm)) / 1000 for pitch, step in zip(pitch_mm, (step_x, step_y))]
    if distance_m:
        distance, source = distance_m, "tape"
    elif estimated:
        distance, source = float(np.mean(estimated)), "estimated"
    else:
        distance, source = None, None
    focal = focal_pixels(width, distance * 1000 if distance else None)
    # 벌어진 각도의 어림: 옆 카메라의 영상이 옮겨진 양(step) 중에서 카메라 간격 때문에 생기는 몫(간격 / 거리)을 빼면
    # 나머지는 카메라가 바깥을 보고 있어서 생긴 것이다. 나란한 배열이면 0에 가깝게 나온다.
    fan_estimated = None
    if pitch_mm and distance_m:
        fan_estimated = [math.degrees(math.atan(step / focal - pitch / (distance_m * 1000)))
                         for pitch, step in zip(pitch_mm, (step_x, step_y))]

    def degrees(x0, y0, x1, y1):   # 가운데 카메라의 렌즈 자리(영상 한가운데 방향이 정면)에서 본 각도
        cx, cy = width / 2, height / 2
        return [math.degrees(math.atan((x1 - cx) / focal) - math.atan((x0 - cx) / focal)),
                math.degrees(math.atan((y1 - cy) / focal) - math.atan((y0 - cy) / focal))]

    off = np.linalg.norm(residual, axis=1)                     # 카메라별: 고른 격자에서 벗어난 픽셀 수
    fov = {
        "image_size": [width, height],
        "focal_px": focal,
        "distance_m": distance, "distance_source": source, "distance_estimated_m": estimated,
        "pitch_mm": list(pitch_mm) if pitch_mm else None,
        "fan_deg": list(fan_deg) if fan_deg else None, "fan_deg_estimated": fan_estimated,
        "pitch_px": [step_x, step_y],                          # 옆/아래 카메라로 한 칸 갈 때 영상이 옮겨지는 픽셀 수
        "center": {"rect": [0, 0, width, height], "deg": degrees(0, 0, width, height)},
        "stitched": {"rect": rect, "deg": degrees(*rect), "bbox": bbox, "bbox_deg": degrees(*bbox),
                     "union_area_px": float(covered.sum() * cell * cell)},
        "gain": {"width": (rect[2] - rect[0]) / width, "height": (rect[3] - rect[1]) / height,
                 "bbox_width": (bbox[2] - bbox[0]) / width, "bbox_height": (bbox[3] - bbox[1]) / height,
                 "union_area": float(covered.sum() * cell * cell) / (width * height)},
        # 이웃끼리 겹치는 비율 (영상 크기 대비): 0 이하면 사이가 빈다
        "overlap": [1 - step_x / width, 1 - step_y / height],
        "pointing_deg": {"rms": math.degrees(math.atan(float(np.sqrt((off ** 2).mean())) / focal)),
                         "max": math.degrees(math.atan(float(off.max()) / focal))},
        "outlines": [o.round(1).tolist() for o in outlines],
    }
    fov["gain"]["area"] = fov["gain"]["width"] * fov["gain"]["height"]
    if pitch_mm and distance:
        fov["theory"] = predict(distance * 1000, pitch_mm, fan_deg or (0.0, 0.0))
    return fov


# ═══════════════════════════════════════════════════════════════════════════
#  그림에 표시하기
# ═══════════════════════════════════════════════════════════════════════════

def outlined_text(image: np.ndarray, text: str, origin: tuple[int, int], size: float, color):
    """어두운 반투명 바탕 위에 쓴 글자. 밝은 배경(흰 종이, 벽)에서도 노랑·초록 글자가 읽히게 하려는 것이다."""
    thick = max(1, int(round(size * 2)))
    (tw, th), base = cv2.getTextSize(text, FONT, size, thick)
    x, y = origin
    pad = int(round(th * 0.35))
    x0, y0 = max(0, x - pad), max(0, y - th - pad)
    x1, y1 = min(image.shape[1], x + tw + pad), min(image.shape[0], y + base + pad)
    if x1 > x0 and y1 > y0:
        image[y0:y1, x0:x1] = (image[y0:y1, x0:x1] * 0.3).astype(np.uint8)   # 바탕을 30% 밝기로 어둡게
    cv2.putText(image, text, origin, FONT, size, color, thick, cv2.LINE_AA)


def gain_text(fov: dict) -> str:
    gain = fov["gain"]
    return f"FOV vs center camera: width x{gain['width']:.2f}, height x{gain['height']:.2f}, area x{gain['area']:.2f}"


def draw_fov(image: np.ndarray, fov: dict, origin=(0.0, 0.0), scale: float = 1.0,
             banner: bool = True, label_center: bool = True, label_stitched: bool = True) -> np.ndarray:
    """통합 영상(또는 그것을 줄인 화면) 위에 두 범위의 테두리와 시야각을 그린다. image 를 직접 고치고 그대로 돌려준다.

    origin : image 의 (0, 0) 픽셀이 가운데 카메라 좌표계에서 어디인가. stitch.build_layout 의 layout["origin"] 이 그 값이다.
             (가운데 좌표계에서는 왼쪽·위쪽 카메라들이 음수 좌표에 있으므로 보통 음수다.)
    scale  : image 가 캔버스를 몇 배로 줄인 것인가 (FastStitcher 는 화면 폭 / 캔버스 폭).
    banner : 아래쪽에 배율 요약 한 줄을 넣는다 (그림 크기는 바꾸지 않고 반투명 띠 위에 쓴다 → 동영상에도 쓸 수 있다).

    프레임마다 불러도 될 만큼 가볍다 (사각형 2개와 글자 몇 줄).
    """
    def to_view(x, y):   # 가운데 좌표계 → 이 그림의 픽셀
        return int(round((x - origin[0]) * scale)), int(round((y - origin[1]) * scale))

    size = image.shape[1] / 1500                      # 글자 크기는 그림 폭에 비례
    thick = max(2, int(round(image.shape[1] / 500)))  # 테두리 굵기도
    pad = int(round(34 * size))
    width, height = fov["image_size"]
    sx0, sy0, sx1, sy1 = fov["stitched"]["rect"]

    cv2.rectangle(image, to_view(sx0, sy0), to_view(sx1, sy1), GREEN, thick, cv2.LINE_AA)
    cv2.rectangle(image, to_view(0, 0), to_view(width, height), YELLOW, thick, cv2.LINE_AA)
    if label_stitched:
        x, y = to_view(sx0, sy0)
        h, v = fov["stitched"]["deg"]
        outlined_text(image, f"3x3 stitched: {h:.1f} x {v:.1f} deg", (x + pad // 2, y + pad + thick), size, GREEN)
    if label_center:
        x, y = to_view(0, 0)
        h, v = fov["center"]["deg"]
        outlined_text(image, f"Center camera alone: {h:.1f} x {v:.1f} deg", (x + pad // 2, y + pad + thick), size, YELLOW)

    if banner:
        text = gain_text(fov)
        (tw, th), _ = cv2.getTextSize(text, FONT, size, max(1, int(round(size * 2))))
        fit = min(1.0, (image.shape[1] - 2 * pad) / max(tw, 1))            # 화면이 좁으면 글자를 줄여 한 줄에 넣는다
        band = int(round(th * fit * 2.4))
        strip = image[image.shape[0] - band:]
        strip[:] = (strip * 0.35).astype(np.uint8)                          # 반투명 검은 띠
        outlined_text(image, text, (pad, image.shape[0] - int(band * 0.3)), size * fit, (255, 255, 255))
    return image


def caption(image: np.ndarray, text: str) -> np.ndarray:
    """그림 위에 흰 띠를 붙이고 글자를 가운데에 쓴다 (다른 결과물 그림들과 같은 모양)."""
    size = image.shape[1] / 1400
    thick = max(1, int(round(size * 2)))
    (tw, th), _ = cv2.getTextSize(text, FONT, size, thick)
    size *= min(1.0, (image.shape[1] - 20) / max(tw, 1))                    # 길면 줄인다
    (tw, th), _ = cv2.getTextSize(text, FONT, size, thick)
    band = np.full((int(th * 2.4), image.shape[1], 3), 255, np.uint8)
    cv2.putText(band, text, ((image.shape[1] - tw) // 2, int(th * 1.7)), FONT, size, (0, 0, 0), thick, cv2.LINE_AA)
    return np.vstack([band, image])


def make_figures(frames: list[np.ndarray], layout: dict, panorama: np.ndarray, fov: dict, panel_width: int = 1500):
    """결과 그림 두 장을 만든다: (통합 영상에 표시한 그림, "가운데 카메라 1대 | 3x3 통합" 나란히)."""
    canvas_w, canvas_h = layout["canvas_size"]
    ox, oy = layout["origin"]

    # 그림에 담을 범위: 9대가 덮는 영역(바깥 직사각형)에 약간의 여백. 캔버스에는 시차 보정용 여유 공간이 사방에 있어서
    # 그대로 쓰면 검은 테두리가 넓게 남는다.
    bx0, by0, bx1, by1 = fov["stitched"]["bbox"]
    margin = 0.02 * (bx1 - bx0)
    x0, y0 = max(0, int(bx0 - margin - ox)), max(0, int(by0 - margin - oy))
    x1, y1 = min(canvas_w, int(bx1 + margin - ox) + 1), min(canvas_h, int(by1 + margin - oy) + 1)
    crop_origin = (ox + x0, oy + y0)                    # 잘라 낸 그림의 (0, 0)이 가운데 좌표계에서 어디인가
    scale = min(1.0, panel_width / (x1 - x0))

    def shrink(canvas):   # 잘라 내고 그림 크기로 줄인다
        part = canvas[y0:y1, x0:x1]
        return cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else part.copy()

    # 가운데 카메라 1대만 놓은 캔버스: 통합 영상과 "같은 자리, 같은 크기, 같은 밝기 보정"으로 놓아야 비교가 된다
    cam = layout["cameras"][S.CENTER]
    alone = S.warp_camera(frames[S.CENTER], cam, cv2.BORDER_REFLECT).astype(np.float32) * cam["flat"][..., None] * cam["gain"]
    canvas = np.full((canvas_h, canvas_w, 3), 30, np.uint8)                 # 어두운 회색 = 이 카메라로는 안 보이는 곳
    region = canvas[cam["y"]:cam["y"] + cam["h"], cam["x"]:cam["x"] + cam["w"]]
    inside = cam["weight"] > 0
    region[inside] = np.clip(alone, 0, 255).astype(np.uint8)[inside]

    left = draw_fov(shrink(canvas), fov, crop_origin, scale, banner=False, label_stitched=False)
    right = draw_fov(shrink(panorama), fov, crop_origin, scale, banner=False, label_center=False)
    ch, cv_ = fov["center"]["deg"]
    sh, sv = fov["stitched"]["deg"]
    gain = fov["gain"]
    left = caption(left, f"Center camera alone: {ch:.1f} x {cv_:.1f} deg")
    right = caption(right, f"3x3 stitched: {sh:.1f} x {sv:.1f} deg  (width x{gain['width']:.2f}, height x{gain['height']:.2f}, area x{gain['area']:.2f})")
    gap = np.full((left.shape[0], 16, 3), 255, np.uint8)
    pair = np.hstack([left, gap, right])

    # 한 장짜리 그림: 배율 요약은 그림 아래에 띠를 덧붙여 쓴다 (그림 안에 쓰면 초록 테두리의 아랫변을 가린다)
    single = draw_fov(shrink(panorama), fov, crop_origin, scale, banner=False)
    text = gain_text(fov) + (f"   (scene at {fov['distance_m']:.2f} m)" if fov["distance_m"] else "")
    size = single.shape[1] / 1500
    footer = np.full((int(round(64 * size)), single.shape[1], 3), 20, np.uint8)
    cv2.putText(footer, text, (int(round(20 * size)), int(round(42 * size))), FONT, size, (255, 255, 255),
                max(1, int(round(size * 2))), cv2.LINE_AA)
    return np.vstack([single, footer]), pair


# ═══════════════════════════════════════════════════════════════════════════
#  거리별 결과를 모아 표와 그래프로
# ═══════════════════════════════════════════════════════════════════════════

# 그래프 색: 색각 이상이 있어도 구분되는지 검사 도구로 확인한 세 가지 (파랑, 주황, 청록). BGR 순서.
SERIES = [("width", (224, 125, 37)), ("height", (48, 114, 244)), ("area", (148, 184, 0))]
INK, INK_SOFT, GRID, AXIS = (25, 25, 25), (102, 102, 102), (231, 231, 231), (194, 194, 194)


def draw_chart(records: list[dict], pitch_mm: tuple[float, float], fan_deg: tuple[float, float], path: Path):
    """가로축 = 장면까지의 거리, 세로축 = 가운데 카메라 대비 배율.  선 = 이론값, 점 = 재어 본 값.

    점의 모양: 속이 찬 점은 거리를 줄자로 잰 것, 속이 빈 점은 거리를 영상에서 어림한 것이다
    (어림한 거리의 점은 이론 곡선 위에 놓일 수밖에 없으므로 "이론과 맞는다"는 근거가 되지 못한다).
    """
    W, H = 1600, 1000
    left, right, top, bottom = 130, 60, 230, 120
    chart = np.full((H, W, 3), 255, np.uint8)

    # 이론 곡선을 어디서부터 그릴 것인가.
    #   touch : 이웃끼리 겹침이 0이 되는 거리. 이보다 가까우면 영상 사이가 비므로 배율 자체가 의미 없다.
    #   enough: 이웃끼리 MIN_OVERLAP 이상 겹치는 거리. 특징점으로 맞추려면 이 정도는 필요하다고 본 기준이다.
    # 보통은 enough 부터 그리되, 그보다 가까운 곳에서 잰 점이 있으면 그 점 아래까지는 선을 이어 준다(비교할 수 있게).
    touch = nearest_distance(pitch_mm, fan_deg, 0.0)
    enough = nearest_distance(pitch_mm, fan_deg)
    if touch is None:
        raise SystemExit(f"벌린 각도 {fan_deg} 에서는 어느 거리에서도 이웃 카메라의 영상이 겹치지 않습니다.")
    measured = [r["distance_m"] for r in records if r.get("distance_m")]
    candidates = ([enough / 1000] if enough else []) + [0.9 * d for d in measured]
    if not candidates:
        raise SystemExit(f"벌린 각도 {fan_deg} 에서는 이웃끼리 {MIN_OVERLAP:.0%} 이상 겹치는 거리가 없고, 잰 점도 없어 그릴 것이 없습니다.")
    begin = max(min(candidates), touch / 1000 * 1.02)      # 겹침이 0이 되는 거리보다는 조금 먼 곳부터
    far = max([6.0] + [d * 1.15 for d in measured])
    start = predict(begin * 1000, pitch_mm, fan_deg)
    top_value = math.ceil(max([start["gain_area"]] + [r["gain"]["area"] for r in records]) + 0.2)

    def px(distance, value):   # 자료 값 → 그림의 픽셀
        x = left + (distance - 0.0) / far * (W - left - right)
        y = H - bottom - (value - 1.0) / (top_value - 1.0) * (H - top - bottom)
        return int(round(x)), int(round(y))

    # 눈금선(옅게)과 눈금 글자
    for value in range(1, top_value + 1):
        x0, y = px(0, value)
        cv2.line(chart, (x0, y), (W - right, y), AXIS if value == 1 else GRID, 2 if value == 1 else 1, cv2.LINE_AA)
        cv2.putText(chart, f"x{value}", (x0 - 62, y + 8), FONT, 0.75, INK_SOFT, 2, cv2.LINE_AA)
    for meter in range(0, int(far) + 1):
        x, y0 = px(meter, 1.0)
        cv2.line(chart, (x, y0), (x, y0 + 8), AXIS, 2, cv2.LINE_AA)
        cv2.putText(chart, f"{meter}", (x - 8, y0 + 40), FONT, 0.75, INK_SOFT, 2, cv2.LINE_AA)
    cv2.putText(chart, "distance to the scene (m)", (left + (W - left - right) // 2 - 170, H - 30), FONT, 0.8, INK_SOFT, 2, cv2.LINE_AA)
    cv2.putText(chart, "FOV gain over the center camera, by distance", (left - 70, 52), FONT, 1.15, INK, 2, cv2.LINE_AA)
    layout_text = "parallel" if not any(fan_deg) else f"fanned out {fan_deg[0]:.1f} x {fan_deg[1]:.1f} deg per step"
    cv2.putText(chart, f"3x3 array ({layout_text}), camera pitch {pitch_mm[0]:g} x {pitch_mm[1]:g} mm, {FOCAL_MM:g} mm lens.  x1 = center camera alone",
                (left - 70, 96), FONT, 0.75, INK_SOFT, 2, cv2.LINE_AA)

    # 범례: 그림 위쪽에 두 줄 (곡선이 어디로 지나가든 겹치지 않는다). 첫 줄 = 색의 뜻, 둘째 줄 = 선과 점의 뜻.
    x = left - 70
    for name, color in SERIES:
        label = name + (" (width x height)" if name == "area" else "")
        cv2.line(chart, (x, 140), (x + 44, 140), color, 5, cv2.LINE_AA)
        cv2.putText(chart, label, (x + 56, 148), FONT, 0.7, INK, 2, cv2.LINE_AA)
        x += 56 + cv2.getTextSize(label, FONT, 0.7, 2)[0][0] + 50
    x = left - 70
    for kind, label in (("line", "line: thin-lens prediction"), ("dot", "dot: measured, distance by tape"),
                        ("ring", "ring: measured, distance estimated from pitch")):
        if kind == "line":
            cv2.line(chart, (x, 182), (x + 44, 182), INK_SOFT, 3, cv2.LINE_AA)
        else:
            cv2.circle(chart, (x + 22, 182), 10, INK_SOFT, -1, cv2.LINE_AA)
            if kind == "ring":
                cv2.circle(chart, (x + 22, 182), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(chart, label, (x + 56, 190), FONT, 0.7, INK, 2, cv2.LINE_AA)
        x += 56 + cv2.getTextSize(label, FONT, 0.7, 2)[0][0] + 50

    # 이론 곡선
    distances = np.linspace(begin, far, 400)
    theory = [predict(d * 1000, pitch_mm, fan_deg) for d in distances]
    labelled: list[int] = []                                    # 이미 이름을 적은 높이들 (글자끼리 겹치지 않게)
    for name, color in SERIES:
        line = np.array([px(d, t[f"gain_{name}"]) for d, t in zip(distances, theory)], np.int32)
        cv2.polylines(chart, [line], False, color, 3, cv2.LINE_AA)
        # 선의 왼쪽 끝에 이름을 직접 적는다 (글자는 색이 아니라 검정 계열로). 두 선이 붙어 있어 글자가 겹치면 적지 않는다:
        # 그때는 위의 범례가 구분해 준다.
        x, y = line[0]
        if all(abs(y - other) >= 30 for other in labelled):
            cv2.putText(chart, name, (x - 12 - cv2.getTextSize(name, FONT, 0.75, 2)[0][0], y + 8), FONT, 0.75, INK, 2, cv2.LINE_AA)
            labelled.append(int(y))

    # 재어 본 값
    for record in records:
        if not record.get("distance_m"):
            continue
        for name, color in SERIES:
            center = px(record["distance_m"], record["gain"][name])
            cv2.circle(chart, center, 13, (255, 255, 255), -1, cv2.LINE_AA)        # 흰 고리: 선과 겹쳐도 점이 구분된다
            cv2.circle(chart, center, 10, color, -1, cv2.LINE_AA)
            if record.get("distance_source") != "tape":
                cv2.circle(chart, center, 5, (255, 255, 255), -1, cv2.LINE_AA)     # 속이 빈 점 = 어림한 거리

    # 이 거리보다 가까우면 이웃끼리 충분히 겹치지 않는다는 표시
    if enough and enough / 1000 < far:
        x, y = px(enough / 1000, 1.0)
        note = f"closer than {enough / 1000:.2f} m: neighbours overlap < {MIN_OVERLAP:.0%}"
        cv2.line(chart, (x, y), (x, y + 8), INK_SOFT, 2, cv2.LINE_AA)
        note_x = max(left, min(x - 40, W - right - cv2.getTextSize(note, FONT, 0.6, 1)[0][0]))
        cv2.putText(chart, note, (note_x, y + 78), FONT, 0.6, INK_SOFT, 1, cv2.LINE_AA)
    S.save_image(path, chart)


def summary_table(records: list[dict]) -> str:
    """거리별 결과를 마크다운 표로. 그래프의 숫자를 그대로 읽을 수 있게 한다."""
    lines = ["| 세트 | 거리 (m) | 거리 출처 | 가운데 1대 | 3x3 통합 | 가로 | 세로 | 넓이 | 이론 (가로 / 세로 / 넓이) | 벌림 각도 어림 (가로 / 세로) | 방향 차이 RMS / 최대 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        gain, theory, fan = r["gain"], r.get("theory"), r.get("fan_deg_estimated")
        source = {"tape": "줄자", "estimated": "간격으로 어림"}.get(r.get("distance_source"), "-")
        lines.append(
            f"| {r['name']} | {r['distance_m']:.2f} | {source} "
            f"| {r['center']['deg'][0]:.1f}° x {r['center']['deg'][1]:.1f}° | {r['stitched']['deg'][0]:.1f}° x {r['stitched']['deg'][1]:.1f}° "
            f"| {gain['width']:.2f}배 | {gain['height']:.2f}배 | {gain['area']:.2f}배 "
            + (f"| {theory['gain_width']:.2f} / {theory['gain_height']:.2f} / {theory['gain_area']:.2f} " if theory else "| - ")
            + (f"| {fan[0]:.1f}° / {fan[1]:.1f}° " if fan else "| - ")
            + f"| {r['pointing_deg']['rms']:.2f}° / {r['pointing_deg']['max']:.2f}° |")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
#  명령줄
# ═══════════════════════════════════════════════════════════════════════════

def parse_pitch(text: str | None) -> tuple[float, float] | None:
    """"105" → (105, 105),  "105,104" → (가로 105, 세로 104)."""
    if not text:
        return None
    values = [float(v) for v in text.split(",")]
    return (values[0], values[-1])


def run_measure(args):
    frames = [S.read_first_frame(p) for p in S.find_camera_files(args.folder)]
    name = args.name or Path(args.folder).name
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)

    if args.calibration:
        calibration = S.load_calibration(args.calibration)
        S.check_frame_size(frames[0], calibration)
    else:
        print("[캘리브레이션] 이 세트의 9장으로 새로 맞춘다 (거리가 바뀌면 호모그래피도 달라지므로 거리마다 따로 해야 한다)")
        calibration, _ = S.run_calibration(frames, args.feature)
        (out / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")

    fov = measure_fov(calibration, parse_pitch(args.pitch_mm), args.distance_m, parse_pitch(args.fan_deg))
    fov["name"] = name
    fov["folder"] = str(args.folder)

    print("[합성] 표시할 통합 영상을 만든다")
    layout = S.build_layout(calibration, args.warp, frames=frames)
    panorama = S.stitch_frame(frames, layout, args.blend)
    single, pair = make_figures(frames, layout, panorama, fov)
    S.save_image(out / "fov.jpg", single)
    S.save_image(out / "fov_pair.jpg", pair)
    (out / "fov.json").write_text(json.dumps(fov, ensure_ascii=False, indent=1), encoding="utf-8")

    gain = fov["gain"]
    print(f"[결과] {name}")
    if fov["distance_m"]:
        how = "줄자" if fov["distance_source"] == "tape" else "카메라 간격과 영상에서 어림"
        print(f"   장면까지 거리      : {fov['distance_m']:.2f} m ({how})"
              + (f", 영상으로 어림한 값 가로 {fov['distance_estimated_m'][0]:.2f} / 세로 {fov['distance_estimated_m'][1]:.2f} m"
                 if fov["distance_estimated_m"] and fov["distance_source"] == "tape" else ""))
    print(f"   가운데 카메라 1대  : {fov['center']['deg'][0]:.1f}° x {fov['center']['deg'][1]:.1f}°")
    print(f"   3x3 통합 (안쪽)    : {fov['stitched']['deg'][0]:.1f}° x {fov['stitched']['deg'][1]:.1f}°"
          f"   → 가로 {gain['width']:.2f}배, 세로 {gain['height']:.2f}배, 넓이 {gain['area']:.2f}배")
    print(f"   3x3 통합 (바깥)    : {fov['stitched']['bbox_deg'][0]:.1f}° x {fov['stitched']['bbox_deg'][1]:.1f}°"
          f"   → 가로 {gain['bbox_width']:.2f}배, 세로 {gain['bbox_height']:.2f}배, 실제로 덮인 넓이 {gain['union_area']:.2f}배")
    if "theory" in fov:
        t = fov["theory"]
        assumed = f"벌림 {t['fan_deg'][0]:g}° x {t['fan_deg'][1]:g}°" if any(t["fan_deg"]) else "나란한 배열"
        print(f"   이론값 ({assumed}) : {t['stitched_deg'][0]:.1f}° x {t['stitched_deg'][1]:.1f}°"
              f"   → 가로 {t['gain_width']:.2f}배, 세로 {t['gain_height']:.2f}배, 넓이 {t['gain_area']:.2f}배")
    if fov["fan_deg_estimated"]:
        est = fov["fan_deg_estimated"]
        print(f"   벌어진 각도 (어림) : 이웃 사이 가로 {est[0]:.1f}°, 세로 {est[1]:.1f}°  (줄자 거리와 간격으로 계산. 나란하면 0°)")
        if max(abs(v) for v in est) > 0.5 and not fov["fan_deg"]:
            print("      ※ 카메라가 벌어져 있다. 위의 이론값은 나란한 배열 기준이라 맞지 않는다. --fan-deg 가로,세로 를 주면 그 각도로 계산한다.")
    print(f"   이웃끼리 겹침      : 가로 {fov['overlap'][0]:.0%}, 세로 {fov['overlap'][1]:.0%}")
    print(f"   카메라 방향 차이   : RMS {fov['pointing_deg']['rms']:.2f}°, 최대 {fov['pointing_deg']['max']:.2f}° (고른 격자에서 벗어난 양을 각도로 환산)")
    print(f"저장: {out / 'fov.jpg'}, {out / 'fov_pair.jpg'}, {out / 'fov.json'}")


def run_summary(args):
    pitch = parse_pitch(args.pitch_mm)
    records = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.results]
    records = sorted((r for r in records if r.get("distance_m")), key=lambda r: r["distance_m"])
    if not records:
        raise SystemExit("거리가 적힌 결과가 없습니다. measure 를 --pitch-mm 또는 --distance-m 과 함께 실행하세요.")
    pitch = pitch or tuple(records[0]["pitch_mm"] or ()) or None
    if not pitch:
        raise SystemExit("카메라 간격을 알아야 이론 곡선을 그릴 수 있습니다. --pitch-mm 을 주세요.")
    fan = parse_pitch(args.fan_deg) or (0.0, 0.0)
    out = Path(args.out)
    draw_chart(records, pitch, fan, out)
    table = summary_table(records)
    out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"저장: {out}, {out.with_suffix('.md')}")


def run_predict(args):
    pitch = parse_pitch(args.pitch_mm)
    fan = parse_pitch(args.fan_deg) or (0.0, 0.0)
    print(f"카메라 간격 {pitch[0]:g} x {pitch[1]:g} mm, 벌린 각도 {fan[0]:g}° x {fan[1]:g}°, 렌즈 {FOCAL_MM:g} mm, "
          f"센서 {SENSOR_MM[0]:.2f} x {SENSOR_MM[1]:.2f} mm")
    for need in (0.3, MIN_OVERLAP, 0.0):
        near = nearest_distance(pitch, fan, need)
        print(f"이웃끼리 {need:.0%} 이상 겹치는 가장 가까운 거리: " + (f"{near / 1000:.2f} m" if near else "없음 (각도가 너무 크다)"))
    print("| 거리 (m) | 1대가 보는 범위 (m) | 통합이 보는 범위 (m) | 1대 시야각 | 통합 시야각 | 가로 | 세로 | 넓이 | 이웃 겹침 (가로 / 세로) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for distance in [float(v) for v in args.distances.split(",")]:
        t = predict(distance * 1000, pitch, fan)
        print(f"| {distance:g} | {t['center_mm'][0] / 1000:.2f} x {t['center_mm'][1] / 1000:.2f} "
              f"| {t['stitched_mm'][0] / 1000:.2f} x {t['stitched_mm'][1] / 1000:.2f} "
              f"| {t['center_deg'][0]:.1f}° x {t['center_deg'][1]:.1f}° | {t['stitched_deg'][0]:.1f}° x {t['stitched_deg'][1]:.1f}° "
              f"| {t['gain_width']:.2f}배 | {t['gain_height']:.2f}배 | {t['gain_area']:.2f}배 "
              f"| {t['overlap'][0]:.0%} / {t['overlap'][1]:.0%} |")


def main():
    parser = argparse.ArgumentParser(description="가운데 카메라 1대 대비 3x3 통합 영상의 시야 비교")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("measure", help="정지 세트 한 벌에서 시야각과 배율을 재고 그림에 표시한다")
    p.add_argument("folder", help="cam_행_열.* 9장이 있는 폴더")
    p.add_argument("-c", "--calibration", help="이미 만든 calibration.json (주지 않으면 이 세트로 새로 만든다)")
    p.add_argument("--name", help="결과 폴더 이름 (기본: 세트 폴더 이름)")
    p.add_argument("--out", default="output/fov", help="결과를 둘 폴더")
    p.add_argument("--pitch-mm", help="이웃 카메라의 간격 mm. 가로·세로가 다르면 '105,104' 처럼")
    p.add_argument("--distance-m", type=float, help="장면(기준 평면)까지 줄자로 잰 거리 m")
    p.add_argument("--fan-deg", help="이웃 카메라 사이에 벌어진 각도 '가로,세로' (이론값 계산용. 주지 않으면 나란한 배열로 계산)")
    p.add_argument("--warp", default="homography", choices=["homography", "apap", "sweep"], help="표시할 통합 영상의 정렬 방식")
    p.add_argument("--blend", default="feather", choices=["feather", "seam", "none"])
    p.add_argument("--feature", default="sift", choices=["sift", "orb"])
    p.set_defaults(run=run_measure)

    p = sub.add_parser("summary", help="여러 거리의 fov.json 을 모아 표와 그래프로")
    p.add_argument("results", nargs="+", help="measure 가 만든 fov.json 들")
    p.add_argument("--pitch-mm", help="이론 곡선에 쓸 카메라 간격 (기본: 첫 결과에 적힌 값)")
    p.add_argument("--fan-deg", help="이론 곡선에 쓸 벌림 각도 '가로,세로' (기본: 나란한 배열)")
    p.add_argument("--out", default="output/figures/fov_gain_by_distance.png")
    p.set_defaults(run=run_summary)

    p = sub.add_parser("predict", help="거리별 이론값 표 (촬영 전에 미리 보기)")
    p.add_argument("--pitch-mm", default="105")
    p.add_argument("--fan-deg", help="이웃 카메라 사이에 벌어진 각도 '가로,세로' (기본: 나란한 배열)")
    p.add_argument("--distances", default="0.8,1.1,2,3,4,6", help="쉼표로 나눈 거리 m")
    p.set_defaults(run=run_predict)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
