"""
make_depth_data.py — 깊이 추정(과제 1-2)을 시험할 가짜 데이터 만들기: "정답 깊이"를 아는 3차원 장면을 여러 카메라로 찍은 것처럼 그린다

═══════════════════════════════════════════════════════════════════════════
 왜 필요한가
═══════════════════════════════════════════════════════════════════════════

 깊이 추정은 "영상의 각 픽셀이 카메라에서 몇 mm 떨어져 있는가"를 구하는 일이다.
 실제 촬영본에는 정답이 없어서(줄자로 몇 군데 잴 수는 있지만 픽셀마다는 아니다) 알고리즘이 얼마나 맞는지 숫자로 말하기 어렵다.
 여기서는 우리가 직접 3차원 장면을 정의하고 카메라별 영상을 그리므로, 픽셀마다 정답 깊이를 함께 저장할 수 있다.
 그러면 "카메라 2대일 때 오차 몇 mm, 4대일 때 몇 mm" 를 정확히 잴 수 있다.

 스티칭용 가짜 데이터(make_test_data.py)와의 차이:
   - 그쪽은 "벽 + 벽과 나란한 카드"뿐이라 평면 변환(호모그래피)으로 그렸다.
   - 여기는 비스듬한 판, 공(곡면), 서로 가리는 물체가 있어서 픽셀마다 광선을 쏘아 그린다(ray casting).

═══════════════════════════════════════════════════════════════════════════
 좌표계와 카메라 모델
═══════════════════════════════════════════════════════════════════════════

 세계 좌표 (단위 mm):  X = 오른쪽,  Y = 아래,  Z = 카메라가 바라보는 앞쪽.   리그(카메라들이 달린 판)는 Z = 0 평면.
 카메라 k:
     위치 C_k = (열 번호 × 가로 간격, 행 번호 × 세로 간격, 0) 을 리그 중심이 원점이 되게 옮긴 것
     방향 R_k = 세계 좌표 → 카메라 좌표로 바꾸는 회전. 모두 앞(+Z)을 보지만 장착 오차로 0.x도씩 틀어져 있다
     내부 행렬 K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]      f = 초점거리(픽셀) = 렌즈 초점거리 ÷ 픽셀 크기
 세계의 점 X 가 카메라 k 의 어느 픽셀에 찍히는가:
     카메라 좌표  Xc = R_k (X − C_k)          ← Xc 의 z 성분이 바로 "깊이"
     픽셀         (u, v) = (f·Xc.x / Xc.z + cx,  f·Xc.y / Xc.z + cy)

 그리기는 이것을 거꾸로 한다. 픽셀 (u, v) 에서 출발하는 광선 X(t) = C_k + t · R_kᵀ K⁻¹ (u, v, 1)ᵀ 을 쏘아
 가장 먼저 부딪히는 물체의 색을 그 픽셀에 칠한다. K⁻¹(u, v, 1) 의 z 성분이 1 이므로 t 가 곧 그 픽셀의 깊이(mm)다.

═══════════════════════════════════════════════════════════════════════════
 장면 (기준 거리 D = --distance, 기본 1100mm. 모든 치수가 D 에 비례한다)
═══════════════════════════════════════════════════════════════════════════

   벽           : 깊이 1.18·D 의 큰 평면. 무늬가 있고, 한쪽에 "세로 줄무늬"(반복 무늬) 구역이 있다
   비스듬한 판   : 세로축으로 35도 돌려 세운 판 → 깊이가 연속으로 변한다
   상자 앞면 3개 : 깊이 0.90·D, 1.00·D, 1.08·D 의 리그와 나란한 판 → 깊이가 계단처럼 변한다
   공           : 곡면
   흰 카드       : 무늬가 전혀 없는 판 → 깊이를 구할 근거가 없는 곳의 예

 반복 무늬 구역을 넣은 이유: 줄무늬는 옆으로 한 주기만큼 밀어도 똑같아 보여서, 카메라 2대로는 깊이를 여러 값으로 착각한다.
 간격이 서로 다른 카메라가 여러 대면 "모든 간격에서 동시에 맞는" 깊이는 하나뿐이라 착각이 풀린다.
 이것이 여러 대(multi-baseline) 스테레오의 고전적인 장점이다 (Okutomi & Kanade, 1993).

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    python make_depth_data.py                                   # 실제 리그와 같은 3x3, 간격 105mm → data_depth/rig3x3
    python make_depth_data.py --layout 1x4 --distance 2200 --out data_depth/row4
                                                                # 4대를 한 줄로 (간격 105mm면 2m 이상 떨어져야 서로 겹친다)
    python make_depth_data.py --layout 1x4 --pitch 35,35 --out data_depth/row4_35mm   # 간격을 좁힌 4대

 출력 (<out> 폴더):
    images/cam_행_열.png     카메라별 영상
    depth/cam_행_열.npy      카메라별 정답 깊이 [h, w] float32, 단위 mm (광선이 아무것에도 닿지 않은 픽셀은 0)
    labels/cam_행_열.png     픽셀마다 보이는 물체의 번호 (ground_truth.json 의 objects 순서 + 1). 물체별로 채점할 때 쓴다
    rig.json                카메라 보정값 (내부 행렬 K, 왜곡 계수, 회전 R, 위치 C). 실제 카메라에서는 체커보드로 구하는 값이다
    ground_truth.json       장면에 놓은 물체들의 이름과 거리
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import stitch as S   # save_image (한글 경로에서도 저장되는 함수) 를 빌려 쓴다

# ───────────────────────── 실제 리그의 제원 (make_test_data.py 와 같은 값) ─────────────────────────
CAM_W, CAM_H = 1536, 1024    # 기본 영상 크기: 실제 카메라(3072x2048)를 2x2 비닝으로 받은 크기. --size 로 변경
FOCAL_MM = 25.0              # 렌즈 초점거리
PIXEL_UM = 2.4               # 센서 픽셀 크기 (원본 해상도 기준). 영상을 절반으로 줄이면 픽셀이 두 배 커진 것과 같다
SENSOR_W_MM = 3072 * PIXEL_UM / 1000   # 센서의 가로 길이 7.37mm. 영상 크기를 바꿔도 "보는 범위"는 이 값으로 고정된다
PITCH_MM = (105.0, 105.0)    # 이웃 카메라 간격 (가로, 세로). 사용자가 자로 잰 값
DISTANCE_MM = 1100.0         # 기준 촬영 거리

# ───────────────────────── 실제 카메라의 불완전함 흉내 ─────────────────────────
TILT_DEG = 0.3               # 장착 오차: 카메라마다 세 축으로 ±0.3도씩 무작위로 틀어진다
GAIN_RANGE = (0.9, 1.1)      # 카메라별 밝기 배율
NOISE_SIGMA = 2.0            # 센서 노이즈의 표준편차 (0~255 기준)
SUPERSAMPLE = 2              # 픽셀 하나를 2x2 개의 광선으로 그려 평균한다 (계단 현상 방지)
TEXTURE_MM = 0.2             # 무늬 그림의 해상도: 1픽셀 = 0.2mm


def make_texture(width_mm: float, height_mm: float, rng: np.random.Generator, kind: str = "busy") -> np.ndarray:
    """물체 표면에 입힐 무늬 그림을 만든다. 크기는 mm 로 주고, 그림 1픽셀이 TEXTURE_MM 이다.

    kind:
      "busy"    색 바탕 위에 도형·선·글자를 잔뜩 (깊이를 구하기 좋은 면)
      "stripes" 세로 줄무늬 (반복 무늬: 2대로는 착각하기 쉬운 면)
      "blank"   무늬 없는 흰 면 (깊이를 구할 근거가 없는 면)
    """
    w, h = int(round(width_mm / TEXTURE_MM)), int(round(height_mm / TEXTURE_MM))
    if kind == "blank":
        return np.full((h, w, 3), 235, np.uint8)
    if kind == "stripes":
        # 주기 6mm 의 세로 줄무늬. 가로로 6mm 밀면 똑같아 보인다 (세로로는 아무리 밀어도 똑같다)
        period = int(round(6.0 / TEXTURE_MM))
        column = ((np.arange(w) // (period // 2)) % 2 * 150 + 60).astype(np.uint8)
        return np.repeat(np.tile(column, (h, 1))[..., None], 3, axis=2)

    # "busy": 부드러운 색 바탕 + 무작위 도형
    base = rng.integers(60, 200, 3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    image = np.empty((h, w, 3), np.float32)
    for ch in range(3):   # 채널마다 완만한 기울기를 줘서 바탕도 완전히 밋밋하지는 않게
        image[..., ch] = base[ch] + 30 * np.sin(xx / w * rng.uniform(2, 6) + ch) + 30 * np.cos(yy / h * rng.uniform(2, 6))
    # 잔결: 실제 물체의 표면(종이의 결, 인쇄 망점, 천)은 가까이서 보면 완전히 고르지 않다. 0.6mm 크기의 옅은 얼룩(±5 정도)을 깐다.
    # 이것이 없으면 도형 사이의 빈 바탕은 "무늬 없는 면"이 되어 어떤 방법으로도 깊이를 구할 수 없다.
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3.0)
    image += (grain / grain.std() * 5.0)[..., None]
    image = np.clip(image, 0, 255).astype(np.uint8)
    count = int(w * h / 2500)   # 도형의 개수는 넓이에 비례 (대략 10mm x 10mm 마다 하나. 글씨가 빽빽한 인쇄물 정도의 촘촘함)
    for _ in range(count):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        size = int(rng.integers(8, 50))
        shape = rng.integers(0, 4)
        if shape == 0:
            cv2.rectangle(image, (x, y), (x + size, y + int(size * rng.uniform(0.4, 1.2))), color, -1)
        elif shape == 1:
            cv2.circle(image, (x, y), size // 2, color, -1, cv2.LINE_AA)
        elif shape == 2:
            cv2.line(image, (x, y), (x + int(rng.integers(-150, 150)), y + int(rng.integers(-150, 150))), color,
                     int(rng.integers(2, 6)), cv2.LINE_AA)
        else:
            text = "".join(chr(int(c)) for c in rng.choice(np.r_[48:58, 65:91], 4))   # 숫자·대문자 4글자
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.5, 1.8), color, int(rng.integers(1, 4)), cv2.LINE_AA)
    return image


def rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """세 축의 회전 각도(도) → 3x3 회전 행렬. cv2.Rodrigues 는 "회전축 방향 × 각도" 벡터를 행렬로 바꾼다."""
    rx, _ = cv2.Rodrigues(np.array([np.radians(rx_deg), 0, 0]))
    ry, _ = cv2.Rodrigues(np.array([0, np.radians(ry_deg), 0]))
    rz, _ = cv2.Rodrigues(np.array([0, 0, np.radians(rz_deg)]))
    return rz @ ry @ rx


def make_scene(distance: float, rng: np.random.Generator) -> list[dict]:
    """장면의 물체 목록을 만든다. 모든 치수는 기준 거리 distance 에 비례한다 (멀리서 찍으면 물체도 그만큼 크게).

    판(plane) 하나는 다음으로 정의한다:
        corner : 판의 왼쪽 위 모서리의 세계 좌표
        ex, ey : 판 위에서 오른쪽/아래쪽을 가리키는 단위 벡터 (서로 수직)
        size   : (가로, 세로) mm
        texture: 표면 무늬 그림
    공(sphere)은 center(중심), radius(반지름), texture.
    """
    s = distance / 1100.0   # 배율: 기준 거리 1100mm 일 때 1
    scene = []

    def plane(name, center, size, kind, yaw_deg=0.0):
        """center 를 중심으로 하는 판. yaw_deg 만큼 세로축(Y) 둘레로 돌린다 (0이면 리그와 나란하다)."""
        R = rotation(0, yaw_deg, 0)
        ex, ey = R @ np.array([1.0, 0, 0]), R @ np.array([0, 1.0, 0])
        size = (size[0] * s, size[1] * s)
        center = np.array(center, np.float64) * s
        corner = center - ex * size[0] / 2 - ey * size[1] / 2
        scene.append({"type": "plane", "name": name, "corner": corner, "ex": ex, "ey": ey, "size": size,
                      "depth_mm": float(center[2]), "yaw_deg": yaw_deg, "kind": kind,
                      "texture": make_texture(size[0] / s, size[1] / s, rng, kind)})   # 무늬는 배율과 무관하게 같은 그림

    # 벽: 3x3 리그 전체가 보는 범위보다 넉넉히 크게. 무늬 그림은 "배율 전" 크기로 만들고 그릴 때 늘린다.
    plane("wall", (0, 0, 1300), (1200, 900), "busy")
    plane("stripes", (-120, -80, 1298), (130, 90), "stripes")       # 벽 바로 앞(2mm)에 붙인 줄무늬 구역
    plane("slanted", (120, -70, 1150), (150, 110), "busy", yaw_deg=35)   # 비스듬한 판: 깊이 약 1107~1193mm
    plane("box_near", (-110, 60, 990), (110, 80), "busy")
    plane("box_mid", (20, 75, 1100), (100, 75), "busy")
    plane("box_far", (150, 70, 1190), (100, 75), "busy")
    plane("blank", (10, -85, 1200), (70, 50), "blank")
    scene.append({"type": "sphere", "name": "ball", "center": np.array([-30.0, -15.0, 1120.0]) * s, "radius": 38.0 * s,
                  "depth_mm": float((1120.0 - 38.0) * s), "kind": "busy", "texture": make_texture(240, 120, rng, "busy")})
    return scene


def make_rig(layout: tuple[int, int], pitch: tuple[float, float], size: tuple[int, int], rng: np.random.Generator) -> list[dict]:
    """카메라 배치를 만든다. layout = (행 수, 열 수), pitch = (가로 간격, 세로 간격) mm, size = (영상 가로, 세로) 픽셀."""
    rows, cols = layout
    width, height = size
    focal = FOCAL_MM / SENSOR_W_MM * width            # 초점거리(픽셀): 영상 가로가 센서 가로(7.37mm)에 해당한다
    K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    cameras = []
    for row in range(rows):
        for col in range(cols):
            center = np.array([(col - (cols - 1) / 2) * pitch[0], (row - (rows - 1) / 2) * pitch[1], 0.0])
            tilt = rng.uniform(-TILT_DEG, TILT_DEG, 3)     # 장착 오차
            cameras.append({"name": f"cam_{row}_{col}", "row": row, "col": col, "K": K.copy(), "R": rotation(*tilt), "C": center,
                            "gain": float(rng.uniform(*GAIN_RANGE))})
    return cameras


def cast_rays(camera: dict, scene: list[dict], size: tuple[int, int], supersample: int = 1):
    """카메라의 모든 픽셀에서 광선을 쏘아 색과 깊이를 구한다.

    반환: (색 [h·s, w·s, 3] float32,  깊이 [h·s, w·s] float32 mm (아무것도 안 닿으면 0),
           물체 번호 [h·s, w·s] uint8 (장면 목록에서의 순서 + 1, 아무것도 안 닿으면 0))   s = supersample
    """
    width, height = size[0] * supersample, size[1] * supersample
    # 픽셀 좌표. supersample=2 이면 픽셀 하나 안에 2x2 개의 표본점을 고르게 놓는다: (i + 0.5)/2 − 0.5
    u = (np.arange(width, dtype=np.float64) + 0.5) / supersample - 0.5
    v = (np.arange(height, dtype=np.float64) + 0.5) / supersample - 0.5
    uu, vv = np.meshgrid(u, v)
    K, R, C = camera["K"], camera["R"], camera["C"]
    # 카메라 좌표의 광선 방향 (z 성분 = 1) → 세계 좌표의 방향 = Rᵀ · 방향
    rays_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1)
    rays = rays_cam @ R          # (Rᵀ · d) 를 행벡터 꼴로 쓰면 d · R

    color = np.zeros((height, width, 3), np.float32)
    depth = np.full((height, width), np.inf, np.float64)   # 지금까지 찾은 가장 가까운 물체까지의 깊이
    label = np.zeros((height, width), np.uint8)            # 그 픽셀에 보이는 물체의 번호 (채점할 때 물체별로 나눠 보려고)
    for number, item in enumerate(scene, start=1):
        if item["type"] == "plane":
            normal = np.cross(item["ex"], item["ey"])
            denom = rays @ normal
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((item["corner"] - C) @ normal) / denom          # 광선이 판의 평면에 닿는 t (= 깊이)
            hit = C + rays * t[..., None]
            a = (hit - item["corner"]) @ item["ex"]                  # 판 위에서의 가로 위치 (mm)
            b = (hit - item["corner"]) @ item["ey"]                  # 세로 위치 (mm)
            inside = (t > 0) & (a >= 0) & (a <= item["size"][0]) & (b >= 0) & (b <= item["size"][1])
            tex_h, tex_w = item["texture"].shape[:2]
            map_x, map_y = a / item["size"][0] * tex_w - 0.5, b / item["size"][1] * tex_h - 0.5
        else:   # 공: |C + t·d − center|² = r² 를 t 에 대해 푼다 (2차 방정식)
            oc = C - item["center"]
            qa = (rays * rays).sum(-1)
            qb = 2 * (rays @ oc)
            qc = oc @ oc - item["radius"] ** 2
            disc = qb * qb - 4 * qa * qc
            with np.errstate(invalid="ignore"):
                t = (-qb - np.sqrt(disc)) / (2 * qa)                 # 두 해 중 가까운 쪽 (공의 앞면)
            inside = (disc > 0) & (t > 0)
            hit = C + rays * np.nan_to_num(t)[..., None]
            n = (hit - item["center"]) / item["radius"]              # 표면의 바깥 방향 → 경도·위도로 무늬 좌표를 정한다
            tex_h, tex_w = item["texture"].shape[:2]
            map_x = (np.arctan2(n[..., 0], -n[..., 2]) / np.pi * 0.5 + 0.5) * tex_w
            map_y = (np.arcsin(np.clip(n[..., 1], -1, 1)) / np.pi + 0.5) * tex_h
        closer = inside & (t < depth)                                # 이 물체가 지금까지의 것보다 앞에 있는 픽셀
        if not closer.any():
            continue
        # 광선이 판과 나란해서 답이 없는 픽셀은 좌표가 NaN 이다. 어차피 쓰지 않는 픽셀이지만 remap 에 NaN 을 넘기지 않도록 0으로 바꾼다
        map_x, map_y = np.nan_to_num(map_x), np.nan_to_num(map_y)
        sampled = cv2.remap(item["texture"], map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        color[closer] = sampled[closer]
        depth[closer] = t[closer]
        label[closer] = number
    depth[~np.isfinite(depth)] = 0
    return color, depth.astype(np.float32), label


def render(camera: dict, scene: list[dict], size: tuple[int, int], rng: np.random.Generator):
    """카메라 한 대의 영상과 정답 깊이를 만든다."""
    color, _, _ = cast_rays(camera, scene, size, SUPERSAMPLE)
    color = cv2.resize(color, size, interpolation=cv2.INTER_AREA)      # 2x2 표본의 평균 → 계단 현상이 줄어든다
    _, depth, label = cast_rays(camera, scene, size, 1)                # 깊이는 픽셀 중심의 값 그대로 (평균하면 경계에서 틀린 값이 된다)
    color = color * camera["gain"] + rng.normal(0, NOISE_SIGMA, color.shape)
    return np.clip(color, 0, 255).astype(np.uint8), depth, label


def main():
    parser = argparse.ArgumentParser(description="깊이 추정용 가짜 데이터 생성 (정답 깊이 포함)")
    parser.add_argument("--out", default="data_depth/rig3x3", help="출력 폴더")
    parser.add_argument("--layout", default="3x3", help="카메라 배치 '행x열' (예: 1x2, 1x4, 3x3)")
    parser.add_argument("--pitch", default=f"{PITCH_MM[0]:g},{PITCH_MM[1]:g}", help="이웃 카메라 간격 '가로,세로' mm")
    parser.add_argument("--distance", type=float, default=DISTANCE_MM, help="기준 촬영 거리 mm (장면 전체가 이 값에 비례)")
    parser.add_argument("--size", default=f"{CAM_W}x{CAM_H}", help="영상 크기 '가로x세로'")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    layout = tuple(int(n) for n in args.layout.lower().split("x"))
    pitch = tuple(float(n) for n in args.pitch.split(","))
    size = tuple(int(n) for n in args.size.lower().split("x"))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    scene = make_scene(args.distance, rng)
    cameras = make_rig(layout, pitch, size, rng)
    focal = cameras[0]["K"][0, 0]
    print(f"카메라 {layout[0]}x{layout[1]} = {len(cameras)}대, 간격 {pitch[0]:g} x {pitch[1]:g} mm, 영상 {size[0]}x{size[1]}, 초점거리 {focal:.0f}픽셀")
    print(f"기준 거리 {args.distance:g}mm 에서 이웃 카메라의 시차 {focal * pitch[0] / args.distance:.0f}픽셀, "
          f"시차 1픽셀 = 깊이 {args.distance ** 2 / (focal * pitch[0]):.2f}mm")
    for camera in cameras:
        image, depth, label = render(camera, scene, size, rng)
        S.save_image(out / "images" / f"{camera['name']}.png", image)
        np.save(out / "depth" / f"{camera['name']}.npy", depth)
        S.save_image(out / "labels" / f"{camera['name']}.png", label)
        seen = depth[depth > 0]
        print(f"   {camera['name']}: 깊이 {seen.min():.0f} ~ {seen.max():.0f} mm, 빈 픽셀 {100 * (depth == 0).mean():.1f}%")

    # 보정값(rig.json): 실제 카메라에서는 체커보드 촬영으로 구하는 값들. 여기서는 정답을 그대로 적는다.
    rig = {"image_size": list(size), "unit": "mm", "source": "simulation (ground truth)",
           "cameras": [{"name": c["name"], "row": c["row"], "col": c["col"], "K": c["K"].tolist(), "dist": [0, 0, 0, 0, 0],
                        "R": c["R"].tolist(), "C": c["C"].tolist()} for c in cameras]}
    (out / "rig.json").write_text(json.dumps(rig, indent=1), encoding="utf-8")
    truth = {"distance_mm": args.distance, "layout": list(layout), "pitch_mm": list(pitch),
             "objects": [{"name": o["name"], "type": o["type"], "kind": o["kind"], "depth_mm": o["depth_mm"],
                          "yaw_deg": o.get("yaw_deg", 0.0)} for o in scene]}
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"완료 → {out}")


if __name__ == "__main__":
    main()
