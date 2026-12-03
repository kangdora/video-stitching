"""
depth.py — 카메라 2대의 영상으로 깊이 지도(depth map)를 구한다 (과제 1-2 의 항목 1: 1x2 카메라 뎁스 추정)

═══════════════════════════════════════════════════════════════════════════
 원리: 시차(disparity)에서 깊이로
═══════════════════════════════════════════════════════════════════════════

 나란히 놓인 두 카메라로 같은 물체를 찍으면, 물체는 두 영상에서 서로 다른 가로 위치에 찍힌다.
 그 위치 차이를 시차(disparity)라고 한다. 가까운 물체일수록 시차가 크다 (한쪽 눈씩 번갈아 감으면 가까운 손가락이 많이 움직이는 것과 같다).

        시차 d = x_왼쪽 − x_오른쪽 = f · B / Z            f = 초점거리(픽셀),  B = 두 카메라 사이 거리(기준선, mm),  Z = 깊이(mm)
        ⇒   깊이 Z = f · B / d

 우리 리그의 숫자 (렌즈 25mm, 픽셀 2.4µm, 간격 105mm, 영상을 절반 크기 1536x1024 로 쓸 때 f ≈ 5208픽셀):
        Z = 1.1m 이면 d ≈ 497픽셀.   거기서 시차가 1픽셀 달라지면 깊이는 약 2.2mm 달라진다 (ΔZ ≈ Z² / (f·B)).
        시차를 1/16 픽셀까지 구하므로 이론상 0.1~0.2mm 단위까지 구분된다. 실제 정확도는 보정과 매칭의 품질이 정한다.

═══════════════════════════════════════════════════════════════════════════
 처리 순서
═══════════════════════════════════════════════════════════════════════════

 ① 보정값 읽기 (rig.json)
      카메라마다 내부 행렬 K(초점거리, 중심), 렌즈 왜곡 계수, 방향 R, 위치 C.
      실제 카메라는 체커보드 촬영으로 구하고(depth_calibrate.py), 가짜 데이터는 make_depth_data.py 가 정답을 적어 둔다.

 ② 평행화 (rectification)
      실제 카메라 두 대는 완벽하게 나란하지 않다(0.x도씩 틀어져 있다). 그대로는 같은 물체가 두 영상에서 서로 다른 "높이"에 찍혀서
      짝을 찾으려면 2차원으로 뒤져야 한다. 두 영상을 "완벽히 나란한 가상의 카메라 두 대가 찍은 것처럼" 다시 그리면(회전만 보정),
      같은 물체는 반드시 같은 가로줄 위에 놓인다. 그러면 가로줄을 따라 1차원으로만 찾으면 된다.
      OpenCV 의 stereoRectify 가 그 회전(R1, R2)과 새 투영 행렬(P1, P2)을 계산해 준다.

 ③ 시차 찾기 (Semi-Global Block Matching, Hirschmüller 2008)
      왼쪽 영상의 픽셀마다 "오른쪽 영상에서 몇 픽셀 옆의 것과 가장 닮았는가"를 찾는다.
      픽셀 하나만 보면 닮은 곳이 너무 많으므로 주변 작은 블록을 통째로 비교하고,
      "이웃 픽셀끼리는 시차가 비슷해야 한다"는 조건을 여러 방향의 줄을 따라 반영한다 (SGM. 스티칭의 parallax_sweep.py 에서 쓴 것과 같은 생각).
      믿기 어려운 답은 버린다: 좌→우로 찾은 답과 우→좌로 찾은 답이 다른 곳(가려진 곳), 닮은 후보가 여럿인 곳(무늬 없는 면, 반복 무늬).

 ④ 깊이로 바꾸기
      Z = f·B/d 를 적용해 3차원 좌표를 얻고(reprojectImageTo3D), 평행화하기 전의 원래 카메라 영상 위로 되돌려 놓는다.
      결과: 기준(왼쪽) 카메라 영상의 픽셀마다 깊이(mm). 구하지 못한 픽셀은 0.

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    python make_depth_data.py                                        # 가짜 데이터 (정답 깊이 포함)
    python depth.py data_depth/rig3x3 --zmin 950 --zmax 1350         # 가운데(cam_1_1) + 오른쪽(cam_1_2) 으로 깊이 추정
    python depth.py data_depth/rig3x3 --cams 1_0,1_1 --zmin 950 --zmax 1350

    --zmin, --zmax : 장면의 깊이 범위(mm). 시차를 찾을 범위를 정한다. 넉넉하게 주되, 너무 넓으면 느려지고 착각이 늘어난다.

    실제 카메라 (보정은 depth_calibrate.py 로 먼저):
    python depth.py data/depth/S1/shot_00 --rig data/depth/K1/rig.json --scale 0.5 --zmin 900 --zmax 1400
    python depth.py data/depth/P1/shot_00 --rig data/depth/K1/rig.json --scale 0.5 --zmin 900 --zmax 1400 --plane   # 평평한 판: 정확도·잡음
 출력 (--out, 기본 output/depth):
    depth.npy          기준 카메라 영상의 픽셀별 깊이 [h, w] float32 mm (0 = 구하지 못함)
    depth_16bit.png    같은 깊이를 16비트 PNG 로 (단위 0.05mm). 다른 컴퓨터로 옮길 때 쓴다
    input.jpg          기준 카메라 영상 (깊이 지도와 픽셀이 일대일로 대응)
    depth_color.png    깊이를 색으로 칠한 그림 (가까울수록 붉은색)
    disparity.png      평행화한 영상에서의 시차 (밝을수록 가깝다)
    rectified_pair.jpg 평행화한 두 영상을 나란히 놓고 가로줄을 그은 것 (같은 물체가 같은 줄에 있는지 눈으로 확인)
    정답(depth/cam_*.npy)이 있으면 오차 통계도 출력한다.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import stitch as S

BLOCK = 9              # 비교할 블록의 한 변 (픽셀). 크면 노이즈에 강하지만 물체 경계가 뭉개진다.
                       # 가짜 데이터에서 5 → 9 로 키우자 크게 틀린 픽셀이 0.55% → 0.09% 로 줄었다 (깊이 정밀도는 그대로)
UNIQUENESS = 10        # 가장 닮은 후보가 2등보다 이 % 이상 더 닮아야 인정한다 (반복 무늬·무늬 없는 면 걸러내기)
LR_MAX_DIFF = 1        # 좌→우, 우→좌 결과가 이 픽셀보다 더 다르면 버린다 (가려진 곳 걸러내기)
SPECKLE_SIZE = 200     # 주변과 동떨어진 작은 조각(이 픽셀 수 이하)은 잡음으로 보고 버린다
SPECKLE_RANGE = 2      # "동떨어졌다"의 기준: 시차가 이 픽셀 이상 차이
TEXTURE_WINDOW = 9     # 무늬가 있는지 보는 창의 한 변 (픽셀)
TEXTURE_AREA = 1500    # 무늬 없는 구역이 이 픽셀 수보다 넓을 때만 버린다 (작은 구역은 주변의 무늬가 붙잡아 주므로 SGM 의 값을 믿는다)
TEXTURE_MIN = 0.8      # 창 안의 "가로 방향 밝기 변화"의 평균이 이보다 작으면 무늬 없는 면으로 보고 깊이를 버린다 (0~255 기준).
                       # 센서 노이즈만 있는 면에서 이 값은 약 0.7 이다 (노이즈 표준편차 2 기준). 그보다 조금 높게 잡았다.
                       # 실제 영상은 노이즈와 흐림 정도가 다르므로 촬영본을 보고 다시 정해야 한다


# ═══════════════════════════════════════════════════════════════════════════
#  보정값과 영상 읽기
# ═══════════════════════════════════════════════════════════════════════════

def load_rig(path) -> dict:
    """rig.json 을 읽어 행렬들을 numpy 배열로 바꾼다."""
    rig = json.loads(Path(path).read_text(encoding="utf-8"))
    for cam in rig["cameras"]:
        for key in ("K", "dist", "R", "C"):
            cam[key] = np.array(cam[key], np.float64)
    return rig


def find_camera(rig: dict, name: str) -> dict:
    """'1_2' 또는 'cam_1_2' 같은 이름으로 카메라를 찾는다."""
    wanted = name if name.startswith("cam_") else f"cam_{name}"
    for cam in rig["cameras"]:
        if cam["name"] == wanted:
            return cam
    raise SystemExit(f"rig.json 에 {wanted} 가 없습니다. 있는 카메라: {[c['name'] for c in rig['cameras']]}")


def read_image(folder, name: str) -> np.ndarray:
    """folder 또는 folder/images 에서 cam_행_열.(png|jpg|bmp) 를 읽는다. 한글 경로에서도 읽히도록 imdecode 를 쓴다."""
    for base in (Path(folder) / "images", Path(folder)):
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            path = base / f"{name}{ext}"
            if path.exists():
                return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    raise SystemExit(f"{folder} 에서 {name} 영상을 찾지 못했습니다.")


def scale_camera(cam: dict, image_size, new_size) -> dict:
    """영상을 줄여서 쓸 때 내부 행렬 K 도 그에 맞게 바꾼다 (보정은 원본 해상도로 하고 계산은 절반 크기로 하는 경우).

    픽셀의 "중심"을 기준으로 맞춘다: 원본 픽셀 u 의 중심 (u + 0.5) 가 줄인 그림에서는 (u + 0.5)·s 이므로  u' = (u + 0.5)·s − 0.5
    """
    sx, sy = new_size[0] / image_size[0], new_size[1] / image_size[1]
    if abs(sx - 1) < 1e-9 and abs(sy - 1) < 1e-9:
        return cam
    M = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])
    return {**cam, "K": M @ cam["K"]}


# ═══════════════════════════════════════════════════════════════════════════
#  ② 평행화
# ═══════════════════════════════════════════════════════════════════════════

def rectify_pair(left: dict, right: dict, size: tuple[int, int]) -> dict:
    """두 카메라를 "완벽히 나란한 가상의 카메라 두 대"로 바꾸는 변환을 구한다.

    left, right : 카메라 보정값 (K, dist, R, C). left 가 실제로 왼쪽(X 가 작은 쪽)에 있어야 한다.
    size        : 영상 크기 (가로, 세로)

    OpenCV 는 두 카메라의 관계를 "왼쪽 카메라 좌표의 점 X1 을 오른쪽 카메라 좌표로 옮기면 X2 = R·X1 + T" 로 받는다.
    우리 보정값(세계 좌표 기준의 방향 R_k 와 위치 C_k)으로 쓰면:
        X_세계 = R1ᵀ·X1 + C1        →   X2 = R2·(X_세계 − C2) = (R2·R1ᵀ)·X1 + R2·(C1 − C2)
    """
    R = right["R"] @ left["R"].T
    T = (right["R"] @ (left["C"] - right["C"])).reshape(3, 1)   # OpenCV 는 세로 벡터(3x1)를 요구한다
    # CALIB_ZERO_DISPARITY: 두 영상의 중심을 같은 좌표에 둔다.
    # alpha=-1: 확대·축소를 하지 않는다(초점거리가 원래 값 그대로). 평행화하며 영상이 돌아간 만큼 가장자리에 검은 테두리가 생기는데,
    #   그 테두리는 estimate_depth 에서 따로 가려낸다(seen_left, seen_right).
    #   전에는 alpha=0(테두리가 안 보이게 확대)을 썼는데, 실제 1x4 리그의 가운데 쌍에서 문제가 됐다:
    #   보정 결과 두 카메라가 앞뒤로 8mm 어긋나 있어서(간격 61mm 의 7.8도) 평행화가 영상을 그만큼 돌렸고,
    #   테두리를 없애려고 3배나 확대하는 바람에 장면의 가장자리 일부만 계산됐다(깊이를 구한 픽셀 0.3%).
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(left["K"], left["dist"], right["K"], right["dist"], size, R, T,
                                                flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
    # 평행화 지도: "새 영상의 픽셀 (x, y) 는 원래 영상의 어느 좌표에서 가져오는가" (왜곡 보정도 함께 들어간다)
    map_left = cv2.initUndistortRectifyMap(left["K"], left["dist"], R1, P1, size, cv2.CV_32FC1)
    map_right = cv2.initUndistortRectifyMap(right["K"], right["dist"], R2, P2, size, cv2.CV_32FC1)
    return {"R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q, "map_left": map_left, "map_right": map_right,
            "focal": float(P1[0, 0]),                       # 평행화한 카메라의 초점거리 (픽셀)
            "baseline": float(np.linalg.norm(T))}           # 기준선 길이 (mm)


# ═══════════════════════════════════════════════════════════════════════════
#  ③ 시차 찾기
# ═══════════════════════════════════════════════════════════════════════════

def find_disparity(rect_left: np.ndarray, rect_right: np.ndarray, focal: float, baseline: float,
                   zmin: float, zmax: float, seen_left: np.ndarray | None = None, seen_right: np.ndarray | None = None) -> np.ndarray:
    """평행화한 두 영상에서 시차 지도를 구한다. 반환: [h, w] float32 (픽셀). 구하지 못한 곳은 0.

    탐색 범위: 깊이가 zmin~zmax 라면 시차는 f·B/zmax ~ f·B/zmin 이다. 그 범위만 찾는다.
    (우리 리그는 시차가 수백 픽셀이라, 0 부터 찾으면 쓸데없이 느리고 엉뚱한 짝을 고를 여지만 커진다.)

    seen_left, seen_right: 평행화한 영상에서 "원래 영상의 내용이 있는 곳" [h, w] bool (평행화하며 생긴 검은 테두리가 아닌 곳).
    주면 테두리에서 나온 짝을 버린다.

    ── 간격이 넓은 쌍을 위한 처리 (오른쪽 영상을 미리 밀어 두기) ──
    OpenCV 의 SGBM 은 왼쪽 영상의 x 열에서 시차 d_min ~ d_min+count 를 "모두" 시험할 수 있을 때만 계산한다.
    즉 x < d_min + count 인 열은 통째로 버린다. 간격 60mm 쌍에서는 버리는 폭이 작지만,
    간격 180mm 쌍(1x4 의 양 끝)은 d_min ≈ 990, count ≈ 350 이라 가로 1536픽셀 중 왼쪽 1340열을 버린다.
    실제로 두 카메라가 함께 보는 폭은 약 490열인데 190열만 계산되는 셈이다.
    해결: 시차는 어차피 d_min 이상이므로 오른쪽 영상을 d_min 픽셀만큼 미리 오른쪽으로 밀어 둔다.
    그러면 찾을 시차는 0 ~ count 가 되고, 두 영상의 왼쪽에 count 열의 빈 여백을 붙이면 원래 영상의 모든 열이 계산 대상이 된다.
    마지막에 d_min 을 다시 더한다. (짝이 오른쪽 영상의 바깥에 놓이는 픽셀, 즉 오른쪽 카메라에 안 보이는 곳은 따로 버린다.)
    """
    d_min = int(np.floor(focal * baseline / zmax))
    d_max = int(np.ceil(focal * baseline / zmin))
    count = int(np.ceil((d_max - d_min + 1) / 16) * 16)     # OpenCV 의 조건: 탐색 개수는 16의 배수
    height, width = rect_left.shape[:2]
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=count, blockSize=BLOCK,
        P1=8 * 3 * BLOCK ** 2,        # 이웃과 시차가 1 다를 때의 벌점 (OpenCV 문서가 권하는 값. 3 = 색 채널 수)
        P2=32 * 3 * BLOCK ** 2,       # 이웃과 시차가 2 이상 다를 때의 벌점 (물체 경계에서 한 번 치르는 값)
        disp12MaxDiff=LR_MAX_DIFF, uniquenessRatio=UNIQUENESS,
        speckleWindowSize=SPECKLE_SIZE, speckleRange=SPECKLE_RANGE,
        preFilterCap=31,              # 비교 전에 밝기 기울기를 이 값으로 자른다 → 두 카메라의 밝기 차이에 덜 민감해진다
        mode=cv2.STEREO_SGBM_MODE_HH) # 여덟 방향을 모두 쓰는 정식 SGM (기본 모드는 다섯 방향만 쓴다. 느리지만 더 고르다)
    # 두 카메라의 밝기·색이 조금씩 다르다(노출, 조리개, 센서 편차). 오른쪽 영상의 채널별 평균을 왼쪽에 맞춰 둔다.
    gain = rect_left.reshape(-1, 3).mean(axis=0) / np.maximum(rect_right.reshape(-1, 3).mean(axis=0), 1e-6)
    rect_right = np.clip(rect_right * gain, 0, 255).astype(np.uint8)

    # 오른쪽 영상을 d_min 만큼 밀고(밀려 들어온 자리는 검정), 두 영상의 왼쪽에 count 열의 여백을 붙인다
    moved = np.zeros_like(rect_right)
    if d_min < width:
        moved[:, d_min:] = rect_right[:, :width - d_min]
    padded_left = cv2.copyMakeBorder(rect_left, 0, 0, count, 0, cv2.BORDER_CONSTANT, value=0)
    padded_right = cv2.copyMakeBorder(moved, 0, 0, count, 0, cv2.BORDER_CONSTANT, value=0)
    raw = matcher.compute(padded_left, padded_right)[:, count:]     # 정수형, (시차 − d_min) 의 16배 (1/16 픽셀 단위). 여백은 잘라 낸다
    found = raw >= 0                                                # 구하지 못한 픽셀은 −16 (= 시차 −1) 로 나온다
    disparity = np.where(found, raw.astype(np.float32) / 16.0 + d_min, 0).astype(np.float32)

    # 짝이 놓인 자리(오른쪽 영상의 x − d)가 영상 밖이거나 평행화의 검은 테두리면 측정이 아니다 → 버린다
    xs = np.arange(width, dtype=np.float32)[None, :]
    match_x = np.rint(xs - disparity).astype(np.int32)
    outside = found & (match_x < 0)
    if seen_right is not None:
        rows = np.arange(height)[:, None]
        outside |= found & ~seen_right[rows, np.clip(match_x, 0, width - 1)]
    if seen_left is not None:
        outside |= ~seen_left
    disparity[outside] = 0

    # 무늬가 없는 면은 어디와 비교해도 똑같이 닮아서 답을 정할 근거가 없다. SGM 은 그런 곳을 주변 값으로 메우는데,
    # 그 값은 측정이 아니라 추측이므로 버린다. 두 카메라가 좌우로 놓였으니 "가로 방향의 밝기 변화"가 있어야 짝을 찾을 수 있다.
    gray = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    change = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) / 8.0     # ÷8: 소벨 필터의 배율을 없애 "이웃 픽셀과의 밝기 차이" 단위로
    texture = cv2.blur(change, (TEXTURE_WINDOW, TEXTURE_WINDOW))
    # 다만 무늬 없는 구역이 작으면(단색 도형의 안쪽, 글자 사이의 여백) 바로 옆의 무늬가 값을 붙잡아 주므로 SGM 의 답이 대체로 맞는다.
    # 그래서 "넓게 이어진" 무늬 없는 구역만 버린다. 이어진 덩어리마다 넓이를 재서(connectedComponents) 기준보다 큰 것만 지운다.
    plain = (texture < TEXTURE_MIN).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(plain, connectivity=8)
    large = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= TEXTURE_AREA)
    large = large[large != 0]                                # 0번은 "무늬 있는 곳" 전체다
    disparity[np.isin(labels, large)] = 0
    return disparity


# ═══════════════════════════════════════════════════════════════════════════
#  ④ 깊이로 바꾸기
# ═══════════════════════════════════════════════════════════════════════════

def disparity_to_depth(disparity: np.ndarray, rect: dict, left: dict, size: tuple[int, int]):
    """시차 지도(평행화한 왼쪽 영상 기준)를 "원래 왼쪽 카메라 영상 기준의 깊이 지도"로 바꾼다.

    1. reprojectImageTo3D: 시차 → 평행화한 왼쪽 카메라 좌표의 3차원 점 (X, Y, Z).  Z = f·B/d
    2. 평행화는 카메라를 R1 만큼 "돌린" 것이므로, 원래 카메라 좌표로 되돌린다:  X_원래 = R1ᵀ · X_평행화
    3. 원래 영상의 픽셀 (u, v) 가 평행화한 영상의 어디에 해당하는지 계산해서 그 자리의 값을 가져온다.
       (광선의 방향만 돌리면 된다. 깊이와 무관하게 정해진다.)

    반환: (깊이 [h, w] float32 mm (0 = 없음),  평행화 영상 기준의 3차원 점 [h, w, 3])
    """
    points = cv2.reprojectImageTo3D(disparity, rect["Q"])            # [h, w, 3], 평행화한 왼쪽 카메라 좌표
    valid = disparity > 0
    points[~valid] = 0                                               # 시차가 없는 픽셀은 무한대로 나온다 → 0 으로 (뒤에서 걸러낸다)
    original = points @ rect["R1"]                                   # R1ᵀ · X 를 행벡터 꼴로: X · R1
    z_rect = np.where(valid, original[..., 2], 0).astype(np.float32) # 원래 카메라에서 본 깊이 (평행화 영상의 격자 위)

    # 원래 영상의 픽셀 → 평행화한 영상의 좌표:  undistortPoints 가 "왜곡 제거 → R1 회전 → P1 투영"을 한 번에 해 준다
    u, v = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    moved = cv2.undistortPoints(pixels, left["K"], left["dist"], R=rect["R1"], P=rect["P1"]).reshape(size[1], size[0], 2)
    # 깊이는 이웃끼리 섞으면 안 된다(물체 경계에서 앞뒤의 평균 = 아무것도 없는 허공의 값이 된다) → 가장 가까운 픽셀의 값을 그대로
    depth = cv2.remap(z_rect, moved[..., 0], moved[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return depth, points


def estimate_depth(left_image: np.ndarray, right_image: np.ndarray, left: dict, right: dict, zmin: float, zmax: float) -> dict:
    """②~④ 를 이어서 실행한다. left 가 기준 카메라다 (결과 깊이 지도는 left_image 와 픽셀이 일대일로 대응한다)."""
    size = (left_image.shape[1], left_image.shape[0])
    rect = rectify_pair(left, right, size)
    rect_left = cv2.remap(left_image, *rect["map_left"], cv2.INTER_LINEAR)
    rect_right = cv2.remap(right_image, *rect["map_right"], cv2.INTER_LINEAR)
    # 평행화한 영상에서 "원래 영상의 내용이 있는 곳": 온통 흰 그림을 똑같이 옮겨 보면 내용이 없는 테두리만 검게 남는다
    full = np.full((size[1], size[0]), 255, np.uint8)
    seen_left = cv2.remap(full, *rect["map_left"], cv2.INTER_NEAREST) > 0
    seen_right = cv2.remap(full, *rect["map_right"], cv2.INTER_NEAREST) > 0
    disparity = find_disparity(rect_left, rect_right, rect["focal"], rect["baseline"], zmin, zmax, seen_left, seen_right)
    depth, points = disparity_to_depth(disparity, rect, left, size)
    return {"depth": depth, "disparity": disparity, "points": points, "rect": rect,
            "rect_left": rect_left, "rect_right": rect_right}


def estimate_depth_from(ref_image: np.ndarray, other_image: np.ndarray, ref: dict, other: dict, zmin: float, zmax: float) -> dict:
    """기준 카메라(ref)의 영상 격자에 깊이 지도를 구한다. 짝 카메라(other)가 기준의 오른쪽에 있든 왼쪽에 있든 된다.

    왜 필요한가: 카메라 여러 대의 결과를 합치려면(depth_multi.py) 모든 쌍의 깊이 지도가 "같은 카메라의 같은 픽셀"에 놓여야 한다.
    1x4 에서 안쪽 카메라를 기준으로 삼으면 짝이 왼쪽에도 있고 오른쪽에도 있다.

    짝이 오른쪽에 있으면 estimate_depth 그대로다. 짝이 왼쪽에 있으면(= 기준이 오른쪽 카메라) 이렇게 한다:
      1. 평행화는 똑같이 한다 (왼쪽 = 짝, 오른쪽 = 기준).
      2. 시차 찾기(SGBM)는 "왼쪽 영상의 픽셀마다" 답을 내도록 만들어져 있다. 두 영상을 좌우로 뒤집으면 왼쪽·오른쪽의 역할이 바뀌므로,
         뒤집은 오른쪽 영상을 왼쪽 자리에, 뒤집은 왼쪽 영상을 오른쪽 자리에 넣으면 "오른쪽 영상의 픽셀마다"의 시차가 나온다.
         (오른쪽 영상의 x_r 에 보이는 점은 왼쪽 영상의 x_r + d 에 있다. 뒤집으면 W−1−x_r 과 W−1−x_r−d 가 되어 SGBM 이 기대하는 꼴이 된다.)
      3. 결과를 다시 뒤집고, 깊이 Z = f·B/d 를 평행화한 오른쪽 카메라 좌표의 점으로 만든 뒤 원래 기준 카메라의 방향으로 되돌린다.
    """
    size = (ref_image.shape[1], ref_image.shape[0])
    if (other["R"] @ (ref["C"] - other["C"]))[0] < 0:                 # 짝 카메라의 좌표에서 본 기준 카메라가 왼쪽(x < 0)에 있다
        return estimate_depth(ref_image, other_image, ref, other, zmin, zmax)

    rect = rectify_pair(other, ref, size)                             # 왼쪽 = 짝, 오른쪽 = 기준
    rect_left = cv2.remap(other_image, *rect["map_left"], cv2.INTER_LINEAR)
    rect_right = cv2.remap(ref_image, *rect["map_right"], cv2.INTER_LINEAR)
    full = np.full((size[1], size[0]), 255, np.uint8)
    seen_left = cv2.remap(full, *rect["map_left"], cv2.INTER_NEAREST) > 0
    seen_right = cv2.remap(full, *rect["map_right"], cv2.INTER_NEAREST) > 0

    def mirror(image):
        return np.ascontiguousarray(image[:, ::-1])                   # 좌우 뒤집기 (OpenCV 는 메모리가 이어진 배열을 요구한다)
    disparity = mirror(find_disparity(mirror(rect_right), mirror(rect_left), rect["focal"], rect["baseline"], zmin, zmax,
                                      mirror(seen_right), mirror(seen_left)))      # 평행화한 오른쪽(기준) 영상의 픽셀마다의 시차

    # 시차 → 평행화한 오른쪽 카메라 좌표의 3차원 점. 평행화한 카메라의 내부 행렬은 P2 의 앞 3x3 이다.
    focal, cx, cy = rect["P2"][0, 0], rect["P2"][0, 2], rect["P2"][1, 2]
    valid = disparity > 0
    z = np.where(valid, focal * rect["baseline"] / np.maximum(disparity, 1e-6), 0)
    xs, ys = np.meshgrid(np.arange(size[0], dtype=np.float64), np.arange(size[1], dtype=np.float64))
    points = np.dstack([(xs - cx) * z / focal, (ys - cy) * z / focal, z]).astype(np.float32)
    original = points @ rect["R2"].astype(np.float32)                 # 평행화가 돌린 만큼(R2) 되돌린다: R2ᵀ·X 를 행벡터 꼴로
    z_rect = np.where(valid, original[..., 2], 0).astype(np.float32)
    # 원래 기준 영상의 픽셀 → 평행화한 영상의 좌표 (disparity_to_depth 의 3번과 같은 일)
    u, v = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    moved = cv2.undistortPoints(pixels, ref["K"], ref["dist"], R=rect["R2"], P=rect["P2"][:, :3]).reshape(size[1], size[0], 2)
    depth = cv2.remap(z_rect, moved[..., 0], moved[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return {"depth": depth, "disparity": disparity, "points": points, "rect": rect, "rect_left": rect_left, "rect_right": rect_right}


# ═══════════════════════════════════════════════════════════════════════════
#  그림과 채점
# ═══════════════════════════════════════════════════════════════════════════

def colorize_depth(depth: np.ndarray, zmin: float, zmax: float) -> np.ndarray:
    """깊이를 색으로 칠한다: 가까울수록 붉은색, 멀수록 푸른색, 구하지 못한 곳은 검정.

    깊이 자체가 아니라 1/깊이(= 시차에 비례)를 색에 대응시킨다. 가까운 쪽의 변화가 더 잘 보이고, 측정 정밀도도 1/깊이에서 고르기 때문이다.
    """
    inverse = np.where(depth > 0, 1.0 / np.maximum(depth, 1e-6), 0)
    level = (inverse - 1.0 / zmax) / (1.0 / zmin - 1.0 / zmax)
    picture = cv2.applyColorMap(np.clip(level * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    picture[depth <= 0] = 0
    return picture


def draw_rectified(rect_left: np.ndarray, rect_right: np.ndarray, lines: int = 16) -> np.ndarray:
    """평행화한 두 영상을 나란히 놓고 가로줄을 긋는다. 같은 물체가 양쪽에서 같은 줄 위에 있으면 평행화가 된 것이다."""
    pair = np.hstack([rect_left, rect_right])
    for y in np.linspace(0, pair.shape[0] - 1, lines + 2)[1:-1].astype(int):
        cv2.line(pair, (0, int(y)), (pair.shape[1] - 1, int(y)), (0, 255, 255), 1)
    return pair


def score_depth(depth: np.ndarray, truth: np.ndarray, labels: np.ndarray | None = None, names: list[str] | None = None) -> dict:
    """추정한 깊이를 정답과 비교한다 (가짜 데이터 전용).

    구역별로 따로 잰다:
      all     : 정답이 있는 모든 픽셀
      surface : 물체 경계에서 떨어진 곳 (경계 근처는 "앞 물체냐 뒤 물체냐"가 한 픽셀 차이로 갈려서 따로 본다)
      물체 이름 : labels(물체 번호 그림)가 있으면 물체별로
    점수:
      filled % : 깊이를 구한 픽셀의 비율 (구하지 못한 곳은 빈칸으로 남는다)
      median   : 오차 크기의 중앙값 (mm) — 대부분의 픽셀이 이 정도 틀린다
      rmse     : 오차의 제곱평균제곱근 (mm) — 크게 틀린 픽셀이 있으면 커진다
      bad %    : 구한 픽셀 중 오차가 깊이의 1% 를 넘는 비율 (1.1m 에서 11mm)
    """
    has_truth = truth > 0
    # 물체 경계: 주변 7x7 안에서 정답 깊이의 최대와 최소가 10mm 넘게 차이 나는 곳
    kernel = np.ones((7, 7), np.uint8)
    edge = (cv2.dilate(truth, kernel) - cv2.erode(truth, kernel)) > 10
    regions = {"all": has_truth, "surface": has_truth & ~edge}
    if labels is not None and names is not None:
        for number, name in enumerate(names, start=1):
            regions[name] = has_truth & ~edge & (labels == number)

    scores = {}
    for name, region in regions.items():
        total = int(region.sum())
        if total == 0:
            continue
        found = region & (depth > 0)
        error = (depth[found] - truth[found]).astype(np.float64)
        if error.size == 0:
            scores[name] = {"pixels": total, "filled": 0.0, "median": float("nan"), "rmse": float("nan"), "bad": float("nan"), "bias": float("nan")}
            continue
        scores[name] = {"pixels": total, "filled": 100.0 * found.sum() / total,
                        "median": float(np.median(np.abs(error))), "rmse": float(np.sqrt((error ** 2).mean())),
                        "bad": 100.0 * float((np.abs(error) > 0.01 * truth[found]).mean()),
                        "bias": float(error.mean())}       # 평균 오차(부호 있음): 전체적으로 가깝게/멀게 치우쳤는지
    return scores


def fit_plane(depth: np.ndarray, camera: dict) -> dict:
    """깊이 지도 전체에 평면 하나를 맞춘다. 평평한 판을 찍은 세트로 정확도(줄자 값과의 차이)와 잡음(평면에서 벗어난 정도)을 볼 때 쓴다.

    픽셀 (u, v) 의 깊이 z 로부터 3차원 점 (x, y, z) = (z·(u − cx)/f, z·(v − cy)/f, z) 를 만들고
    z = a·x + b·y + c 를 최소제곱으로 맞춘다. c 는 카메라 정면(광축)에서의 깊이, a 와 b 는 판이 좌우·상하로 기운 정도다.
    크게 벗어난 점(물체 경계의 오류 등)은 빼고 세 번 반복한다.
    (렌즈 왜곡은 무시한다. 우리 렌즈는 화각이 좁아 왜곡이 작다.)

    ※ 줄자는 "렌즈 앞면"에서 재지만 여기의 깊이는 "렌즈 안쪽의 광학 중심"에서 잰 값이라 수 cm 의 일정한 차이가 있다.
       그래서 줄자 값과 직접 비교하기보다, 거리를 바꿔 찍은 두 세트의 "깊이 차이"가 줄자의 차이와 같은지를 본다.
    """
    step = 4                                                   # 계산을 줄이려고 4픽셀마다 하나씩만 쓴다
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step].astype(np.float64)
    z = depth[::step, ::step].astype(np.float64)
    ok = z > 0
    K = camera["K"]
    x, y = (u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z
    A, b = np.stack([x[ok], y[ok], np.ones(int(ok.sum()))], axis=1), z[ok]
    keep = np.ones(len(b), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        residual = b - A @ coef
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))   # 중앙값 기반의 표준편차 추정
        keep = np.abs(residual) < max(3 * spread, 0.5)
    return {"center_depth": float(coef[2]), "tilt_x_deg": float(np.degrees(np.arctan(coef[0]))),
            "tilt_y_deg": float(np.degrees(np.arctan(coef[1]))), "rms": float(np.sqrt((residual[keep] ** 2).mean())),
            "inliers": 100.0 * float(keep.mean()), "points": int(len(b))}


def print_scores(scores: dict):
    print(f"   {'구역':10s} {'픽셀 수':>9s} {'구한 비율':>8s} {'오차 중앙값':>10s} {'RMSE':>9s} {'1% 넘게 틀림':>10s} {'치우침':>9s}")
    for name, s in scores.items():
        print(f"   {name:10s} {s['pixels']:9d} {s['filled']:7.1f}% {s['median']:8.2f}mm {s['rmse']:7.2f}mm {s['bad']:9.2f}% {s['bias']:+7.2f}mm")


def main():
    parser = argparse.ArgumentParser(description="카메라 2대로 깊이 지도 구하기")
    parser.add_argument("folder", help="영상 폴더 (cam_행_열.png 들, 또는 그것들이 든 images 폴더의 상위 폴더)")
    parser.add_argument("--rig", help="보정값 파일 (기본: <folder>/rig.json)")
    parser.add_argument("--cams", default="1_1,1_2", help="쓸 카메라 두 대 '행_열,행_열'. 앞의 것이 기준(왼쪽) 카메라")
    parser.add_argument("--zmin", type=float, required=True, help="장면에서 가장 가까운 깊이 (mm)")
    parser.add_argument("--zmax", type=float, required=True, help="장면에서 가장 먼 깊이 (mm)")
    parser.add_argument("--out", default="output/depth", help="출력 폴더")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="영상을 이 비율로 줄여서 계산한다 (예: 0.5). 원본 3072x2048 은 시차 범위가 400픽셀을 넘어 "
                             "메모리를 수 GB 쓰고 느리다. 절반으로 줄여도 시차를 1/16 픽셀까지 구하므로 깊이는 0.1~0.2mm 단위로 나온다")
    parser.add_argument("--plane", action="store_true", help="깊이 지도에 평면을 맞춰 통계를 낸다 (평평한 판을 찍은 세트용)")
    args = parser.parse_args()

    rig = load_rig(args.rig or Path(args.folder) / "rig.json")
    left_name, right_name = [n.strip() for n in args.cams.split(",")]
    left, right = find_camera(rig, left_name), find_camera(rig, right_name)
    left_image, right_image = read_image(args.folder, left["name"]), read_image(args.folder, right["name"])
    if args.scale != 1.0:   # INTER_AREA = 여러 픽셀의 평균으로 줄이는 방식 (노이즈도 함께 줄어든다)
        left_image = cv2.resize(left_image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        right_image = cv2.resize(right_image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
    size = (left_image.shape[1], left_image.shape[0])
    # 보정한 해상도와 지금 영상의 해상도가 다르면 K 를 맞춘다 (예: 보정은 3072x2048, 계산은 절반 크기 사본)
    left, right = scale_camera(left, rig["image_size"], size), scale_camera(right, rig["image_size"], size)
    if (right["R"] @ (left["C"] - right["C"]))[0] > 0:
        raise SystemExit("--cams 의 첫 카메라가 오른쪽에 있습니다. 왼쪽 카메라를 먼저 적어 주세요 (예: --cams 1_0,1_1).")

    result = estimate_depth(left_image, right_image, left, right, args.zmin, args.zmax)
    rect, depth = result["rect"], result["depth"]
    print(f"기준 {left['name']} + {right['name']}: 기준선 {rect['baseline']:.1f}mm, 초점거리 {rect['focal']:.0f}픽셀, "
          f"시차 범위 {rect['focal'] * rect['baseline'] / args.zmax:.0f}~{rect['focal'] * rect['baseline'] / args.zmin:.0f}픽셀")
    found = depth > 0
    print(f"깊이를 구한 픽셀 {100 * found.mean():.1f}%, 깊이 {depth[found].min():.0f}~{depth[found].max():.0f}mm")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "depth.npy", depth)
    # 다른 컴퓨터로 옮기기 쉬운 형식: 16비트 PNG, 단위 0.05mm (값 20 = 1mm, 최대 3276mm). 0 = 구하지 못함
    S.save_image(out / "depth_16bit.png", np.clip(np.rint(depth * 20), 0, 65535).astype(np.uint16))
    S.save_image(out / "input.jpg", left_image)
    # 계산 조건: 그림을 만드는 스크립트(make_depth_figures.py)가 깊이를 3차원 점으로 되돌릴 때 K 가 필요하다
    info = {"cams": [left["name"], right["name"]], "K": left["K"].tolist(), "image_size": list(size), "scale": args.scale,
            "zmin": args.zmin, "zmax": args.zmax, "baseline_mm": rect["baseline"], "focal_px": rect["focal"],
            "filled_percent": 100 * float(found.mean())}
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    S.save_image(out / "depth_color.png", colorize_depth(depth, args.zmin, args.zmax))
    d = result["disparity"]
    S.save_image(out / "disparity.png", np.where(d > 0, (d - d[d > 0].min()) / max(float(np.ptp(d[d > 0])), 1e-6) * 235 + 20, 0).astype(np.uint8))
    S.save_image(out / "rectified_pair.jpg", draw_rectified(result["rect_left"], result["rect_right"]))

    # 정답이 있으면 채점 (가짜 데이터)
    truth_path = Path(args.folder) / "depth" / f"{left['name']}.npy"
    if truth_path.exists():
        truth = np.load(truth_path)
        labels = names = None
        label_path = Path(args.folder) / "labels" / f"{left['name']}.png"
        if label_path.exists():
            labels = cv2.imdecode(np.fromfile(str(label_path), np.uint8), cv2.IMREAD_GRAYSCALE)
            names = [o["name"] for o in json.loads((Path(args.folder) / "ground_truth.json").read_text(encoding="utf-8"))["objects"]]
        print("정답과의 비교:")
        print_scores(score_depth(depth, truth, labels, names))
        error = np.where(found & (truth > 0), np.abs(depth - truth), 0)
        S.save_image(out / "error.png", cv2.applyColorMap(np.clip(error / 10 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
    if args.plane:
        plane = fit_plane(depth, left)
        print(f"평면 맞춤: 광축에서의 깊이 {plane['center_depth']:.1f}mm, 기울기 좌우 {plane['tilt_x_deg']:+.2f}도 / 상하 {plane['tilt_y_deg']:+.2f}도, "
              f"평면에서 벗어난 정도(RMS) {plane['rms']:.2f}mm, 평면에 속한 점 {plane['inliers']:.1f}%")
        (out / "plane.json").write_text(json.dumps(plane, indent=1), encoding="utf-8")
    print(f"완료 → {out}")


if __name__ == "__main__":
    main()
