"""
depth_calibrate.py — 체커보드 사진으로 카메라 두 대를 보정한다 (깊이 추정의 준비 단계)

═══════════════════════════════════════════════════════════════════════════
 왜 필요한가
═══════════════════════════════════════════════════════════════════════════

 깊이 = 초점거리 × 기준선 ÷ 시차.  시차는 영상에서 재지만, 초점거리와 기준선(두 카메라 사이의 거리)은 따로 알아야 한다.
 또 두 카메라가 서로 얼마나 틀어져 있는지(회전)를 알아야 영상을 "나란하게" 고쳐서 시차를 가로줄 위에서만 찾을 수 있다.
 렌즈에 "25mm" 라고 적혀 있어도 실제 값은 초점 위치에 따라 몇 % 다르고, 장착 각도는 재 볼 방법이 없다.
 그래서 크기를 정확히 아는 물체(체커보드)를 여러 자세로 찍어서 이 값들을 거꾸로 계산한다. 이것이 카메라 보정(calibration)이다.

 구하는 것:
   카메라마다  K    = 내부 행렬 (초점거리 f, 영상 중심 cx, cy)
              dist = 렌즈 왜곡 계수 (직선이 휘어 보이는 정도)
   두 카메라 사이  R, T = 왼쪽 카메라 좌표의 점 X 를 오른쪽 카메라 좌표로 옮기는 회전과 이동 (X' = R·X + T).  |T| 가 기준선 길이다

═══════════════════════════════════════════════════════════════════════════
 방법 (Zhang 2000 의 평면 보정법. OpenCV 의 calibrateCamera / stereoCalibrate)
═══════════════════════════════════════════════════════════════════════════

 ① 사진마다 체커보드의 안쪽 모서리(검은 칸 네 개가 만나는 점)를 찾는다. 모서리는 0.1픽셀 이하의 정밀도로 찾을 수 있다.
 ② 모서리의 "판 위에서의 좌표"는 안다 (칸 크기 × 몇 번째 칸). 영상에서 찍힌 위치와 비교하면
    "이 카메라 모델(K, dist)과 이 자세로 판을 찍으면 모서리가 여기에 찍혀야 한다"는 예측과 실제의 차이(재투영 오차)가 나온다.
    모든 사진의 오차 제곱합이 가장 작아지는 K, dist, 자세를 찾는다.
 ③ 같은 순간에 두 카메라가 찍은 판의 자세를 비교하면 두 카메라 사이의 R, T 가 나온다.

 좋은 보정을 위한 촬영 조건:
   - 판을 여러 각도로 기울인 사진이 섞여 있어야 초점거리가 정해진다 (정면 사진만으로는 "초점거리가 길고 판이 멀다"와 구별이 안 된다)
   - 판이 두 카메라의 화면 곳곳(가운데, 가장자리)에 고루 놓여야 왜곡이 정해진다
   - 판은 평평해야 하고, 칸 크기는 자로 잰 값을 준다 (--square). 이 값이 1% 틀리면 깊이도 1% 틀린다

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    python depth_calibrate.py data/depth/K1 --square 14.4
        폴더 구조:  data/depth/K1/shot_00/cam_1_1.png, cam_1_2.png, ...   (장마다 폴더 하나)
        --cams 1_1,1_2   보정할 두 카메라 (앞의 것이 왼쪽 = 기준 카메라)
        --pattern 9x6    체커보드의 안쪽 모서리 수 (칸 수가 아니다. 칸이 10x7 이면 모서리는 9x6)
        --square 14.4    칸 한 변의 길이 mm (자로 잰 값)
        --out rig.json   결과 파일 (기본: <폴더>/rig.json). depth.py 가 이 파일을 읽는다
        --fix-focal      초점거리를 구하지 않고 렌즈 제원에서 계산한 값으로 고정한다 (아래 "망원 렌즈의 어려움" 참고)
        --focus-distance 1100   초점을 맞춘 거리 mm. 주면 초점거리의 출발값(또는 고정값)을 그 거리에 맞게 고친다
        --fix-distortion 왜곡을 구하지 않고 0 으로 둔다
        --reuse-corners  모서리를 다시 찾지 않고 지난번에 저장한 <폴더>/corners.json 을 쓴다 (옵션만 바꿔 다시 계산할 때)

═══════════════════════════════════════════════════════════════════════════
 망원 렌즈의 어려움: 초점거리와 거리가 구별되지 않는다
═══════════════════════════════════════════════════════════════════════════
 판을 정면에서만 찍으면 "초점거리가 길고 판이 멀리 있다"와 "초점거리가 짧고 판이 가까이 있다"가 영상에서 똑같이 보인다.
 둘을 구별해 주는 것은 원근(판의 가까운 쪽이 더 크게 찍히는 정도)인데, 판을 기울여야 원근이 생긴다.
 우리 렌즈(25mm, 화각 17도)는 망원이라 원근이 원래 약하다. 판을 20~40도씩 기울인 사진이 절반은 되어야 초점거리가 정해진다.
 (실제 첫 촬영: 기울기의 중간값이 6도였고, 초점거리가 13237 / 13927픽셀(제원상 약 10650), 기준선이 129mm 로 나왔다. 틀린 값이다.)
 가짜 체커보드로 같은 상황을 만들어 확인했다. 모서리 위치에 0.3픽셀의 오차를 넣고 여러 번 보정하면:
     기울인 사진(±25도) 16장   → 초점거리 오차 ±0.7% 이내, 기준선 104.9~105.4mm (정답 105)
     거의 정면(±6도) 7장        → 초점거리 −3% ~ +13%, 기준선 104.8~139.9mm          ← 실제 첫 촬영과 같은 증상
     거의 정면 + --fix-focal    → 기준선 104.6~105.0mm

 기울인 사진이 부족할 때의 차선책이 --fix-focal 이다. 렌즈 제원(25mm)과 초점을 맞춘 거리로 초점거리를 계산해 고정한다:
     얇은 렌즈 공식  1/f = 1/s + 1/s'   →   센서까지의 거리 s' = f·s / (s − f)
     f = 25mm, s = 1100mm 이면 s' = 25.58mm = 10659픽셀 (픽셀 2.4µm).  무한대에 맞췄을 때(10417픽셀)보다 2.3% 길다.
 이 값의 오차(렌즈 표기의 허용 오차 등 1~2%)는 그대로 깊이의 오차가 된다. 대신 나머지 값들(두 카메라의 상대 위치·회전)은
 정면 사진만으로도 잘 정해진다. 깊이의 축척은 거리를 바꿔 찍은 평면 세트(P)로 따로 확인한다.

 출력되는 수치의 뜻:
   재투영 오차 (픽셀)  : 모델이 예측한 모서리 위치와 실제 위치의 차이(RMS). 원본 해상도에서 0.5픽셀 이하면 양호
   기준선 (mm)        : 자로 잰 카메라 간격(약 105mm)과 비슷해야 한다. 크게 다르면 칸 크기나 촬영에 문제가 있다
   줄 어긋남 (픽셀)    : 보정 결과로 두 영상을 나란하게 고쳤을 때, 같은 모서리가 두 영상에서 세로로 얼마나 어긋나는가. 0.5픽셀 이하면 양호
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

FOCAL_MM = 25.0     # 렌즈 초점거리 (계산의 출발값으로만 쓴다)
PIXEL_UM = 2.4      # 센서 픽셀 크기 (원본 해상도 기준)


def read_gray(path: Path) -> np.ndarray:
    """흑백으로 읽는다. 한글 경로에서도 읽히도록 imdecode 를 쓴다."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


def find_image(folder: Path, name: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        if (folder / f"{name}{ext}").exists():
            return folder / f"{name}{ext}"
    return None


def order_corners(corners: np.ndarray, pattern: tuple[int, int]) -> np.ndarray:
    """모서리를 세는 순서를 통일한다: "왼쪽 위에서 시작해 오른쪽으로, 줄은 위에서 아래로".

    검출기는 모서리를 줄 단위로 돌려주지만, 어느 귀퉁이에서 시작하는지는 사진마다 다를 수 있다
    (판을 180도 돌려도 격자 모양이 같고, 검출 방식에 따라 줄의 순서가 거꾸로 나오기도 한다).
    두 카메라에서 같은 번호가 같은 실제 모서리를 가리켜야 하므로, 영상에서의 방향만 보고 정하는 규칙으로 맞춘다.
    두 카메라는 거의 같은 방향에서 판을 보므로 이 규칙이면 서로 같은 순서가 된다.
    """
    grid = corners.reshape(pattern[1], pattern[0], 2)             # [줄, 줄 안에서의 순서, (x, y)]
    along = (grid[:, -1] - grid[:, 0]).mean(axis=0)               # 줄을 따라가는 방향
    across = (grid[-1] - grid[0]).mean(axis=0)                    # 줄에서 줄로 넘어가는 방향
    if along[0] * across[1] - along[1] * across[0] < 0:           # 거울에 비친 순서(줄 순서만 거꾸로)면 줄 순서를 뒤집는다
        grid = grid[::-1]
    if (grid[-1, -1] - grid[0, 0]) @ np.array([1.0, 1.0]) < 0:    # 180도 돌아간 순서면 전부 뒤집는다
        grid = grid[::-1, ::-1]
    return np.ascontiguousarray(grid.reshape(-1, 2), dtype=np.float32)


def find_corners(gray: np.ndarray, pattern: tuple[int, int]):
    """체커보드의 안쪽 모서리를 찾는다. 반환: (모서리 [개수, 2] float32 또는 None,  쓴 방법의 이름)

    1차: findChessboardCornersSB — 칸의 경계선이 만나는 "안장점"을 직접 맞춰 찾는 방식. 정밀하고 흐림에 강하다.
         다만 판의 바깥 칸이 화면 가장자리에 걸리면 못 찾는 경우가 있었다(실제 촬영 24장 중 10장).
    2차(폴백): 고전 방식 findChessboardCorners — 영상을 1/4 쯤으로 줄여서 찾고(큰 영상에서는 느리고 잘 못 찾는다),
         찾은 위치를 원본 영상에서 cornerSubPix 로 다듬는다(모서리 주변의 밝기 기울기가 모서리를 향하도록 위치를 미세 조정).
    """
    found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    method = "SB"
    if not found:
        shrink = max(1, round(max(gray.shape) / 800))
        small = cv2.resize(gray, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA) if shrink > 1 else gray
        found, corners = cv2.findChessboardCorners(small, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            return None, "없음"
        corners = (corners.reshape(-1, 2) + 0.5) * shrink - 0.5                 # 줄인 그림의 좌표 → 원본 좌표 (픽셀 중심 기준)
        spacing = float(np.median(np.linalg.norm(np.diff(corners.reshape(pattern[1], pattern[0], 2), axis=1), axis=2)))
        window = int(np.clip(spacing * 0.25, 5, 25))                             # 다듬을 때 볼 범위: 칸 크기의 1/4
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
        corners = cv2.cornerSubPix(gray, corners.astype(np.float32).reshape(-1, 1, 2), (window, window), (-1, -1), criteria)
        method = "고전"
    return order_corners(corners.reshape(-1, 2), pattern), method


def calibrate_one(object_points: list, image_points: list, size: tuple[int, int], focal_guess: float, free_center: bool,
                  fix_focal: bool = False, fix_distortion: bool = False):
    """카메라 한 대의 내부 행렬과 왜곡을 구한다.

    우리 렌즈는 망원(화각 약 17도)이라 판 사진만으로는 몇몇 값이 잘 정해지지 않는다. 그래서 정하는 값의 수를 줄인다:
      - 영상 중심(cx, cy)은 영상 한가운데로 고정한다. 망원 렌즈에서 중심이 조금 옮겨진 것은 "카메라가 조금 돌아간 것"과
        거의 구별되지 않고, 그 회전은 두 카메라 사이의 R 에 흡수되므로 깊이 계산에는 영향이 없다. (--free-center 로 풀 수 있다)
      - 가로·세로 초점거리는 같다고 본다 (픽셀이 정사각형).
      - 왜곡은 가장 큰 성분 하나(k1)만 구한다. 화각이 좁아 왜곡이 작으므로 여러 계수를 풀면 노이즈에 끼워 맞추게 된다.
    """
    K = np.array([[focal_guess, 0, (size[0] - 1) / 2], [0, focal_guess, (size[1] - 1) / 2], [0, 0, 1]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
             | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    if not free_center:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
    if fix_focal:
        flags |= cv2.CALIB_FIX_FOCAL_LENGTH      # 초점거리를 출발값 그대로 둔다 (기울인 사진이 부족할 때)
    if fix_distortion:
        flags |= cv2.CALIB_FIX_K1                # 왜곡을 0 으로 둔다
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, size, K, np.zeros(5), flags=flags)
    # 사진별 오차: 어느 사진이 유난히 나쁜지(판이 흔들렸거나 모서리를 잘못 찾았거나) 보기 위해
    per_view = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        per_view.append(float(np.sqrt(((projected.reshape(-1, 2) - img.reshape(-1, 2)) ** 2).sum(axis=1).mean())))
    distances = [float(np.linalg.norm(t)) for t in tvecs]      # 사진마다 카메라에서 판까지의 거리
    # 사진마다 판이 기운 각도: 판의 수직 방향(회전 행렬의 셋째 열)과 카메라가 보는 방향(z축) 사이의 각. 0도 = 정면
    tilts = [float(np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2]))))) for r in rvecs]
    return rms, K, dist.ravel(), per_view, distances, tilts


def row_misalignment(K1, d1, K2, d2, R, T, size, points1: list, points2: list) -> float:
    """보정 결과로 두 영상을 나란하게 고쳤을 때 같은 모서리가 세로로 얼마나 어긋나는지 (픽셀, RMS)."""
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, d1, K2, d2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    diffs = []
    for a, b in zip(points1, points2):
        ya = cv2.undistortPoints(a.reshape(-1, 1, 2), K1, d1, R=R1, P=P1).reshape(-1, 2)[:, 1]
        yb = cv2.undistortPoints(b.reshape(-1, 1, 2), K2, d2, R=R2, P=P2).reshape(-1, 2)[:, 1]
        diffs.append(ya - yb)
    return float(np.sqrt((np.concatenate(diffs) ** 2).mean()))


def main():
    parser = argparse.ArgumentParser(description="체커보드로 카메라 두 대 보정 → rig.json")
    parser.add_argument("folder", help="보정 세트 폴더 (shot_NN/cam_행_열.png 구조)")
    parser.add_argument("--cams", default="1_1,1_2", help="보정할 두 카메라. 앞의 것이 왼쪽(기준)")
    parser.add_argument("--pattern", default="9x6", help="체커보드 안쪽 모서리 수 '가로x세로'")
    parser.add_argument("--square", type=float, required=True, help="칸 한 변의 길이 mm (자로 잰 값)")
    parser.add_argument("--out", help="결과 파일 (기본: <folder>/rig.json)")
    parser.add_argument("--focal-mm", type=float, default=FOCAL_MM, help="렌즈 초점거리 mm (출발값)")
    parser.add_argument("--pixel-um", type=float, default=PIXEL_UM, help="영상 픽셀 하나의 크기 µm (2x2 비닝이나 절반 크기 사본이면 4.8)")
    parser.add_argument("--free-center", action="store_true", help="영상 중심(cx, cy)도 함께 구한다")
    parser.add_argument("--fix-focal", action="store_true", help="초점거리를 구하지 않고 제원에서 계산한 값으로 고정한다 (기울인 사진이 부족할 때)")
    parser.add_argument("--focus-distance", type=float, help="초점을 맞춘 거리 mm. 주면 초점거리 출발값을 f·s/(s−f) 로 고친다")
    parser.add_argument("--fix-distortion", action="store_true", help="왜곡을 구하지 않고 0 으로 둔다")
    parser.add_argument("--reuse-corners", action="store_true", help="<folder>/corners.json 에 저장된 모서리를 다시 쓴다")
    parser.add_argument("--max-error", type=float, default=1.5, help="사진별 재투영 오차가 이 픽셀을 넘으면 그 사진을 빼고 다시 계산")
    args = parser.parse_args()

    folder = Path(args.folder)
    names = [n.strip() if n.strip().startswith("cam_") else f"cam_{n.strip()}" for n in args.cams.split(",")]
    pattern = tuple(int(n) for n in args.pattern.lower().split("x"))

    # 판 위의 모서리 좌표 (mm). 판을 z = 0 평면으로 두고 칸 크기 간격의 격자를 만든다
    grid = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * args.square

    # ① 모서리 찾기 (또는 지난번에 찾아 둔 것을 읽기)
    corner_file = folder / "corners.json"
    used, points = [], ([], [])
    size = None
    if args.reuse_corners:
        saved = json.loads(corner_file.read_text(encoding="utf-8"))
        size = tuple(saved["image_size"])
        for shot in saved["shots"]:
            used.append(shot["name"])
            for n in range(2):
                points[n].append(np.array(shot[names[n]], np.float32))
        print(f"   저장된 모서리 {len(used)}장을 읽었습니다 ({corner_file})")
    else:
        shots = sorted(p for p in folder.iterdir() if p.is_dir())
        if not shots:
            raise SystemExit(f"{folder} 안에 shot_NN 폴더가 없습니다.")
        for shot in shots:
            paths = [find_image(shot, name) for name in names]
            if None in paths:
                print(f"   {shot.name}: 영상 없음 → 건너뜀")
                continue
            grays = [read_gray(p) for p in paths]
            size = (grays[0].shape[1], grays[0].shape[0])
            found = [find_corners(g, pattern) for g in grays]
            if found[0][0] is None or found[1][0] is None:
                missing = [n for n, f in zip(names, found) if f[0] is None]
                print(f"   {shot.name}: {', '.join(missing)} 에서 체커보드를 못 찾음 → 건너뜀")
                continue
            used.append(shot.name)
            points[0].append(found[0][0])
            points[1].append(found[1][0])
            shift = float(np.median(found[0][0][:, 0] - found[1][0][:, 0]))
            print(f"   {shot.name}: 찾음 ({found[0][1]} / {found[1][1]}, 두 영상 사이 가로 이동 {shift:.0f}픽셀)")
        # 찾은 모서리를 저장해 둔다: 옵션만 바꿔 다시 계산하거나, 영상 없이 다른 컴퓨터에서 분석할 수 있다
        saved = {"image_size": list(size), "pattern": list(pattern), "cams": names,
                 "shots": [{"name": name, names[0]: a.tolist(), names[1]: b.tolist()} for name, a, b in zip(used, points[0], points[1])]}
        corner_file.write_text(json.dumps(saved), encoding="utf-8")
    if len(used) < 6:
        raise SystemExit(f"두 카메라 모두에서 체커보드를 찾은 사진이 {len(used)}장뿐입니다. 최소 6장, 권장 15장 이상이 필요합니다.")

    focal_mm = args.focal_mm
    if args.focus_distance:   # 가까운 곳에 초점을 맞추면 렌즈가 센서에서 멀어진다: s' = f·s / (s − f)
        focal_mm = args.focal_mm * args.focus_distance / (args.focus_distance - args.focal_mm)
    focal_guess = focal_mm / (args.pixel_um / 1000.0)
    print(f"\n사진 {len(used)}장 사용, 영상 {size[0]}x{size[1]}, 초점거리 {'고정값' if args.fix_focal else '출발값'} {focal_guess:.0f}픽셀"
          f"{', 왜곡 0 으로 고정' if args.fix_distortion else ''}")

    # ②③ 보정. 오차가 큰 사진이 있으면 빼고 한 번 더 한다
    for attempt in range(2):
        objects = [grid] * len(used)
        results = [calibrate_one(objects, points[n], size, focal_guess, args.free_center, args.fix_focal, args.fix_distortion)
                   for n in range(2)]
        worst = np.maximum(results[0][3], results[1][3])
        bad = [i for i, e in enumerate(worst) if e > args.max_error]
        if attempt == 0 and bad and len(used) - len(bad) >= 6:
            print(f"   오차가 {args.max_error}픽셀을 넘는 사진 {[used[i] for i in bad]} 을 빼고 다시 계산합니다.")
            keep = [i for i in range(len(used)) if i not in bad]
            used = [used[i] for i in keep]
            points = ([points[0][i] for i in keep], [points[1][i] for i in keep])
            continue
        break

    (rms1, K1, d1, per1, dist1, tilts), (rms2, K2, d2, per2, _, _) = results
    # 두 카메라 사이의 R, T: 내부 값은 위에서 구한 것으로 고정하고 관계만 구한다
    rms_stereo, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate([grid] * len(used), points[0], points[1], K1, d1, K2, d2, size,
                                                             flags=cv2.CALIB_FIX_INTRINSIC)
    baseline = float(np.linalg.norm(T))
    angle = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
    rows = row_misalignment(K1, d1, K2, d2, R, T, size, points[0], points[1])

    print(f"\n{names[0]}: 초점거리 {K1[0, 0]:.1f}픽셀 (= {K1[0, 0] * args.pixel_um / 1000:.2f}mm), 왜곡 k1 {d1[0]:+.4f}, 재투영 오차 {rms1:.3f}픽셀")
    print(f"{names[1]}: 초점거리 {K2[0, 0]:.1f}픽셀 (= {K2[0, 0] * args.pixel_um / 1000:.2f}mm), 왜곡 k1 {d2[0]:+.4f}, 재투영 오차 {rms2:.3f}픽셀")
    print(f"두 카메라 사이: 기준선 {baseline:.2f}mm (이동 {T.ravel()[0]:+.2f}, {T.ravel()[1]:+.2f}, {T.ravel()[2]:+.2f}), "
          f"서로 틀어진 각도 {angle:.3f}도, 재투영 오차 {rms_stereo:.3f}픽셀")
    print(f"나란하게 고친 뒤 같은 모서리의 줄 어긋남 {rows:.3f}픽셀")
    print(f"판까지의 거리 {min(dist1):.0f}~{max(dist1):.0f}mm, 사진별 오차 최대 {max(max(per1), max(per2)):.3f}픽셀")
    tilted = sum(t > 15 for t in tilts)
    print(f"판의 기울기: 중간값 {np.median(tilts):.0f}도, 15도 넘게 기울인 사진 {tilted}장 / {len(tilts)}장")
    if not args.fix_focal and tilted < len(tilts) / 3:
        print("※ 기울인 사진이 적어서 초점거리가 믿을 만하지 않습니다(망원 렌즈는 정면 사진만으로 초점거리와 거리를 구별하지 못합니다).")
        print("   판을 20~40도 기울인 사진을 늘려 다시 찍거나, --fix-focal --focus-distance <초점 맞춘 거리> 로 제원 값에 고정하세요.")
    if abs(d1[0]) > 0.15 or abs(d2[0]) > 0.15:
        print("※ 왜곡 계수가 이 렌즈(화각 17도)로는 비현실적으로 큽니다. 다른 값의 오차를 끼워 맞춘 결과일 수 있습니다. --fix-distortion 을 고려하세요.")
    if T.ravel()[0] > 0:
        print("※ 첫 카메라가 오른쪽에 있는 것으로 나왔습니다. --cams 의 순서를 바꿔야 depth.py 에서 쓸 수 있습니다.")

    # rig.json: 왼쪽 카메라를 기준(방향 = 단위 행렬, 위치 = 원점)으로 삼는다.
    # 오른쪽 카메라는 X' = R·X + T 이므로, 방향은 R, 위치(왼쪽 카메라 좌표에서 본 오른쪽 카메라의 중심)는 C = −Rᵀ·T 이다.
    def entry(name, K, dist, rotation, center):
        row, col = (int(n) for n in name.replace("cam_", "").split("_"))
        return {"name": name, "row": row, "col": col, "K": K.tolist(), "dist": [float(v) for v in dist],
                "R": rotation.tolist(), "C": [float(v) for v in center]}
    rig = {"image_size": list(size), "unit": "mm", "source": f"checkerboard calibration ({folder.name})",
           "calibration": {"shots": used, "pattern": list(pattern), "square_mm": args.square,
                           "focal_fixed": bool(args.fix_focal), "distortion_fixed": bool(args.fix_distortion),
                           "tilt_median_deg": float(np.median(tilts)), "tilted_over_15deg": int(tilted),
                           "reprojection_px": [rms1, rms2, rms_stereo], "row_misalignment_px": rows,
                           "baseline_mm": baseline, "relative_angle_deg": angle},
           "cameras": [entry(names[0], K1, d1, np.eye(3), np.zeros(3)),
                       entry(names[1], K2, d2, R, (-R.T @ T).ravel())]}
    out = Path(args.out) if args.out else folder / "rig.json"
    out.write_text(json.dumps(rig, indent=1), encoding="utf-8")
    print(f"\n저장 → {out}")


if __name__ == "__main__":
    main()
