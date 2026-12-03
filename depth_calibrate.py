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


def find_corners(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """체커보드의 안쪽 모서리를 찾는다. 반환: [개수, 2] float32 (픽셀 좌표), 못 찾으면 None.

    findChessboardCornersSB 는 칸의 경계선이 만나는 "안장점"을 직접 맞춰 찾는 방식이라
    따로 다듬지 않아도 정밀하고, 흐림이나 조명 얼룩에도 강하다.
    """
    found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    corners = corners.reshape(-1, 2).astype(np.float32)
    # 모서리를 세는 순서를 통일한다: 판을 180도 돌려도 똑같이 생겼기 때문에 "어느 쪽이 첫 번째인가"가 사진마다 뒤집힐 수 있다.
    # 첫 모서리가 마지막 모서리보다 왼쪽 위에 오도록 맞춘다. 두 카메라는 거의 같은 방향에서 보므로 이 규칙이면 서로 같은 순서가 된다.
    if (corners[-1] - corners[0]) @ np.array([1.0, 1.0]) < 0:
        corners = corners[::-1].copy()
    return corners


def calibrate_one(object_points: list, image_points: list, size: tuple[int, int], focal_guess: float, free_center: bool):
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
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, size, K, np.zeros(5), flags=flags)
    # 사진별 오차: 어느 사진이 유난히 나쁜지(판이 흔들렸거나 모서리를 잘못 찾았거나) 보기 위해
    per_view = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        per_view.append(float(np.sqrt(((projected.reshape(-1, 2) - img.reshape(-1, 2)) ** 2).sum(axis=1).mean())))
    distances = [float(np.linalg.norm(t)) for t in tvecs]      # 사진마다 카메라에서 판까지의 거리
    return rms, K, dist.ravel(), per_view, distances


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
    parser.add_argument("--max-error", type=float, default=1.5, help="사진별 재투영 오차가 이 픽셀을 넘으면 그 사진을 빼고 다시 계산")
    args = parser.parse_args()

    folder = Path(args.folder)
    names = [n.strip() if n.strip().startswith("cam_") else f"cam_{n.strip()}" for n in args.cams.split(",")]
    pattern = tuple(int(n) for n in args.pattern.lower().split("x"))

    # 판 위의 모서리 좌표 (mm). 판을 z = 0 평면으로 두고 칸 크기 간격의 격자를 만든다
    grid = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * args.square

    # ① 모서리 찾기
    shots = sorted(p for p in folder.iterdir() if p.is_dir())
    if not shots:
        raise SystemExit(f"{folder} 안에 shot_NN 폴더가 없습니다.")
    used, points = [], ([], [])
    size = None
    for shot in shots:
        paths = [find_image(shot, name) for name in names]
        if None in paths:
            print(f"   {shot.name}: 영상 없음 → 건너뜀")
            continue
        grays = [read_gray(p) for p in paths]
        size = (grays[0].shape[1], grays[0].shape[0])
        corners = [find_corners(g, pattern) for g in grays]
        if corners[0] is None or corners[1] is None:
            missing = [n for n, c in zip(names, corners) if c is None]
            print(f"   {shot.name}: {', '.join(missing)} 에서 체커보드를 못 찾음 → 건너뜀")
            continue
        used.append(shot.name)
        points[0].append(corners[0])
        points[1].append(corners[1])
        shift = float(np.median(corners[0][:, 0] - corners[1][:, 0]))
        print(f"   {shot.name}: 찾음 (두 영상 사이 가로 이동 {shift:.0f}픽셀)")
    if len(used) < 6:
        raise SystemExit(f"두 카메라 모두에서 체커보드를 찾은 사진이 {len(used)}장뿐입니다. 최소 6장, 권장 15장 이상이 필요합니다.")

    focal_guess = args.focal_mm / (args.pixel_um / 1000.0)
    print(f"\n사진 {len(used)}장 사용, 영상 {size[0]}x{size[1]}, 초점거리 출발값 {focal_guess:.0f}픽셀")

    # ②③ 보정. 오차가 큰 사진이 있으면 빼고 한 번 더 한다
    for attempt in range(2):
        objects = [grid] * len(used)
        results = [calibrate_one(objects, points[n], size, focal_guess, args.free_center) for n in range(2)]
        worst = np.maximum(results[0][3], results[1][3])
        bad = [i for i, e in enumerate(worst) if e > args.max_error]
        if attempt == 0 and bad and len(used) - len(bad) >= 6:
            print(f"   오차가 {args.max_error}픽셀을 넘는 사진 {[used[i] for i in bad]} 을 빼고 다시 계산합니다.")
            keep = [i for i in range(len(used)) if i not in bad]
            used = [used[i] for i in keep]
            points = ([points[0][i] for i in keep], [points[1][i] for i in keep])
            continue
        break

    (rms1, K1, d1, per1, dist1), (rms2, K2, d2, per2, _) = results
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
                           "reprojection_px": [rms1, rms2, rms_stereo], "row_misalignment_px": rows,
                           "baseline_mm": baseline, "relative_angle_deg": angle},
           "cameras": [entry(names[0], K1, d1, np.eye(3), np.zeros(3)),
                       entry(names[1], K2, d2, R, (-R.T @ T).ravel())]}
    out = Path(args.out) if args.out else folder / "rig.json"
    out.write_text(json.dumps(rig, indent=1), encoding="utf-8")
    print(f"\n저장 → {out}")


if __name__ == "__main__":
    main()
