"""
make_depth_figures.py — 깊이 추정 결과를 과제 자료의 예시처럼 그림 한 장으로 만든다:  입력 영상 | 깊이 지도 | 3D 렌더링

 depth.py 가 만든 결과 폴더(input.jpg, depth.npy 또는 depth_16bit.png, info.json)를 읽는다.

 3D 렌더링이란
    깊이 지도는 "픽셀마다 거리"이므로, 픽셀 하나하나를 3차원 공간의 점으로 되돌릴 수 있다:
        (x, y, z) = ( z·(u − cx)/f,  z·(v − cy)/f,  z )
    이렇게 만든 점들(점 구름, point cloud)에 원래 영상의 색을 입히고, 카메라를 옆으로 돌려서 다시 그리면
    정면 사진 한 장에서는 보이지 않던 앞뒤 관계(어느 물체가 앞에 있는지, 판이 얼마나 기울었는지)가 눈에 보인다.
    깊이가 제대로 구해졌다면 평평한 판은 평평하게, 기운 판은 기운 채로, 물체들은 서로 떨어져서 보인다.

 실행
    python make_depth_figures.py output/depth/sim_1x2
        --yaw 28 --pitch -12   3D 렌더링에서 카메라를 돌리는 각도 (도)
        --out output/figures   그림을 저장할 폴더
        --name depth_sim       파일 이름의 앞부분 → depth_sim.png, depth_sim.ply
 출력
    <name>.png   입력 영상 | 깊이 지도(색 막대 포함) | 3D 렌더링
    <name>.ply   점 구름 파일. MeshLab, CloudCompare 같은 무료 프로그램에서 마우스로 돌려 볼 수 있다
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import depth as D
import stitch as S

PANEL_H = 640          # 그림 한 칸의 세로 픽셀 수 (칸마다 가로는 달라도 세로는 맞춘다)
BACKGROUND = 40        # 3D 렌더링의 배경 밝기 (점이 없는 곳)


def load_result(folder: Path):
    """depth.py 의 결과 폴더에서 영상, 깊이, 계산 조건을 읽는다."""
    image = cv2.imdecode(np.fromfile(str(folder / "input.jpg"), np.uint8), cv2.IMREAD_COLOR)
    if (folder / "depth.npy").exists():
        depth = np.load(folder / "depth.npy")
    else:   # 16비트 PNG: 값 20 = 1mm
        depth = cv2.imdecode(np.fromfile(str(folder / "depth_16bit.png"), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 20.0
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    return image, depth, info


def to_points(depth: np.ndarray, image: np.ndarray, K: np.ndarray):
    """깊이 지도 → 3차원 점들과 그 색. 반환: (점 [n, 3] mm, 색 [n, 3] BGR)"""
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype(np.float64)
    points = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=1)
    return points, image[v, u]


def render_points(points: np.ndarray, colors: np.ndarray, K: np.ndarray, size: tuple[int, int], yaw: float, pitch: float) -> np.ndarray:
    """점 구름을 "옆으로 돌아간 카메라"에서 본 모습으로 그린다.

    1. 점 구름의 중심(깊이의 중앙값 지점)을 축으로 삼아 좌우(yaw)·상하(pitch)로 돌린다. 축이 장면 한가운데여야 장면이 화면 밖으로 달아나지 않는다.
    2. 원래 카메라와 같은 K 로 투영한다.
    3. 한 픽셀에 여러 점이 겹치면 가까운 점이 보여야 한다. 먼 점부터 차례로 칠하면 가까운 점이 나중에 덮어쓴다 (화가 알고리즘).
    4. 돌려서 보면 점 사이가 벌어져 구멍이 보이므로 점 하나를 2x2 픽셀로 칠한다.
    """
    center = np.array([0.0, 0.0, float(np.median(points[:, 2]))])
    ry, _ = cv2.Rodrigues(np.array([0.0, np.radians(yaw), 0.0]))
    rx, _ = cv2.Rodrigues(np.array([np.radians(pitch), 0.0, 0.0]))
    moved = (points - center) @ (rx @ ry).T + center
    moved[:, 2] += 0.12 * center[2]                       # 조금 물러나서 본다 (돌리면 장면이 가로로 넓어지므로)
    front = moved[:, 2] > 1
    moved, colors = moved[front], colors[front]
    u = np.rint(K[0, 0] * moved[:, 0] / moved[:, 2] + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * moved[:, 1] / moved[:, 2] + K[1, 2]).astype(np.int64)
    order = np.argsort(-moved[:, 2])                      # 먼 점부터
    u, v, colors = u[order], v[order], colors[order]
    canvas = np.full((size[1], size[0], 3), BACKGROUND, np.uint8)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        uu, vv = u + du, v + dv
        inside = (uu >= 0) & (uu < size[0]) & (vv >= 0) & (vv < size[1])
        canvas[vv[inside], uu[inside]] = colors[inside]   # 같은 픽셀에 여러 번 쓰면 뒤에 쓴 것(= 가까운 점)이 남는다
    return canvas


def color_bar(height: int, zmin: float, zmax: float) -> np.ndarray:
    """깊이 지도 옆에 붙일 색 막대: 색과 깊이(mm)의 대응을 보여 준다. 색은 1/깊이에 비례해 칠했으므로 눈금 간격이 고르지 않다."""
    bar = np.full((height, 110, 3), 255, np.uint8)
    rows = np.arange(height)
    level = 1.0 - rows / (height - 1)                    # 위가 가까운 쪽(붉은색)
    strip = cv2.applyColorMap((level * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
    bar[:, 8:34] = strip
    for z in np.linspace(zmin, zmax, 6):
        level_z = (1.0 / z - 1.0 / zmax) / (1.0 / zmin - 1.0 / zmax)
        y = int(round((1.0 - level_z) * (height - 1)))
        cv2.line(bar, (34, y), (40, y), (0, 0, 0), 1)
        cv2.putText(bar, f"{z:.0f}", (44, min(max(y + 5, 12), height - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def caption(image: np.ndarray, text: str) -> np.ndarray:
    """그림 아래에 흰 띠를 붙이고 설명을 적는다. (OpenCV 의 글자 그리기는 한글을 지원하지 않아 영어로 적는다.)"""
    band = np.full((46, image.shape[1], 3), 255, np.uint8)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(band, text, ((image.shape[1] - tw) // 2, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([image, band])


def save_ply(path: Path, points: np.ndarray, colors: np.ndarray):
    """점 구름을 PLY 파일(이진 형식)로 저장한다. 점마다 x, y, z (float32, mm) 와 색 r, g, b (uint8)."""
    header = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    data = np.empty(len(points), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    data["xyz"] = points.astype(np.float32)
    data["rgb"] = colors[:, ::-1]                         # OpenCV 는 BGR 순서, PLY 는 RGB 순서
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def main():
    parser = argparse.ArgumentParser(description="깊이 추정 결과 그림: 입력 영상 | 깊이 지도 | 3D 렌더링")
    parser.add_argument("folder", help="depth.py 의 결과 폴더")
    parser.add_argument("--out", default="output/figures", help="그림을 저장할 폴더")
    parser.add_argument("--name", default="depth_1x2", help="파일 이름의 앞부분")
    parser.add_argument("--yaw", type=float, default=28.0, help="3D 렌더링: 좌우로 돌리는 각도 (도)")
    parser.add_argument("--pitch", type=float, default=-12.0, help="3D 렌더링: 위아래로 돌리는 각도 (도)")
    parser.add_argument("--no-crop", action="store_true", help="깊이가 없는 가장자리를 잘라내지 않고 영상 전체를 보여 준다")
    args = parser.parse_args()

    image, depth, info = load_result(Path(args.folder))
    K = np.array(info["K"])
    zmin, zmax = info["zmin"], info["zmax"]
    size = (image.shape[1], image.shape[0])

    points, colors = to_points(depth, image, K)
    rendering = render_points(points, colors, K, size, args.yaw, args.pitch)
    depth_picture = D.colorize_depth(depth, zmin, zmax)
    if not args.no_crop:
        # 카메라 2대로는 두 카메라가 함께 보는 범위에서만 깊이가 나온다 (우리 리그는 기준 영상의 왼쪽 30% 쯤이 상대 카메라에 안 보인다).
        # 입력 영상과 깊이 지도를 "깊이가 있는 범위"로 잘라서 같은 부분끼리 비교하게 한다.
        cols = np.flatnonzero((depth > 0).mean(axis=0) > 0.02)
        x0, x1 = max(int(cols[0]) - 8, 0), min(int(cols[-1]) + 9, size[0])
        image, depth_picture = image[:, x0:x1], depth_picture[:, x0:x1]

    def fit(picture):   # 칸의 세로 크기를 맞춘다
        return cv2.resize(picture, (round(picture.shape[1] * PANEL_H / picture.shape[0]), PANEL_H), interpolation=cv2.INTER_AREA)
    panels = [fit(image), fit(depth_picture), fit(rendering)]
    bar = color_bar(panels[1].shape[0], zmin, zmax)
    gap = np.full((panels[0].shape[0] + 46, 16, 3), 255, np.uint8)
    figure = np.hstack([caption(panels[0], f"Input image ({info['cams'][0]}, 1 of {len(info['cams'])})"), gap,
                        caption(np.hstack([panels[1], bar]), "Depth map (mm; red = near, black = no depth)"), gap,
                        caption(panels[2], f"3D rendering (rotated {args.yaw:.0f} deg)")])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    S.save_image(out / f"{args.name}.png", figure)
    save_ply(out / f"{args.name}.ply", points, colors)
    found = depth > 0
    print(f"점 {len(points)}개 (영상의 {100 * found.mean():.1f}%), 깊이 {depth[found].min():.0f}~{depth[found].max():.0f}mm")
    print(f"저장 → {out / (args.name + '.png')}, {out / (args.name + '.ply')}")


if __name__ == "__main__":
    main()
