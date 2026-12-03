"""
ar_overlay.py — 스티칭된 영상 위에 가상 물체를 그린다 (광시야각 증강현실)

═══════════════════════════════════════════════════════════════════════════
 원리: 스티칭 결과는 "시야가 넓은 가상의 카메라 한 대"가 찍은 영상이다
═══════════════════════════════════════════════════════════════════════════

 증강현실(AR)은 실제 영상 위에 가상 물체를 "그 자리에 정말 있는 것처럼" 그려 넣는 것이다.
 그러려면 "3차원 공간의 점이 영상의 어느 픽셀에 찍히는가"를 알아야 한다. 카메라 한 대라면 핀홀 모델이 그 답이다:

        픽셀 (u, v) = ( f·x/z + cx,  f·y/z + cy )        (x, y, z) = 카메라 좌표의 점(mm), f = 초점거리(픽셀), (cx, cy) = 영상 중심

 우리 스티칭(stitch.py)은 9대의 영상을 모두 "가운데 카메라의 영상 평면"으로 옮겨 붙인다.
 그래서 스티칭 결과(캔버스)는 가운데 카메라와 같은 자리·같은 초점거리를 가졌지만 센서가 훨씬 넓은 카메라 한 대의 영상과 같다.
 캔버스의 (0, 0) 은 가운데 카메라 영상의 (origin_x, origin_y) 에 해당하므로, 위 식에서 origin 만 빼 주면 된다:

        캔버스 픽셀 = ( f·x/z + cx − origin_x,  f·y/z + cy − origin_y ) × (화면 표시 배율)

 이 가상 카메라로 가상 물체를 그리면, 물체는 가운데 카메라 한 대의 시야 밖(다른 8대가 본 영역)에도 놓을 수 있다.
 이것이 "여러 카메라를 이어 붙여 넓어진 화면 전체를 증강현실의 무대로 쓴다"는 뜻이다.

 ※ 이 대응은 스티칭의 기준 평면(촬영한 판) 위에서 정확하다. 기준 평면에서 많이 벗어난 실제 물체는 스티칭 자체가 어긋나므로
    (시차), 가상 물체와의 위치 관계도 그만큼 어긋난다.

═══════════════════════════════════════════════════════════════════════════
 가상 물체를 그리는 방법
═══════════════════════════════════════════════════════════════════════════

 물체 = 꼭짓점들 + 면(꼭짓점 번호 묶음)들 + 면의 색.
 ① 물체를 돌리고(회전) 원하는 자리로 옮겨서(이동) 카메라 좌표의 꼭짓점을 만든다.
 ② 면마다 밝기를 정한다: 면이 빛을 정면으로 받을수록 밝다 (면의 수직 방향과 빛 방향 사이 각도의 코사인. 람베르트 음영).
 ③ 카메라를 등진 면은 그리지 않는다 (뒷면 제거).
 ④ 남은 면을 먼 것부터 차례로 칠한다. 가까운 면이 나중에 덮어쓰므로 앞뒤 관계가 맞는다 (화가 알고리즘).
 ⑤ 그림자: 꼭짓점들을 빛이 가는 방향으로 판(기준 평면)까지 떨어뜨린 자리를 어둡게 칠한다.
    그림자가 있어야 물체가 판 앞에 "떠 있는" 것으로 보인다. 없으면 스티커처럼 붙어 보인다.

 한계: 실제 물체(예: 손)가 가상 물체 앞을 지나가도 가상 물체가 가려지지 않는다.
       가리려면 실제 장면의 깊이를 프레임마다 알아야 하는데, 지금은 깊이를 구하지 않는다.

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    # 정지 영상: 스티칭 결과 한 장에 가상 물체를 그린다
    python ar_overlay.py image output/real/C3/panorama.jpg --layout output/real/C3/layout.json --calibration output/real/C3/calibration.json

    # 동영상: "원본 9개 | 스티칭 결과" 녹화본의 스티칭 쪽에 가상 물체를 그린다 (물체가 시간에 따라 돈다)
    python ar_overlay.py video data/real/live/010731.mp4 --layout output/real/C3/layout.json --calibration output/real/C3/calibration.json

    layout.json      : 스티칭 캔버스의 크기와 원점 {"image_size", "canvas_size", "origin"}  (stitch.build_layout 의 값)
    calibration.json : stitch.py 의 캘리브레이션. 이웃 카메라 사이의 이동량에서 판까지의 거리를 계산하는 데 쓴다
    --focal-mm 25 --pixel-um 4.8 : 렌즈 초점거리와 "이 영상의" 픽셀 크기 (절반 크기 사본이면 4.8)
    --annotate       : 가운데 카메라 한 대가 보는 범위를 점선으로 표시한다 (가상 물체가 그 밖에 놓였음을 보이려고)

 다른 코드에서 쓸 때 (예: 카메라에서 받은 영상을 바로 스티칭해 띄우는 프로그램):
    camera = VirtualCamera.for_stitched(layout, focal_px, display_width)     # 한 번만
    scene = ArScene(camera, plane_distance)
    scene.add("cube", canvas_xy=(1000, 1950), size=70)
    매 프레임:  scene.draw(스티칭된_프레임, time.time())
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import stitch as S

FOCAL_MM = 25.0                 # 렌즈 초점거리
FOCUS_MM = 1100.0               # 초점을 맞춘 거리. 가까운 곳에 초점을 맞추면 렌즈가 센서에서 멀어져 초점거리가 길어진 효과가 난다
PIXEL_UM = 2.4                  # 센서 픽셀 크기 (원본 해상도)
PITCH_MM = 105.0                # 이웃 카메라 간격 (자로 잰 값)
LIGHT = np.array([0.35, 0.45, 0.82])   # 빛이 "가는" 방향 (카메라 좌표: x 오른쪽, y 아래, z 앞). 왼쪽 위 앞에서 판 쪽으로 비춘다
LIGHT = LIGHT / np.linalg.norm(LIGHT)
AMBIENT = 0.38                  # 빛을 등진 면의 최소 밝기 (0이면 새까맣다)
SHADOW_DARKNESS = 0.5           # 그림자의 진하기 (0.5 = 밝기를 절반까지 낮춘다)


# ═══════════════════════════════════════════════════════════════════════════
#  가상 카메라
# ═══════════════════════════════════════════════════════════════════════════

class VirtualCamera:
    """스티칭된 화면에 대응하는 가상의 핀홀 카메라.  3차원 점(가운데 카메라 좌표, mm) → 화면 픽셀."""

    def __init__(self, focal: float, center: tuple[float, float], origin: tuple[float, float],
                 scale: float = 1.0, offset: tuple[float, float] = (0.0, 0.0)):
        """
        focal  : 초점거리 (캘리브레이션에 쓴 영상의 픽셀 단위)
        center : 가운데 카메라 영상의 중심 (cx, cy)
        origin : 스티칭 캔버스의 원점 (layout["origin"]). 캔버스 (0, 0) 이 가운데 카메라 영상의 이 좌표에 해당한다
        scale  : 캔버스를 화면에 표시할 때의 배율 (예: 캔버스 가로 2778 을 1280 으로 줄여 보면 0.46)
        offset : 화면 안에서 스티칭 그림이 놓인 위치의 왼쪽 위 (스티칭 그림만 있으면 (0, 0))
        """
        self.focal, self.center, self.origin, self.scale, self.offset = focal, center, origin, scale, offset

    @classmethod
    def for_stitched(cls, layout: dict, focal: float, display_width: float | None = None, offset=(0.0, 0.0)):
        """layout(캔버스 크기·원점·영상 크기)으로부터 가상 카메라를 만든다. display_width = 스티칭 그림이 화면에 표시되는 가로 픽셀 수."""
        width, height = layout["image_size"]
        scale = 1.0 if display_width is None else display_width / layout["canvas_size"][0]
        return cls(focal, ((width - 1) / 2, (height - 1) / 2), tuple(layout["origin"]), scale, offset)

    def project(self, points: np.ndarray) -> np.ndarray:
        """3차원 점들 [n, 3] → 화면 픽셀 [n, 2]"""
        u = self.focal * points[:, 0] / points[:, 2] + self.center[0] - self.origin[0]
        v = self.focal * points[:, 1] / points[:, 2] + self.center[1] - self.origin[1]
        return np.stack([u * self.scale + self.offset[0], v * self.scale + self.offset[1]], axis=1)

    def unproject(self, canvas_xy: tuple[float, float], depth: float) -> np.ndarray:
        """캔버스 픽셀(표시 배율 적용 전)과 깊이 → 3차원 점. "캔버스의 이 자리, 이 거리에 물체를 놓아라"를 좌표로 바꿀 때 쓴다."""
        x = (canvas_xy[0] + self.origin[0] - self.center[0]) * depth / self.focal
        y = (canvas_xy[1] + self.origin[1] - self.center[1]) * depth / self.focal
        return np.array([x, y, depth])


def plane_distance(calibration: dict, focal: float, pitch_mm: float = PITCH_MM) -> float:
    """스티칭 캘리브레이션에서 "카메라에서 기준 평면(판)까지의 거리"를 구한다.

    이웃 카메라는 pitch_mm 만큼 옆에 있으므로, 같은 판을 찍어도 영상이 d 픽셀 밀려 있다 (시차). d = f·B/D 이므로 D = f·B/d.
    d 는 캘리브레이션의 호모그래피에서 읽는다: 이웃 카메라 영상의 중심이 가운데 카메라 좌표의 어디로 가는지를 보면 된다.
    가운데 카메라의 상하좌우 네 이웃의 평균을 쓴다.
    """
    width, height = calibration["image_size"]
    center = np.array([[(width - 1) / 2, (height - 1) / 2]])
    middle = S.cam_index(1, 1)
    home = S.apply_homography(np.array(calibration["homographies"][middle]), center)[0]
    shifts = []
    for row, col in ((0, 1), (1, 0), (1, 2), (2, 1)):
        moved = S.apply_homography(np.array(calibration["homographies"][S.cam_index(row, col)]), center)[0]
        shifts.append(float(np.linalg.norm(moved - home)))
    return focal * pitch_mm / float(np.mean(shifts))


# ═══════════════════════════════════════════════════════════════════════════
#  가상 물체의 모양
# ═══════════════════════════════════════════════════════════════════════════

def make_cube(size: float):
    """한 변이 size(mm)인 정육면체. 반환: (꼭짓점 [8, 3], 면 목록(꼭짓점 번호 4개씩, 바깥에서 볼 때 반시계 방향), 면의 색(BGR))"""
    h = size / 2
    vertices = np.array([[-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],      # z = −h 쪽 네 꼭짓점
                         [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]], np.float64)  # z = +h 쪽
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3]]
    colors = [(60, 60, 230), (230, 150, 40), (60, 200, 60), (40, 210, 240), (220, 70, 200), (240, 220, 70)]
    return vertices, faces, colors


def make_torus(major: float, minor: float, around: int = 36, tube: int = 16):
    """도넛 모양. major = 가운데에서 관 중심까지의 반지름, minor = 관의 반지름 (mm). 면은 작은 사각형 around x tube 개."""
    vertices = []
    for i in range(around):
        a = 2 * np.pi * i / around
        for j in range(tube):
            b = 2 * np.pi * j / tube
            ring = major + minor * np.cos(b)
            vertices.append([ring * np.cos(a), ring * np.sin(a), minor * np.sin(b)])
    faces, colors = [], []
    for i in range(around):
        for j in range(tube):
            p, q = (i + 1) % around, (j + 1) % tube
            faces.append([i * tube + j, p * tube + j, p * tube + q, i * tube + q])
            colors.append((40, 170, 255) if (i // 3) % 2 == 0 else (250, 250, 250))   # 주황과 흰색을 번갈아 → 도는 것이 보인다
    return np.array(vertices, np.float64), faces, colors


def rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """세 축 둘레의 회전(라디안) → 3x3 회전 행렬"""
    out = np.eye(3)
    for axis, angle in ((0, rx), (1, ry), (2, rz)):
        vector = np.zeros(3)
        vector[axis] = angle
        out = cv2.Rodrigues(vector)[0] @ out
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  그리기
# ═══════════════════════════════════════════════════════════════════════════

def draw_shadow(image: np.ndarray, camera: VirtualCamera, vertices: np.ndarray, plane_z: float):
    """물체의 그림자를 판 위에 그린다. vertices = 카메라 좌표의 꼭짓점들.

    꼭짓점 p 에서 빛의 방향 LIGHT 로 나아가 판(z = plane_z)에 닿는 점:  p + LIGHT·(plane_z − p.z) / LIGHT.z
    그 점들을 화면에 투영해 볼록한 테두리(convex hull)를 구하고, 그 안을 흐릿하게 어둡게 한다.
    """
    fallen = vertices + LIGHT * ((plane_z - vertices[:, 2]) / LIGHT[2])[:, None]
    hull = cv2.convexHull(camera.project(fallen).astype(np.float32)).reshape(-1, 2)
    x0, y0 = np.floor(hull.min(axis=0)).astype(int) - 30
    x1, y1 = np.ceil(hull.max(axis=0)).astype(int) + 30
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, image.shape[1]), min(y1, image.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.fillConvexPoly(mask, np.rint(hull - [x0, y0]).astype(np.int32), 1.0, cv2.LINE_AA)
    blur = max(3.0, 9.0 * camera.scale * camera.focal / 5200)          # 그림자 가장자리의 흐림: 화면 배율에 비례
    mask = cv2.GaussianBlur(mask, (0, 0), blur)
    region = image[y0:y1, x0:x1].astype(np.float32)
    image[y0:y1, x0:x1] = (region * (1 - SHADOW_DARKNESS * mask[..., None])).astype(np.uint8)


def draw_mesh(image: np.ndarray, camera: VirtualCamera, vertices: np.ndarray, faces: list, colors: list):
    """면으로 된 물체를 그린다. vertices = 카메라 좌표의 꼭짓점들 [n, 3]."""
    pixels = camera.project(vertices)
    visible = []
    for face, color in zip(faces, colors):
        corners = vertices[face]
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        middle = corners.mean(axis=0)
        if normal @ middle >= 0:               # 면의 바깥 방향이 카메라 반대쪽을 향한다 = 뒷면 → 그리지 않는다
            continue
        brightness = AMBIENT + (1 - AMBIENT) * max(0.0, float(normal @ -LIGHT))   # 빛을 정면으로 받을수록 밝다
        visible.append((float(np.linalg.norm(middle)), face, tuple(int(c * brightness) for c in color)))
    for _, face, color in sorted(visible, key=lambda item: -item[0]):             # 먼 면부터
        polygon = np.rint(pixels[face] * 16).astype(np.int32)                      # shift=4: 1/16 픽셀 단위 좌표 → 가장자리가 매끄럽다
        cv2.fillConvexPoly(image, polygon, color, cv2.LINE_AA, shift=4)
        if len(faces) <= 12:                                                        # 면이 몇 개 안 되는 물체(정육면체)는 모서리 선을 그어 또렷하게
            cv2.polylines(image, [polygon], True, tuple(int(c * 0.55) for c in color), 1, cv2.LINE_AA, shift=4)


class ArScene:
    """가상 물체들을 기억해 두고, 프레임마다 스티칭된 화면 위에 그린다."""

    def __init__(self, camera: VirtualCamera, plane_z: float):
        self.camera, self.plane_z = camera, plane_z
        self.objects = []

    def add(self, kind: str, canvas_xy: tuple[float, float], size: float = 70.0, lift: float | None = None, spin: float = 0.6):
        """가상 물체 하나를 놓는다.

        kind      : "cube"(정육면체) 또는 "torus"(도넛)
        canvas_xy : 놓을 자리. 스티칭 캔버스의 픽셀 좌표 (표시 배율 적용 전)
        size      : 물체의 크기 mm (정육면체는 한 변, 도넛은 바깥지름)
        lift      : 판에서 물체 중심까지 띄우는 거리 mm (기본: 물체 크기만큼. 띄워야 그림자가 떨어져 보인다)
        spin      : 도는 속도 (초당 라디안)
        """
        lift = size if lift is None else lift
        if kind == "cube":
            mesh = make_cube(size)
        elif kind == "torus":
            mesh = make_torus(size * 0.34, size * 0.16)
        else:
            raise ValueError(f"모르는 물체: {kind}")
        position = self.camera.unproject(canvas_xy, self.plane_z - lift)      # 판보다 lift 만큼 카메라 쪽
        self.objects.append({"mesh": mesh, "position": position, "spin": spin, "kind": kind})

    def draw(self, image: np.ndarray, t: float = 0.0):
        """image(스티칭된 화면, BGR) 위에 모든 물체를 그린다. t(초)에 따라 물체가 돈다. image 를 직접 고친다."""
        placed = []
        for item in self.objects:
            vertices, faces, colors = item["mesh"]
            tilt = (0.6, 0.0, 0.0) if item["kind"] == "cube" else (1.05, 0.0, 0.0)   # 비스듬히 기울여 세 면이 보이게
            turn = rotation(0.0, item["spin"] * t + 0.6, 0.0) @ rotation(*tilt)
            placed.append((vertices @ turn.T + item["position"], faces, colors))
        for vertices, _, _ in placed:          # 그림자를 먼저 모두 그리고
            draw_shadow(image, self.camera, vertices, self.plane_z)
        for vertices, faces, colors in sorted(placed, key=lambda p: -p[0][:, 2].mean()):   # 물체는 먼 것부터
            draw_mesh(image, self.camera, vertices, faces, colors)


def draw_single_camera_view(image: np.ndarray, camera: VirtualCamera, layout: dict):
    """가운데 카메라 한 대가 보는 범위를 점선 사각형으로 표시한다 (그 밖은 다른 8대가 본 영역이다)."""
    width, height = layout["image_size"]
    x0, y0 = (-layout["origin"][0]) * camera.scale + camera.offset[0], (-layout["origin"][1]) * camera.scale + camera.offset[1]
    x1, y1 = x0 + width * camera.scale, y0 + height * camera.scale
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    dash = 26 * max(camera.scale, 0.4)
    for (ax, ay), (bx, by) in zip(corners[:-1], corners[1:]):
        length = float(np.hypot(bx - ax, by - ay))
        for k in range(int(length // (2 * dash)) + 1):
            s, e = k * 2 * dash / length, min((k * 2 * dash + dash) / length, 1.0)
            cv2.line(image, (int(ax + (bx - ax) * s), int(ay + (by - ay) * s)), (int(ax + (bx - ax) * e), int(ay + (by - ay) * e)),
                     (0, 255, 255), max(2, int(4 * camera.scale)), cv2.LINE_AA)
    label = "single camera view (cam 1,1)"
    size = 1.4 * max(camera.scale, 0.45)
    for color, thick in (((0, 0, 0), 5), ((0, 255, 255), 2)):
        cv2.putText(image, label, (int(x0 + 12), int(y0 + 44 * max(camera.scale, 0.45) + 6)), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def find_stitched_panel(frame: np.ndarray) -> tuple[int, int]:
    """"원본 9개 | 스티칭 결과" 화면에서 스티칭 그림이 시작하는 가로 위치를 찾는다. 반환: (x 시작, 가로 폭)

    fast_stitch.side_by_side 는 두 부분 사이에 흰 띠를 둔다. 위에서 아래까지 전부 흰색인 세로줄 중 가장 오른쪽 묶음의 다음이 시작점이다.
    """
    white = (frame.min(axis=2) > 235).mean(axis=0) > 0.97
    columns = np.flatnonzero(white)
    if columns.size == 0:
        return 0, frame.shape[1]
    start = int(columns[-1]) + 1
    return start, frame.shape[1] - start


def default_scene(scene: ArScene, layout: dict, objects: str | None = None):
    """물체를 놓는다. objects 를 주지 않으면 정육면체 하나와 도넛 하나를 가운데 카메라의 시야 밖(아래쪽과 오른쪽)에 놓는다.

    objects 형식: "종류:가로,세로:크기" 를 띄어쓰기로 나열. 가로·세로는 캔버스에서의 위치를 0~1 로 (0,0 = 왼쪽 위).
                 예: "cube:0.22,0.80:62 torus:0.84,0.78:90"
    """
    width, height = layout["canvas_size"]
    if objects:
        for item in objects.split():
            kind, where, size = item.split(":")
            fx, fy = (float(v) for v in where.split(","))
            scene.add(kind, (width * fx, height * fy), size=float(size))
        return
    scene.add("cube", (width * 0.36, height * 0.84), size=62)       # 아래쪽: 아랫줄 카메라들이 본 영역
    scene.add("torus", (width * 0.875, height * 0.55), size=90)     # 오른쪽: 오른쪽 줄 카메라들이 본 영역


def main():
    parser = argparse.ArgumentParser(description="스티칭된 영상 위에 가상 물체 그리기")
    parser.add_argument("mode", choices=["image", "video"])
    parser.add_argument("source", help="image: 스티칭 결과 그림 / video: '원본 9개 | 스티칭 결과' 녹화본")
    parser.add_argument("--layout", required=True, help="layout.json (캔버스 크기와 원점)")
    parser.add_argument("--calibration", required=True, help="stitch.py 의 calibration.json (판까지의 거리를 구하는 데 쓴다)")
    parser.add_argument("--out", help="출력 파일 (기본: output/figures/ar_still.jpg 또는 ar_video.mp4)")
    parser.add_argument("--focal-mm", type=float, default=FOCAL_MM)
    parser.add_argument("--pixel-um", type=float, default=2 * PIXEL_UM, help="이 영상의 픽셀 크기 µm (절반 크기 사본이면 4.8, 원본이면 2.4)")
    parser.add_argument("--annotate", action="store_true", help="가운데 카메라 한 대가 보는 범위를 점선으로 표시")
    parser.add_argument("--objects", help='놓을 물체들 "종류:가로,세로:크기 ..." (가로·세로는 캔버스의 0~1 위치). 예: "cube:0.22,0.80:62 torus:0.84,0.78:90"')
    args = parser.parse_args()

    layout = json.loads(Path(args.layout).read_text(encoding="utf-8"))
    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    # 초점거리(픽셀): 초점을 FOCUS_MM 에 맞췄을 때 렌즈에서 센서까지의 거리 f·s/(s − f) 를 픽셀로 바꾼 값
    focal = args.focal_mm * FOCUS_MM / (FOCUS_MM - args.focal_mm) / (args.pixel_um / 1000.0)
    distance = plane_distance(calibration, focal)
    print(f"초점거리 {focal:.0f}픽셀, 카메라에서 판까지 약 {distance:.0f}mm (이웃 카메라 사이의 영상 이동량으로 계산)")

    if args.mode == "image":
        image = cv2.imdecode(np.fromfile(args.source, np.uint8), cv2.IMREAD_COLOR)
        camera = VirtualCamera.for_stitched(layout, focal, display_width=image.shape[1])
        scene = ArScene(camera, distance)
        default_scene(scene, layout, args.objects)
        scene.draw(image, 0.0)
        if args.annotate:
            draw_single_camera_view(image, camera, layout)
        out = Path(args.out or "output/figures/ar_still.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        S.save_image(out, image)
        print(f"저장 → {out}")
        return

    capture = cv2.VideoCapture(args.source)
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    ok, frame = capture.read()
    if not ok:
        raise SystemExit(f"동영상을 읽을 수 없습니다: {args.source}")
    start, width = find_stitched_panel(frame)
    camera = VirtualCamera.for_stitched(layout, focal, display_width=width, offset=(start, 0.0))
    scene = ArScene(camera, distance)
    default_scene(scene, layout, args.objects)
    out = Path(args.out or "output/figures/ar_video.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
    count = 0
    while ok:
        panel = frame[:, start:]                    # 스티칭 쪽만 잘라서 그 위에 그린다 (왼쪽의 원본 9개는 그대로 둔다)
        scene.camera.offset = (0.0, 0.0)
        scene.draw(panel, count / fps)
        if args.annotate:
            draw_single_camera_view(panel, scene.camera, layout)
        for color, thick in (((0, 0, 0), 5), ((0, 255, 255), 2)):
            cv2.putText(frame, "+ virtual objects", (start + 150, frame.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, thick, cv2.LINE_AA)
        writer.write(frame)
        count += 1
        ok, frame = capture.read()
    writer.release()
    print(f"스티칭 그림의 시작 x = {start}, 폭 {width}픽셀, {count}프레임 → {out}")


if __name__ == "__main__":
    main()
