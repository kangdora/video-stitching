"""
live_stitch.py — 카메라 9대에서 받은 영상을 바로 스티칭해 화면에 띄우는 실시간 화면 (시연용)

═══════════════════════════════════════════════════════════════════════════
 왜 필요한가
═══════════════════════════════════════════════════════════════════════════
 "스티칭된 영상이 화면에서 뚝뚝 끊기면 안 된다"는 요구가 있다. stitch.py 의 합성은 프레임당 수 초가 걸리므로
 fast_stitch.py(지도와 섞는 계수를 미리 만들어 두고 프레임마다 "가져오기 + 더하기"만 하는 합성)를 쓴다.
 이 카메라 PC에서 잰 값 (CPU i9-13950HX, GPU는 냉각 문제로 쓰지 않음):
     카메라 9대에서 받기    원본 3072x2048 : 207ms/세트 (4.8세트/초)
                            2x2 비닝 1536x1024 : 74ms/세트 (13.6세트/초)   ← 병목
     색 복원(비닝 영상 9장) : 11ms
     합성(우리 방식+이음새) : 출력 1920폭 46ms, 1280폭 25ms
 받기가 가장 느리므로, 받기와 합성을 "동시에" 돌려야 받기 속도(초당 약 13세트)까지 낼 수 있다.

═══════════════════════════════════════════════════════════════════════════
 구조
═══════════════════════════════════════════════════════════════════════════
   [받기 스레드]  9대에 "찍어" 명령 → 9장 받기 → "가장 최근 세트" 자리에 덮어쓴다 → 반복
   [메인 스레드]  가장 최근 세트를 가져와 → 색 복원 → 합성 → 화면에 표시 → 반복
 메인 스레드는 밀린 세트를 순서대로 처리하지 않고 항상 "가장 최근 것"만 가져간다.
 (밀린 것을 다 처리하면 화면이 실제보다 점점 늦어진다. 대신 합성이 받기보다 느리면 일부 세트는 건너뛴다)

 9대를 같은 순간에 찍기 위해 소프트웨어 트리거를 쓴다(촬영 명령 9개를 연달아 보낸다).
 명령 9개를 보내는 데 걸린 시간을 "트리거 간격"으로 화면에 표시한다 (9대 촬영 순간의 최대 차이의 어림값).

═══════════════════════════════════════════════════════════════════════════
 캘리브레이션 (둘 중 하나)
═══════════════════════════════════════════════════════════════════════════
 (가) 원본 해상도로 찍은 정지 세트로 만든 calibration.json 을 쓴다 (기본)
        python live_stitch.py -c experiments/real/setA4_e43b5fb/calibration.json --reference data/setA4_plane_f4_nocup
      실시간 프레임은 비닝(절반 크기)으로 받으므로 합성기에 input_scale = 0.5 를 준다 (자동 계산).
      조리개·초점·리그·대상 위치가 그 정지 세트를 찍을 때와 같아야 한다.
 (나) 시작할 때 지금 장면을 한 세트 받아서 그 자리에서 캘리브레이션한다 (비닝 해상도 그대로, 30~40초)
        python live_stitch.py --calibrate-now
      조리개나 초점을 바꾼 뒤, 또는 장면에 물체를 놓은 뒤 우리 방식(sweep)으로 볼 때 편하다.
      실행 중에도 c 키로 "지금 장면으로 다시 캘리브레이션"을 할 수 있다.

 화면: 기본은 결과물 1 화면(왼쪽 원본 9장 3x3 | 오른쪽 스티칭 결과, fast_stitch.side_by_side). --stitched-only 면 결과만.
 키 (영상 창을 클릭한 상태에서):  q/ESC 끝내기,  c 지금 장면으로 다시 캘리브레이션,  v 녹화 시작/멈춤
 카메라 설정(트리거·노출·게인·비닝·크기·화이트밸런스)은 끝낼 때 원래 값으로 되돌린다 (capture_hikrobot.close_camera).
"""

import argparse
import ctypes
import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import stitch as S
from capture_hikrobot import check, close_camera, import_sdk, list_devices, load_profile, open_camera
from fast_stitch import SEAM_SOFTEN, FastStitcher, side_by_side
from live_view import arrange, put_text

GPU_TEMP_LIMIT = 88      # 이 PC는 GPU 냉각이 약하다(종료 온도 약 92°C). CPU와 방열을 같이 쓰므로 GPU 온도로 과열을 감시한다
                         # (이 프로그램은 GPU를 쓰지 않는데도, 열이 쌓이면 바탕화면 표시만으로 82~86°C를 오르내려서 88로 둔다)


# ═══════════════════════════════════════════════════════════════════════════
#  받기 스레드
# ═══════════════════════════════════════════════════════════════════════════

class Grabber(threading.Thread):
    """9대에 촬영 명령을 보내고 9장(Bayer 날것)을 받아 "가장 최근 세트"로 계속 갱신한다."""

    def __init__(self, mv, cams, timeout_ms: int):
        super().__init__(daemon=True)
        self.mv, self.cams, self.timeout_ms = mv, cams, timeout_ms
        self.lock = threading.Lock()
        self.latest = None          # (세트 번호, 9장, 받은 시각)
        self.count = 0
        self.grab_ms = 0.0          # 한 세트 받는 데 걸린 시간 (지수 평균)
        self.trigger_ms = 0.0       # 촬영 명령 9개를 보내는 데 걸린 시간 (지수 평균)
        self.convert_ms = 0.0       # 9장 색 복원 시간 (지수 평균)
        self.error = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()

    def _receive(self, cam) -> np.ndarray:
        frame = self.mv.MV_FRAME_OUT()
        ctypes.memset(ctypes.byref(frame), 0, ctypes.sizeof(frame))
        check(cam.MV_CC_GetImageBuffer(frame, self.timeout_ms), "영상 받기")
        try:
            info = frame.stFrameInfo
            size = info.nWidth * info.nHeight
            # 카메라 버퍼를 numpy 배열로 복사해 온다 (버퍼는 바로 돌려줘야 다음 영상을 받을 수 있다)
            raw = np.frombuffer(ctypes.string_at(frame.pBufAddr, size), np.uint8).reshape(info.nHeight, info.nWidth)
            return raw.copy()
        finally:
            self.cam_free(cam, frame)

    @staticmethod
    def cam_free(cam, frame):
        cam.MV_CC_FreeImageBuffer(frame)

    def run(self):
        try:
            while not self.stop_event.is_set():
                if self.pause_event.is_set():       # 다시 캘리브레이션하는 동안에는 쉰다
                    time.sleep(0.05)
                    continue
                start = time.perf_counter()
                for cam in self.cams:               # 9대에 촬영 명령을 연달아 보낸다
                    check(cam.MV_CC_SetCommandValue("TriggerSoftware"), "촬영 명령")
                triggered = time.perf_counter()
                raws = [self._receive(cam) for cam in self.cams]
                done = time.perf_counter()
                # 색 복원도 이 스레드에서 한다. 이 스레드는 대부분의 시간을 카메라를 기다리며 보내므로,
                # 여기서 하면 메인 스레드(합성·표시)의 일이 그만큼 줄어든다 (OpenCV 는 계산하는 동안 다른 스레드를 막지 않는다)
                frames = [debayer(r) for r in raws]
                converted = time.perf_counter()
                with self.lock:
                    self.count += 1
                    self.latest = (self.count, frames, time.time())
                    a = 0.1 if self.count > 1 else 1.0
                    self.grab_ms += a * ((done - start) * 1000 - self.grab_ms)
                    self.trigger_ms += a * ((triggered - start) * 1000 - self.trigger_ms)
                    self.convert_ms += a * ((converted - done) * 1000 - self.convert_ms)
        except BaseException as e:          # 오류가 나면 메인 스레드가 알 수 있게 남긴다
            self.error = e

    def take_latest(self, after: int):
        """세트 번호가 after 보다 새 세트가 있으면 돌려준다. 없으면 None."""
        with self.lock:
            if self.latest is not None and self.latest[0] > after:
                return self.latest
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  도움 함수
# ═══════════════════════════════════════════════════════════════════════════

def debayer(raw: np.ndarray) -> np.ndarray:
    """카메라의 BayerRG8 날것을 BGR 컬러로 (OpenCV 의 색 복원. 9장에 약 11ms @1536x1024)."""
    return cv2.cvtColor(raw, cv2.COLOR_BayerRGGB2BGR)


def gpu_temperature() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return 0.0


def make_fov(stitcher, args):
    """--fov: 시야 범위는 캘리브레이션에서 한 번만 재고, 프레임마다 테두리와 글자만 그린다 (fast_stitch.py --fov 와 같은 방식).
    화면의 (0, 0)은 캔버스의 (0, 0)이고, 그 점이 가운데 카메라 좌표계에서 layout["origin"] 이다."""
    import fov_compare as F
    layout = stitcher.layout
    fov = F.measure_fov(stitcher.calibration, F.parse_pitch(args.pitch_mm), args.distance_m)
    print(f"   [시야] {F.gain_text(fov)}", flush=True)
    return F, fov, layout["origin"], stitcher.size[0] / layout["canvas_size"][0]


def make_stitcher(calibration, reference_frames, frame_width, args):
    """캘리브레이션과 기준 프레임으로 배치를 만들고 빠른 합성기를 준비한다."""
    print(f"[준비] 배치 계산 ({args.warp}) ...", flush=True)
    start = time.time()
    if getattr(args, "adapt", False):
        # 다른 세트(무늬 많은 평면)로 해 둔 캘리브레이션을 지금 장면에 맞춘다: 호모그래피·밝기는 그대로 두고
        # 이 장면의 시차 범위·기준선·APAP 워핑만 기준 프레임으로 다시 구한다 (stitch.adapt_to_scene)
        calibration = S.adapt_to_scene(calibration, reference_frames, verbose=False)
    layout = S.build_layout(calibration, args.warp, frames=reference_frames, verbose=False)
    input_scale = frame_width / calibration["image_size"][0]     # 실시간 프레임이 캘리브레이션 해상도의 몇 배인가
    stitcher = FastStitcher(layout, reference_frames, args.blend, args.width, input_scale, "cpu",
                            equalize=not getattr(args, "no_equalize", False), soften=args.soften)
    print(f"   준비 {time.time() - start:.1f}초, 출력 {stitcher.size[0]}x{stitcher.size[1]}, input_scale {input_scale:.3f}", flush=True)
    stitcher.layout, stitcher.calibration = layout, calibration      # 가상 물체(--ar)가 캔버스 좌표·판까지의 거리를 구하는 데 쓴다
    return stitcher


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    """살색 화소. 2026-12-03 손 녹화(021834)의 살색: H 10~15, S 83~138, V 64~167.
    판의 주황 줄(H 12~14, S 중간값 178)과 색상이 같아서 채도 150 미만으로 가른다."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 0] < 25) & (hsv[..., 1] > 40) & (hsv[..., 1] < 150) & (hsv[..., 2] > 60)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def make_sphere(diameter: float, around: int = 22, rings: int = 11, color=(40, 150, 255)):
    """공(구) 모양. ar_overlay 의 정육면체·도넛과 같은 형식 (꼭짓점, 면, 면 색). 면은 바깥에서 볼 때 반시계 방향."""
    r = diameter / 2
    top, bottom = [0.0, -r, 0.0], [0.0, r, 0.0]
    vertices = [top]
    for i in range(1, rings):
        theta = np.pi * i / rings
        for j in range(around):
            phi = 2 * np.pi * j / around
            vertices.append([r * np.sin(theta) * np.cos(phi), -r * np.cos(theta), r * np.sin(theta) * np.sin(phi)])
    vertices.append(bottom)
    vertices = np.array(vertices, np.float64)
    idx = lambda i, j: 1 + (i - 1) * around + (j % around)
    faces = []
    for j in range(around):
        faces.append([0, idx(1, j + 1), idx(1, j)])                          # 위쪽 꼭대기 삼각형
        faces.append([len(vertices) - 1, idx(rings - 1, j), idx(rings - 1, j + 1)])   # 아래쪽 꼭대기 삼각형
    for i in range(1, rings - 1):
        for j in range(around):
            faces.append([idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)])
    fixed = []
    for face in faces:                       # 바깥쪽을 향하도록 방향을 맞춘다 (뒷면 제거가 바깥 방향을 기준으로 하므로)
        c = vertices[face]
        normal = np.cross(c[1] - c[0], c[2] - c[0])
        fixed.append(face if normal @ c.mean(axis=0) > 0 else face[::-1])
    return vertices, fixed, [color] * len(fixed)


class LiveAR:
    """실시간 스티칭 화면에 가상 물체 하나를 띄운다 (ar_overlay.py 의 가상 카메라·물체를 그대로 쓴다).

    손(살색)이 물체가 보이는 자리에 들어오면 "잡은" 것으로 보고 물체 둘레를 빛나게 하고 빨리 돌린다.
    ※ 실제 손이 가상 물체를 가리지는 못한다(프레임마다 깊이를 구하지 않으므로). 물체는 늘 손 위에 그려진다.
    """

    SKIN_FRACTION = 0.12        # 물체 둘레 원 안에서 살색 화소가 이 비율을 넘으면 "닿음"

    def __init__(self, stitcher, args):
        import ar_overlay as AR
        layout, calibration = stitcher.layout, stitcher.calibration
        pixel_um = AR.PIXEL_UM * 3072 / calibration["image_size"][0]     # 캘리브레이션 영상의 픽셀 크기
        focal = AR.FOCAL_MM / (pixel_um / 1000.0)
        self.camera = AR.VirtualCamera.for_stitched(layout, focal, display_width=stitcher.size[0])
        self.plane = AR.plane_distance(calibration, focal)
        self.scene = AR.ArScene(self.camera, self.plane)
        fx, fy = (float(v) for v in args.ar_pos.split(","))
        width, height = layout["canvas_size"]
        if args.ar_object == "sphere":       # 공: 돌지 않고, 손이 닿으면 색이 바뀐다
            lift = args.ar_size if args.ar_lift is None else args.ar_lift
            position = self.camera.unproject((width * fx, height * fy), self.plane - lift)
            self.sphere_colors = (make_sphere(args.ar_size)[2], make_sphere(args.ar_size, color=(90, 230, 90))[2])
            self.scene.objects.append({"mesh": make_sphere(args.ar_size), "position": position, "spin": 0.0, "kind": "sphere"})
        else:
            self.scene.add(args.ar_object, (width * fx, height * fy), size=args.ar_size, lift=args.ar_lift)
        item = self.scene.objects[0]
        self.base_spin = item["spin"]
        u, v = self.camera.project(item["position"][None])[0]
        self.center = (int(u), int(v))
        self.radius = int(focal * args.ar_size / item["position"][2] * self.camera.scale * 0.9) + 8
        # 고리 반지름: 공은 화면에 보이는 반지름의 1.3배, 다른 물체는 판정 원과 같게
        self.ring = (int(focal * args.ar_size / 2 / item['position'][2] * self.camera.scale * 1.3) + 6
                     if args.ar_object == 'sphere' else int(self.radius * 1.05))
        self.touched = False
        self.occlude = bool(getattr(args, "ar_occlude", False))
        print(f"[AR] 판까지 {self.plane:.0f}mm, 물체 {args.ar_object} {args.ar_size:g}mm, 판 앞 "
              f"{args.ar_size if args.ar_lift is None else args.ar_lift:g}mm, 화면 위치 {self.center}, 반지름 {self.radius}px", flush=True)

    def draw(self, image: np.ndarray, t: float):
        x, y, r = *self.center, self.radius
        y0, y1, x0, x1 = max(0, y - r), min(image.shape[0], y + r), max(0, x - r), min(image.shape[1], x + r)
        skin = skin_mask(image[y0:y1, x0:x1])
        disk = np.zeros(skin.shape, np.uint8)
        cv2.circle(disk, (x - x0, y - y0), r, 1, -1)
        fraction = float((skin & (disk > 0)).sum()) / max(int(disk.sum()), 1)
        self.touched = fraction > self.SKIN_FRACTION
        self.scene.objects[0]["spin"] = self.base_spin * (5.0 if self.touched else 1.0)
        if self.scene.objects[0]["kind"] == "sphere":
            v, f, _ = self.scene.objects[0]["mesh"]
            self.scene.objects[0]["mesh"] = (v, f, self.sphere_colors[1 if self.touched else 0])
        if self.occlude:      # 그리기 전의 손 부분을 기억해 둔다 (물체 그림자가 떨어지는 오른쪽 아래까지 넉넉히)
            m = int(r * 1.6)
            ry0, ry1, rx0, rx1 = max(0, y - m), min(image.shape[0], y + m), max(0, x - m), min(image.shape[1], x + m)
            before = image[ry0:ry1, rx0:rx1].copy()
            hand = skin_mask(before)
        if self.touched:      # 손이 닿았을 때: 물체 둘레에 빛나는 고리
            g = self.ring + max(6, self.ring // 6)          # 고리 둘레만 섞는다 (화면 전체를 섞으면 느리다)
            gy0, gy1, gx0, gx1 = max(0, y - g), min(image.shape[0], y + g), max(0, x - g), min(image.shape[1], x + g)
            roi = image[gy0:gy1, gx0:gx1]
            glow = roi.copy()
            cv2.circle(glow, (x - gx0, y - gy0), self.ring, (80, 255, 120), max(6, self.ring // 6), cv2.LINE_AA)
            cv2.addWeighted(glow, 0.55, roi, 0.45, 0, dst=roi)
        self.scene.draw(image, t)
        if self.occlude:
            # 눈속임 가림(--ar-occlude): 살색 화소에는 물체를 그리지 않아 손이 물체 앞에 있는 것처럼 보이게 한다.
            # 깊이를 잰 가림이 아니라 "손은 늘 물체 앞에 있다"고 가정한 것이다.
            region = image[ry0:ry1, rx0:rx1]
            region[hand] = before[hand]


def calibrate_now(frames, out_dir: Path):
    """지금 받은 9장으로 그 자리에서 캘리브레이션한다. 9장과 결과를 out_dir 에 남긴다(재현할 수 있게)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, frame in enumerate(frames):
        S.save_image(out_dir / f"cam_{k // S.GRID_COLS}_{k % S.GRID_COLS}.png", frame)
    calibration, _ = S.run_calibration(frames, "sift", None, verbose=True)
    (out_dir / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    print(f"   캘리브레이션 저장 → {out_dir}", flush=True)
    return calibration


# ═══════════════════════════════════════════════════════════════════════════
#  메인
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="9대 카메라 실시간 스티칭 화면")
    parser.add_argument("-c", "--calibration", help="정지 세트로 만든 calibration.json (주지 않으면 --calibrate-now 필요)")
    parser.add_argument("--reference", help="그 캘리브레이션을 만든 정지 세트 폴더 (cam_행_열.png 9장)")
    parser.add_argument("--calibrate-now", action="store_true", help="시작할 때 지금 장면으로 캘리브레이션")
    parser.add_argument("--adapt", action="store_true",
                        help="-c 의 캘리브레이션이 다른 장면(평면 세트)으로 만든 것일 때: --reference 장면에 맞춰 시차 범위 등만 다시 구한다"
                             " (sweep/apap 에서 필요. 호모그래피는 그대로)")
    parser.add_argument("--warp", default="homography", choices=["homography", "apap", "sweep"])
    parser.add_argument("--blend", default="feather", choices=["seam", "feather"],
                        help="feather(기본) = 겹친 곳 전체를 가중 평균 → 카메라 사이 밝기 단차가 안 보인다(2026-12-03 녹화 021834). "
                             "seam = 이음새 근처만 섞어 조금 빠르지만 살색 같은 중간 밝기에서 네모난 단차가 보인다")
    parser.add_argument("--soften", type=float, default=SEAM_SOFTEN,
                        help="--blend seam 일 때 이음새 경계를 섞는 폭(출력 픽셀 σ, 기본 4). 크게 하면 seam 과 feather 의 중간")
    parser.add_argument("--width", type=int, default=1280, help="출력(화면) 가로 픽셀 수")
    parser.add_argument("--binning", type=int, default=2, choices=[1, 2], help="카메라 비닝 (2 = 가로세로 절반 크기로 받기)")
    parser.add_argument("--exposure-us", type=float, default=18000.0,
                        help="노출 시간(마이크로초). 9대에 똑같이. 2x2 비닝은 4화소를 더하므로 원본 해상도 노출(72ms)의 1/4 인 18ms. "
                             "35ms 면 흰 판이 255 에서 잘려 얼룩이 생긴다")
    parser.add_argument("--gain-db", type=float, default=0.0)
    parser.add_argument("--timeout-ms", type=int, default=3000)
    parser.add_argument("--duration", type=float, default=0, help="이 시간(초)이 지나면 자동으로 끝낸다 (0 = 키로 끝낼 때까지)")
    parser.add_argument("--record", type=float, default=0, help="시작 3초 뒤부터 이 시간(초)만큼 화면을 녹화한다 (0 = 녹화 안 함, v 키로도 가능)")
    parser.add_argument("--save-raw", action="store_true",
                        help="녹화하는 동안 카메라 9대의 원본(색 복원만 한 프레임)을 JPEG 로 따로 저장한다 (<run_dir>/raw/NNNN/cam_행_열.jpg). 나중에 시간을 들여 다시 합치는(후처리) 용도. 녹화 영상의 n 번째 프레임 = raw/n")
    parser.add_argument("--record-delay", type=float, default=3.0,
                        help="화면이 뜬 뒤 녹화를 시작할 때까지 기다리는 시간(초). 화면에 카운트다운이 나온다")
    parser.add_argument("--out", default="experiments/live", help="녹화·기록을 저장할 폴더")
    parser.add_argument("--no-window", action="store_true", help="창을 띄우지 않고 속도만 잰다")
    parser.add_argument("--no-equalize", action="store_true",
                        help="기준 프레임으로 카메라별 밝기·색을 맞추는 보정(fast_stitch equalize)을 끈다. "
                             "보정을 쓰려면 기준 프레임이 실시간과 같은 노출·조리개로 찍힌 지금 장면이어야 한다")
    parser.add_argument("--stitched-only", action="store_true",
                        help="스티칭 결과만 띄운다 (기본은 결과물 1 화면: 왼쪽 원본 9장 3x3 | 오른쪽 스티칭 결과)")
    parser.add_argument("--ar", action="store_true",
                        help="스티칭 결과에 가상 물체 하나를 띄운다 (ar_overlay.py). 손이 닿으면 물체 둘레가 빛나고 빨리 돈다")
    parser.add_argument("--ar-object", default="cube", choices=["cube", "torus", "sphere"],
                        help="가상 물체 모양 (sphere = 공: 돌지 않고 손이 닿으면 초록으로 바뀐다)")
    parser.add_argument("--ar-size", type=float, default=70.0, help="가상 물체 크기 mm (정육면체 한 변 / 도넛 바깥지름)")
    parser.add_argument("--ar-pos", default="0.5,0.5", help="물체 위치: 스티칭 화면의 가로,세로 비율 (0.5,0.5 = 가운데)")
    parser.add_argument("--ar-lift", type=float, help="판 앞으로 띄우는 거리 mm (기본: 물체 크기)")
    parser.add_argument("--ar-occlude", action="store_true",
                        help="손(살색)이 있는 화소에는 물체를 그리지 않아 손이 물체 앞에 있는 것처럼 보이게 한다 (깊이를 쓴 가림이 아니라 손은 늘 앞에 있다고 가정한 눈속임)")
    parser.add_argument("--fov", action="store_true",
                        help="스티칭 화면 위에 가운데 카메라 1대의 범위(노랑)와 통합 영상의 범위(초록), 시야각과 배율을 그린다 (fov_compare.py)")
    parser.add_argument("--pitch-mm", help="--fov 용: 이웃 카메라의 간격 mm ('105' 또는 '가로,세로')")
    parser.add_argument("--distance-m", type=float, help="--fov 용: 장면까지 줄자로 잰 거리 m")
    parser.add_argument("--sdk-path")
    parser.add_argument("--profile", help="카메라별 색 비율 프로필(JSON). 9대의 색·밝기를 카메라 안에서 맞춘다")
    args = parser.parse_args()
    args.profile_data = load_profile(args.profile)
    if not args.calibrate_now and not (args.calibration and args.reference):
        raise SystemExit("-c 와 --reference 를 주거나 --calibrate-now 를 주세요.")
    args.trigger = "software"

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    mv = import_sdk(args.sdk_path)
    if hasattr(mv.MvCamera, "MV_CC_Initialize"):
        mv.MvCamera.MV_CC_Initialize()
    cams, grabber, writer = [], None, None
    try:
        devices = list_devices(mv)
        if len(devices) != S.NUM_CAMS:
            raise SystemExit(f"카메라가 {len(devices)}대 보입니다 ({S.NUM_CAMS}대 필요)")
        slots = arrange(devices)                                # cameras.json 의 [행, 열] 배치
        order = [slots[p] for p in sorted(slots)]               # (0,0), (0,1), ... = 합성기의 카메라 순서
        cams = [open_camera(mv, d, args) for d in order]        # 열 때 원래 설정을 기억해 둔다
        for cam in cams:                                        # 비닝은 촬영 대기 중에는 못 바꾼다 → 잠깐 멈추고 바꾼다
            cam.MV_CC_StopGrabbing()
            check(cam.MV_CC_SetEnumValue("BinningHorizontal", args.binning), "가로 비닝")
            check(cam.MV_CC_SetEnumValue("BinningVertical", args.binning), "세로 비닝")
            check(cam.MV_CC_StartGrabbing(), "촬영 대기 시작")

        grabber = Grabber(mv, cams, args.timeout_ms)
        grabber.start()
        while grabber.take_latest(0) is None:                   # 첫 세트를 기다린다
            if grabber.error:
                raise grabber.error
            time.sleep(0.01)
        grabber.pause_event.set()           # 준비(배치 계산)하는 동안에는 받기를 쉬게 해서 CPU를 준비에 몰아준다
        _, first, _ = grabber.take_latest(0)
        frame_w = first[0].shape[1]

        if args.calibrate_now:
            calibration = calibrate_now(first, run_dir / "calibration_now")
            reference = first
        else:
            calibration = S.load_calibration(args.calibration)
            reference = [S.read_first_frame(p) for p in S.find_camera_files(args.reference)]
            S.check_frame_size(reference[0], calibration)
        stitcher = make_stitcher(calibration, reference, frame_w, args)
        ar = LiveAR(stitcher, args) if args.ar else None
        fov = make_fov(stitcher, args) if args.fov else None
        ar_start = time.time()
        grabber.pause_event.clear()

        window = "live stitch  (q: quit  c: recalibrate  v: record)"
        if not args.no_window:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            try:                              # 다른 창에 가려지지 않게 맨 앞에 둔다 (촬영하는 사람이 화면을 보며 움직이도록)
                cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
            except Exception:
                pass
            cv2.resizeWindow(window, stitcher.size[0], stitcher.size[1])

        # 단계별 시간 (지수 평균, ms)
        t_conv = t_stitch = t_compose = t_show = 0.0
        shown, seq, fps = 0, 0, 0.0
        fps_start, fps_count = time.perf_counter(), 0
        started = time.time()
        # 녹화는 시작 3초 뒤부터 (그때까지 잰 초당 프레임을 동영상의 재생 속도로 쓴다)
        record_from = started + args.record_delay if args.record > 0 else 0
        record_until = 0
        last_temp_check, temp = 0.0, 0.0
        raw_pool, raw_index = None, []
        if args.save_raw:
            from concurrent.futures import ThreadPoolExecutor
            raw_pool = ThreadPoolExecutor(max_workers=6)      # JPEG 저장은 다른 스레드들이 한다 (cv2 는 이 동안 GIL 을 놓는다)
        log = []

        while True:
            if grabber.error:
                raise grabber.error
            item = grabber.take_latest(seq)
            if item is None:
                time.sleep(0.001)
                continue
            seq, frames, received_at = item      # 받기 스레드에서 색 복원까지 끝난 9장

            t1 = time.perf_counter()
            panorama = stitcher.stitch(frames)
            if ar is not None or fov is not None:
                panorama = panorama.copy()           # 합성기 안의 버퍼를 건드리지 않게
            if ar is not None:
                ar.draw(panorama, time.time() - ar_start)
            if fov is not None:
                F, fov_data, fov_origin, fov_scale = fov
                F.draw_fov(panorama, fov_data, fov_origin, fov_scale)
            t2 = time.perf_counter()
            # 결과물 1 화면: 왼쪽 원본 9장(3x3, 보정 전 그대로) | 오른쪽 스티칭 결과
            canvas = panorama if args.stitched_only else side_by_side(frames, panorama)
            t2b = time.perf_counter()

            a = 0.1 if shown else 1.0
            t_conv = grabber.convert_ms
            t_stitch += a * ((t2 - t1) * 1000 - t_stitch)
            t_compose += a * ((t2b - t2) * 1000 - t_compose)
            fps_count += 1
            if time.perf_counter() - fps_start >= 1.0:
                fps = fps_count / (time.perf_counter() - fps_start)
                fps_start, fps_count = time.perf_counter(), 0
            lag_ms = (time.time() - received_at) * 1000
            if time.time() - last_temp_check > 2:
                temp, last_temp_check = gpu_temperature(), time.time()
                log.append({"t": round(time.time() - started, 1), "fps": round(fps, 2), "grab_ms": round(grabber.grab_ms, 1),
                            "grab_sets_per_s": round(grabber.count / (time.time() - started), 2),
                            "trigger_ms": round(grabber.trigger_ms, 2), "convert_ms": round(t_conv, 1),
                            "stitch_ms": round(t_stitch, 1), "compose_ms": round(t_compose, 1),
                            "show_ms": round(t_show, 1), "lag_ms": round(lag_ms),
                            "gpu_temp_C": temp})
                if temp >= GPU_TEMP_LIMIT:
                    print(f"[중단] GPU 온도 {temp:.0f}°C (한도 {GPU_TEMP_LIMIT}°C) — 과열 방지", flush=True)
                    break

            # 녹화: 화면에 나가는 그림 그대로 (속도 등 글자 표시는 넣지 않는다)
            if record_from and time.time() >= record_from and writer is None:
                record_until, record_from = time.time() + args.record, 0
            if record_until and writer is None:
                even = (canvas.shape[1] // 2 * 2, canvas.shape[0] // 2 * 2)
                rec_path = run_dir / "live_stitch.mp4"
                rec_fps = round(fps, 1) if fps > 1 else 10.0       # 실제로 나오는 초당 프레임으로 저장해야 재생 속도가 맞다
                writer = cv2.VideoWriter(str(rec_path), cv2.VideoWriter_fourcc(*"mp4v"), rec_fps, even)
                print(f"[녹화] 시작 → {rec_path} ({rec_fps} fps)", flush=True)
            if writer is not None:
                writer.write(canvas[:canvas.shape[0] // 2 * 2, :canvas.shape[1] // 2 * 2])
                if raw_pool is not None:
                    n_raw = len(raw_index)
                    raw_index.append({"frame": n_raw, "received_at": received_at})
                    for (r, c), image in zip(sorted(slots), frames):
                        path = run_dir / "raw" / f"{n_raw:04d}" / f"cam_{r}_{c}.jpg"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        raw_pool.submit(cv2.imwrite, str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if record_until and time.time() > record_until:
                    writer.release(); writer = None; record_until = 0
                    print("[녹화] 끝", flush=True)

            t3 = time.perf_counter()
            if not args.no_window:
                if shown == 0:            # 창 크기: 화면에 들어가도록 가로 1900픽셀 이내로 (비율 유지)
                    scale = min(1.0, 1900 / canvas.shape[1])
                    cv2.resizeWindow(window, int(canvas.shape[1] * scale), int(canvas.shape[0] * scale))
                view = canvas.copy()
                text_x = canvas.shape[1] - panorama.shape[1] + 10     # 글자는 스티칭 결과 쪽 위에 쓴다
                lines = [f"{fps:4.1f} fps   ({args.warp}+{args.blend}, {stitcher.size[0]}x{stitcher.size[1]}, binning {args.binning})",
                         f"grab {grabber.grab_ms:4.0f} ms ({grabber.count / max(time.time() - started, 1e-6):4.1f} sets/s)   "
                         f"trigger spread {grabber.trigger_ms:4.1f} ms",
                         f"convert {t_conv:4.0f}  stitch {t_stitch:4.0f}  compose {t_compose:4.0f}  show {t_show:4.0f} ms   "
                         f"lag {lag_ms:4.0f} ms",
                         f"GPU {temp:.0f}C   exposure {args.exposure_us / 1000:.0f} ms   gain {args.gain_db:.0f} dB"
                         + ("   REC" if writer is not None else "")]
                for i, text in enumerate(lines):
                    put_text(view, text, (text_x, 28 + 26 * i), (0, 255, 255) if i == 0 else (255, 255, 255), 0.65)
                if record_from:                       # 녹화 전 카운트다운 (녹화 파일에는 안 들어간다)
                    left = record_from - time.time()
                    label = f"REC in {left:3.1f}s"
                    cx = text_x + panorama.shape[1] // 2 - 140
                    cv2.putText(view, label, (cx, view.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
                    cv2.putText(view, label, (cx, view.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3, cv2.LINE_AA)
                elif writer is not None:
                    cv2.circle(view, (text_x + panorama.shape[1] - 40, 40), 14, (0, 0, 255), -1)
                cv2.imshow(window, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("c"):       # 지금 장면으로 다시 캘리브레이션 (그동안 화면은 멈춘다)
                    grabber.pause_event.set()
                    calibration = calibrate_now(frames, run_dir / datetime.now().strftime("recal_%H%M%S"))
                    stitcher = make_stitcher(calibration, frames, frames[0].shape[1], args)
                    ar = LiveAR(stitcher, args) if args.ar else None
                    fov = make_fov(stitcher, args) if args.fov else None
                    grabber.pause_event.clear()
                if key == ord("v"):
                    if writer is None:
                        record_until = time.time() + 3600
                    else:
                        writer.release(); writer = None; record_until = 0
                        print("[녹화] 끝", flush=True)
            t_show += a * ((time.perf_counter() - t3) * 1000 - t_show)
            shown += 1
            if args.duration and time.time() - started > args.duration:
                break

        if raw_pool is not None:
            raw_pool.shutdown(wait=True)
            (run_dir / "raw" / "index.json").write_text(json.dumps({"frames": raw_index, "note": "n 번째 = live_stitch.mp4 의 n 번째 프레임. 각 폴더에 9대(2x2 비닝, 색 복원, 카메라 색 프로필 적용) JPEG 92"}, indent=1), encoding="utf-8")
            print(f"[원본] {len(raw_index)}세트 저장 → {run_dir / 'raw'}", flush=True)
        summary = {"frames_shown": shown, "sets_grabbed": grabber.count, "seconds": round(time.time() - started, 1),
                   "args": {k: v for k, v in vars(args).items()}, "log": log}
        (run_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[끝] 화면 {shown}장, 받은 세트 {grabber.count}개, {summary['seconds']}초 → 기록 {run_dir / 'stats.json'}", flush=True)
    finally:
        if grabber is not None:
            grabber.stop_event.set()
            grabber.join(timeout=5)
        if writer is not None:
            writer.release()
        for cam in cams:
            close_camera(cam)            # 트리거·노출·게인·비닝·크기·화이트밸런스를 원래 값으로
        cv2.destroyAllWindows()
        if hasattr(mv.MvCamera, "MV_CC_Finalize"):
            mv.MvCamera.MV_CC_Finalize()


if __name__ == "__main__":
    main()
