"""
fast_stitch.py — 화면에 끊김 없이 보여 주기 위한 빠른 합성

═══════════════════════════════════════════════════════════════════════════
 왜 따로 필요한가
═══════════════════════════════════════════════════════════════════════════

 stitch.py 의 합성은 "가장 좋은 한 장"을 만드는 용도다. 3072x2048 카메라 9대면 결과가 약 2,500만 화소이고,
 프레임마다 CPU로 약 4초가 걸린다. 소명서에 넣을 그림에는 맞지만, 화면에 영상으로 틀면 뚝뚝 끊긴다.

 화면에 보여 줄 때는 사정이 다르다.
   - 모니터는 가로 2천~4천 픽셀이다. 2,500만 화소를 다 계산해도 화면에는 줄여서 나간다.
     → 처음부터 "화면에 나갈 크기"로만 계산하면 일의 양이 10분의 1 이하로 준다.
   - 카메라는 리그에 고정돼 있으므로 "결과의 각 픽셀이 어느 카메라의 어느 좌표에서 오는가"는 프레임마다 같다.
     → 그 대응표(지도)와 섞는 비율을 한 번만 계산해 두면, 프레임마다 할 일은
        "표대로 픽셀 가져오기 + 비율대로 더하기" 두 가지뿐이다. 특징점도, 이음새 찾기도, 피라미드도 없다.

 이 두 가지 일은 픽셀마다 독립적이고 단순해서 GPU가 가장 잘하는 종류의 계산이다.
 그래서 같은 계산을 CPU(OpenCV)와 GPU(PyTorch) 두 가지로 할 수 있게 했다 (--device).

═══════════════════════════════════════════════════════════════════════════
 정확도는 그대로인가
═══════════════════════════════════════════════════════════════════════════

 정렬(어느 픽셀이 어디로 가는가)은 stitch.py 가 만든 배치(layout)를 그대로 줄여서 쓴다.
 호모그래피든 APAP든 우리 방식(sweep)이든 똑같이 적용된다. 달라지는 것은 두 가지다.
   - 해상도: 화면 크기로 줄어든다.
   - 섞는 방식: 멀티밴드(주파수 대역별) 대신 "이음새로 나눈 담당 구역의 경계를 몇 픽셀 폭으로 부드럽게" 섞는다.
     비네팅과 밝기 보정이 되어 있으면 눈으로 구별하기 어렵다.

 우리 방식의 시차 지도와 이음새는 기준 프레임에서 한 번 만든 것을 계속 쓴다.
 튀어나온 물체가 영상 도중에 움직이면 그 주변은 어긋난다 (stitch.py 의 동영상 합성과 같은 한계).

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    python make_figures.py data/images                      # 먼저 캘리브레이션 (calibration.json 이 생긴다)
    python fast_stitch.py data/video                        # CPU, 화면 크기로 합성 → output/fast.mp4, 속도 출력
    python fast_stitch.py data/video --device cuda          # GPU로
    python fast_stitch.py data/video --show                 # 합성하면서 창에 띄워 보기 (q 로 종료)
    python fast_stitch.py data/video --compare --show       # 왼쪽에 원본 9개(3x3), 오른쪽에 스티칭 결과를 나란히
                                                            #   → 결과물 1 "원본 영상 vs 스티칭된 영상"의 화면
    python fast_stitch.py data/video --width 1280 --warp homography --blend feather
    python fast_stitch.py data/video --soften 16            # 이음새 경계를 더 넓게 섞는다 (밝기 단차가 보일 때)

 다른 코드에서 쓸 때 (예: 카메라에서 받은 프레임을 바로 화면에 띄우는 프로그램):
    stitcher = FastStitcher(layout, 기준_프레임_9장, width=1920, device="cuda")
    while True:
        화면 = stitcher.stitch(프레임_9장)      # BGR uint8
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import stitch as S

SEAM_SOFTEN = 4.0   # 이음새 경계를 부드럽게 하는 폭의 기본값 (출력 픽셀 단위의 가우시안 σ). --soften 으로 바꿀 수 있다
TONE_LIMIT = (0.7, 1.4)   # 밝기 맞추기에서 허용하는 배율의 범위 (이보다 크게 다르면 밝기 문제가 아니라 내용이 다른 것이다)
FIXED_ONE = 1024    # CPU 경로에서 계수 1.0 을 나타내는 정수 (고정소수점의 단위)


class FastStitcher:
    """배치(layout)를 화면 크기로 줄여 두고, 프레임마다 "가져오기 + 더하기"만 하는 합성기."""

    def __init__(self, layout: dict, reference_frames: list[np.ndarray], blend: str = "seam",
                 width: int = 1920, input_scale: float = 1.0, device: str = "cpu", equalize: bool = True,
                 soften: float = SEAM_SOFTEN):
        """
        layout           : stitch.build_layout() 의 결과 (정렬 방식은 무엇이든 된다)
        reference_frames : 기준 프레임 9장. 이음새(카메라별 담당 구역)를 찾는 데 한 번 쓴다
        blend            : "seam" = 이음새로 구역을 나누고 경계만 부드럽게 / "feather" = 겹친 곳 전체를 가중 평균
        width            : 출력 그림의 가로 픽셀 수 (화면 크기에 맞춘다)
        input_scale      : stitch() 에 넣을 프레임이 캘리브레이션 때 해상도의 몇 배인가.
                           카메라에서 절반 크기로 받아 오면 0.5 를 준다 (그만큼 전송·변환이 빨라진다)
        device           : "cpu" 또는 "cuda" (GPU. PyTorch 가 설치되어 있어야 한다)
        equalize         : 기준 프레임으로 카메라들의 밝기·색을 서로 맞춘다 (_equalize 설명 참고)
        soften           : blend="seam" 일 때 이음새 경계를 섞는 폭 (출력 픽셀 단위의 가우시안 σ. 섞이는 띠의 전체 폭은 약 4σ).
                           좁으면(기본 4) 어긋난 물체가 두 겹으로 보이는 범위가 좁지만, 카메라끼리 밝기가 몇 %만 달라도
                           경계가 계단처럼 보인다. 넓히면(16~32) 밝기 단차가 완만한 기울기로 바뀌어 눈에 덜 띄고,
                           대신 그 띠 안에서는 두 카메라가 섞이므로 어긋난 물체가 두 겹으로 보일 수 있다.
                           (실제 카메라의 실시간 화면에서, 기준 프레임에 없던 팔 위에 카메라 경계를 따라
                            네모난 밝기 단차가 보여서 넣은 조절값이다. seam 과 feather 의 중간을 고를 수 있다.
                            다만 그 장면에서 16, 32 로 시험한 결과는 "경계가 덜 날카로워질 뿐 곧은 선은 여전히 보인다"였다.
                            단차가 안 보인 것은 blend="feather" 뿐이었다. 밝기 차이 자체를 없애는 값은 아니라는 뜻이다.)
        """
        canvas_w, canvas_h = layout["canvas_size"]
        scale = min(1.0, width / canvas_w)                       # 캔버스 → 출력의 축소 비율
        self.size = (int(np.ceil(canvas_w * scale)), int(np.ceil(canvas_h * scale)))   # (가로, 세로)
        self.input_scale = input_scale
        self.device = device

        # (1) 카메라별 "몫": 겹친 곳에서 어느 카메라의 색을 얼마나 쓸 것인가 (원본 크기의 ROI 배열)
        if blend == "seam":
            # 이음새는 기준 프레임으로 한 번만 찾는다. 그 뒤로는 같은 경계를 계속 쓴다.
            if layout["seam_masks"] is None:
                layout["seam_masks"] = S.find_seams(S.warp_all(reference_frames, layout), layout)
            shares = [mask.astype(np.float32) / 255 for mask in layout["seam_masks"]]
        elif blend == "feather":
            shares = [cam["weight"] for cam in layout["cameras"]]
        else:
            raise SystemExit(f"모르는 블렌딩 방식: {blend} (seam 또는 feather)")

        # (2) 카메라마다 지도와 몫을 출력 크기로 줄인다
        self.cams = []
        total = np.zeros((self.size[1], self.size[0]), np.float32)   # 픽셀마다 몫의 합 (나중에 합이 1이 되게 나눈다)
        for cam, share in zip(layout["cameras"], shares):
            # 이 카메라의 ROI가 출력 그림에서 차지하는 범위 (정수 픽셀)
            x0, y0 = int(np.floor(cam["x"] * scale)), int(np.floor(cam["y"] * scale))
            x1 = min(int(np.ceil((cam["x"] + cam["w"]) * scale)), self.size[0])
            y1 = min(int(np.ceil((cam["y"] + cam["h"]) * scale)), self.size[1])
            # 출력 픽셀 하나하나가 "원본 크기 ROI 배열"의 어느 좌표에 해당하는가.
            # 픽셀의 중심끼리 맞춘다: 출력 픽셀 i의 중심 (i + 0.5) 는 캔버스에서 (i + 0.5) / scale 이다.
            # 9대 모두 같은 식을 쓰므로 카메라끼리 반 픽셀도 어긋나지 않는다.
            gx, gy = np.meshgrid((np.arange(x0, x1, dtype=np.float32) + 0.5) / scale - 0.5 - cam["x"],
                                 (np.arange(y0, y1, dtype=np.float32) + 0.5) / scale - 0.5 - cam["y"])

            def shrink(array, border=cv2.BORDER_CONSTANT):   # 원본 크기 ROI 배열에서 위 좌표의 값을 읽어 온다
                return cv2.remap(array, gx, gy, cv2.INTER_LINEAR, borderMode=border)

            # 지도: 출력 픽셀 → 카메라 원본 영상의 좌표
            if cam["map"] is None:
                # 호모그래피: 지도가 따로 없으므로 행렬의 역변환을 직접 계산한다 (ROI 좌표 → 원본 좌표)
                Hi = np.linalg.inv(cam["H_roi"]).astype(np.float32)
                denom = Hi[2, 0] * gx + Hi[2, 1] * gy + Hi[2, 2]
                map_x = (Hi[0, 0] * gx + Hi[0, 1] * gy + Hi[0, 2]) / denom
                map_y = (Hi[1, 0] * gx + Hi[1, 1] * gy + Hi[1, 2]) / denom
            else:
                # APAP, 우리 방식: 이미 만들어 둔 지도를 줄인다 (지도는 매끄럽게 변하므로 사이 값을 보간해도 된다)
                map_x = shrink(cam["map"][0], cv2.BORDER_REPLICATE)
                map_y = shrink(cam["map"][1], cv2.BORDER_REPLICATE)

            valid = shrink(cam["weight"]) > 0.005            # 이 카메라의 영상이 실제로 있는 곳
            weight = shrink(share) * valid
            if blend == "seam":
                # 담당 구역의 경계가 칼같이 끊기면 밝기가 조금만 달라도 선이 보인다 → 몇 픽셀 폭으로 흐리게
                weight = cv2.GaussianBlur(weight, (0, 0), max(float(soften), 0.1)) * valid
                # 줄이는 과정에서 "아무도 맡지 않은" 픽셀이 생기면 검은 점이 된다. 그런 곳에서만 효과가 나도록,
                # 영상이 있는 모든 카메라에 아주 작은 몫을 깔아 둔다 (담당 카메라가 있는 곳에서는 무시될 만큼 작다).
                weight = weight + 1e-4 * shrink(cam["weight"]) * valid
            total[y0:y1, x0:x1] += weight
            self.cams.append({"box": (x0, y0, x1, y1), "map_x": map_x, "map_y": map_y, "weight": weight,
                              "feather": shrink(cam["weight"]) * valid,   # 가장자리에서 먼 정도 (밝기 맞추기에서 쓴다)
                              "flat": shrink(cam["flat"], cv2.BORDER_REPLICATE), "gain": np.asarray(cam["gain"], np.float32)})

        # (2-2) 카메라들의 밝기·색을 서로 맞추는 지도 (카메라마다 [h, w, 3], 없으면 1)
        if equalize:
            self._equalize(reference_frames)

        # (3) 프레임마다 곱할 계수를 미리 하나로 합쳐 둔다:
        #     계수 = (몫 ÷ 몫의 합) × 비네팅 보정 × 카메라별 색 배율 × 밝기 맞춤 지도      → [h, w, 3]
        #     이렇게 해 두면 프레임마다 할 일이 "가져온 픽셀 × 계수"를 더하는 것 하나로 끝난다.
        for cam in self.cams:
            x0, y0, x1, y1 = cam["box"]
            share = cam["weight"] / np.maximum(total[y0:y1, x0:x1], 1e-6)
            # 이 카메라의 몫이 0이 아닌 부분만 남긴다. 이음새 방식에서는 카메라마다 자기 담당 구역만 쓰이는데,
            # ROI는 그보다 훨씬 넓어서(이웃과 겹치는 부분 전부) 그대로 두면 쓰이지도 않을 픽셀을 가져오느라 시간을 쓴다.
            # ("0이 아닌"의 기준을 0.001로 둔다. 구멍 방지용으로 깔아 둔 아주 작은 몫은 담당 카메라가 있는 곳에서는
            #  0.0001 수준이라 여기에 걸리지 않고, 아무도 맡지 않은 곳에서는 나눗셈 뒤에 큰 값이 되어 남는다.)
            rows, cols = np.flatnonzero(share.max(axis=1) > 1e-3), np.flatnonzero(share.max(axis=0) > 1e-3)
            if rows.size == 0:      # 이 카메라가 맡은 곳이 하나도 없다 (다른 카메라들이 전부 덮음)
                rows = cols = np.array([0])
            r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            share, cam["flat"] = share[r0:r1, c0:c1], cam["flat"][r0:r1, c0:c1]
            cam["map_x"], cam["map_y"] = cam["map_x"][r0:r1, c0:c1], cam["map_y"][r0:r1, c0:c1]
            cam["box"] = (x0 + c0, y0 + r0, x0 + c1, y0 + r1)
            tone = cam.pop("tone", None)
            tone = 1.0 if tone is None else tone[r0:r1, c0:c1]
            cam["coef"] = np.ascontiguousarray((share * cam["flat"])[..., None] * cam["gain"].reshape(1, 1, 3) * tone, np.float32)
            # 후처리(ar_postprocess.py)처럼 "카메라별로 편 그림"을 따로 다루는 코드를 위해, 계수를 두 부분으로도 남겨 둔다:
            #   share   = 이 카메라의 몫 (겹친 곳에서 0~1, 모든 카메라의 합이 1)
            #   correct = 비네팅·색·밝기 보정 배율 [h, w, 3].   coef = share × correct
            cam["share"] = np.ascontiguousarray(share, np.float32)
            cam["correct"] = np.ascontiguousarray(cam["flat"][..., None] * cam["gain"].reshape(1, 1, 3) * tone, np.float32)
            # 지도 좌표를 입력 프레임의 크기에 맞춘다 (절반 크기로 받으면 좌표도 절반)
            cam["map_x"] = (cam["map_x"] + 0.5) * input_scale - 0.5
            cam["map_y"] = (cam["map_y"] + 0.5) * input_scale - 0.5
            # CPU 경로용: 계수를 "1024배 한 정수"로 바꿔 둔다 (고정소수점).
            # 실수(float) 곱셈보다 정수 곱셈이 빠르고, 1/1024 단위면 밝기 0~255에서 오차가 1 미만이다.
            cam["coef_fixed"] = np.clip(np.rint(cam["coef"] * FIXED_ONE), 0, 65535).astype(np.uint16)
            # OpenCV는 지도를 "정수부 + 소수부" 형식으로 바꿔 두면 remap 이 더 빠르다
            cam["fixed"] = cv2.convertMaps(cam["map_x"], cam["map_y"], cv2.CV_16SC2)

        self._gpu = None          # GPU용 표는 첫 프레임이 들어올 때 만든다 (입력 크기를 알아야 해서)
        if device != "cpu":
            import torch          # GPU를 쓸 때만 필요하므로 여기서 불러온다
            self.torch = torch
            if device.startswith("cuda") and not torch.cuda.is_available():
                raise SystemExit("--device cuda 를 줬지만 이 PyTorch 는 GPU를 쓸 수 없습니다. (torch.cuda.is_available() = False)")

    def _equalize(self, reference_frames: list[np.ndarray]):
        """기준 프레임을 보고, 카메라마다 "밝기·색을 얼마나 곱해 주면 이웃과 같아지는가"를 위치별로 구해 둔다.

        왜 필요한가:
            캘리브레이션의 밝기 보정은 카메라당 배율 하나와 9대 공통의 비네팅 곡선뿐이다.
            실제 영상에서는 그것으로 설명되지 않는 차이가 남는다. 광택 있는 면은 보는 각도에 따라 밝기가 다르고,
            조리개 링도 카메라마다 조금씩 다르게 돌아가 있다. 이음새를 좁게 섞는 이 합성기에서는 그 차이가
            흰 면 위에 사각형 모양의 밝기 얼룩으로 보인다. (실제 카메라의 실시간 화면에서 확인된 문제다.)

        방법:
            1. 기준 프레임 9장을 지금의 보정대로 펴서, 가장자리에서 먼 정도를 가중치로 평균한 "합의된 그림"을 만든다.
            2. 카메라마다 자기 그림과 합의된 그림을 각각 아주 넓게 흐리게 해서(무늬는 사라지고 밝기의 큰 흐름만 남는다)
               그 비율을 구한다. 이것이 "이 카메라의 이 위치에 곱해 줄 배율"이다.
            겹치는 곳에서는 모든 카메라가 같은 합의된 그림을 따라가게 되므로 밝기가 서로 같아진다.

        한계: 조명이 기준 프레임을 찍을 때와 같다는 전제다. 조명이 바뀌면 기준 프레임을 다시 찍어 준비를 다시 해야 한다.
              기준 프레임에 없던 물체가 화면에 들어와도 배율은 그대로이므로 그 물체의 밝기 차이는 맞춰지지 않는다.
              (실제 카메라에서 검은 배경 앞의 팔에 카메라 경계를 따라 밝기 단차가 보였는데, 이 보정을 꺼도 거의 같았다.
               곧 그 단차는 이 지도가 만든 것이 아니라, 중간 밝기에서 카메라마다 응답이 조금씩 다른 데서 온 것으로 본다.)
        """
        height, width = self.size[1], self.size[0]
        kernel = max(31, (width // 16) | 1)                    # "아주 넓게"의 크기: 출력 가로의 1/16 (홀수)
        color_sum = np.zeros((height, width, 3), np.float32)
        weight_sum = np.zeros((height, width), np.float32)
        warped = []
        for frame, cam in zip(reference_frames, self.cams):
            x0, y0, x1, y1 = cam["box"]
            image = cv2.remap(frame, cam["map_x"], cam["map_y"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
            image *= cam["flat"][..., None] * cam["gain"].reshape(1, 1, 3)
            warped.append(image)
            color_sum[y0:y1, x0:x1] += image * cam["feather"][..., None]
            weight_sum[y0:y1, x0:x1] += cam["feather"]
        consensus = color_sum / np.maximum(weight_sum, 1e-6)[..., None]      # 1. 합의된 그림

        for image, cam in zip(warped, self.cams):
            x0, y0, x1, y1 = cam["box"]
            inside = (cam["feather"] > 0).astype(np.float32)[..., None]      # 이 카메라의 영상이 있는 곳
            # 넓게 흐리기. 영상이 있는 픽셀만 평균에 넣으려고 "합 ÷ 개수" 꼴로 계산한다.
            count = np.maximum(cv2.blur(inside, (kernel, kernel)), 1e-3)[..., None]
            mine = cv2.blur(image * inside, (kernel, kernel)) / count
            target = cv2.blur(consensus[y0:y1, x0:x1] * inside, (kernel, kernel)) / count
            cam["tone"] = np.clip((target + 1.0) / (mine + 1.0), *TONE_LIMIT).astype(np.float32)   # 2. 배율

    # ───────────── CPU 경로 (OpenCV) ─────────────

    def _stitch_cpu(self, frames: list[np.ndarray]) -> np.ndarray:
        canvas = np.zeros((self.size[1], self.size[0], 3), np.uint16)   # 더하는 동안 255를 넘을 수 있어 16비트로 쌓는다
        for frame, cam in zip(frames, self.cams):
            x0, y0, x1, y1 = cam["box"]
            # 가져오기: 지도대로 원본 영상의 픽셀을 읽어 온다 (좌표가 소수이면 주변 4픽셀을 섞는다)
            warped = cv2.remap(frame, cam["fixed"][0], cam["fixed"][1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            # 더하기: 픽셀 × 계수(정수) ÷ 1024 를 캔버스에 쌓는다
            region = canvas[y0:y1, x0:x1]
            cv2.add(region, cv2.multiply(warped, cam["coef_fixed"], scale=1 / FIXED_ONE, dtype=cv2.CV_16U), dst=region)
        return cv2.convertScaleAbs(canvas)   # 16비트 → 8비트 (255를 넘는 값은 255로)

    # ───────────── GPU 경로 (PyTorch) ─────────────

    def _prepare_gpu(self, frame_h: int, frame_w: int):
        """GPU에 올려 둘 표를 만든다: 9대 각각에 대해 "출력 그림 전체 크기"의 지도와 계수.

        CPU 경로는 카메라마다 자기 ROI만 계산하지만, GPU는 크기가 같은 배열 여러 장을 한꺼번에 처리하는 것이
        가장 빠르다. 그래서 9대 모두 출력 그림 크기로 맞추고, 자기 영역 밖은 계수를 0으로 둔다.
        """
        torch = self.torch
        height, width = self.size[1], self.size[0]
        grid = torch.full((len(self.cams), height, width, 2), -2.0)     # −2 = 영상 밖을 가리키는 값
        coef = torch.zeros((len(self.cams), 3, height, width))
        for k, cam in enumerate(self.cams):
            x0, y0, x1, y1 = cam["box"]
            # grid_sample 은 좌표를 −1(왼쪽/위 끝) ~ +1(오른쪽/아래 끝)로 받는다. 픽셀 i의 중심은 (2i + 1) / 크기 − 1
            grid[k, y0:y1, x0:x1, 0] = torch.from_numpy((2 * cam["map_x"] + 1) / frame_w - 1)
            grid[k, y0:y1, x0:x1, 1] = torch.from_numpy((2 * cam["map_y"] + 1) / frame_h - 1)
            coef[k, :, y0:y1, x0:x1] = torch.from_numpy(cam["coef"]).permute(2, 0, 1)
        self._gpu = (grid.to(self.device), coef.to(self.device), (frame_h, frame_w))

    def _stitch_gpu(self, frames: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        frame_h, frame_w = frames[0].shape[:2]
        if self._gpu is None or self._gpu[2] != (frame_h, frame_w):
            self._prepare_gpu(frame_h, frame_w)
        grid, coef, _ = self._gpu
        with torch.no_grad():
            # 9장을 한 덩어리로 GPU에 올린다: [9, 세로, 가로, 3] → [9, 3, 세로, 가로]
            batch = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float()
            # 가져오기: 9대 × 출력 픽셀 전부를 한 번에 (CPU의 cv2.remap 에 해당)
            warped = torch.nn.functional.grid_sample(batch, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            # 더하기: 계수를 곱해 9대를 합친다
            canvas = (warped * coef).sum(dim=0).clamp_(0, 255).byte()
            return canvas.permute(1, 2, 0).contiguous().cpu().numpy()

    def stitch(self, frames: list[np.ndarray]) -> np.ndarray:
        """같은 순간의 프레임 9장(BGR uint8)을 화면 크기의 한 장(BGR uint8)으로 합친다."""
        return self._stitch_cpu(frames) if self.device == "cpu" else self._stitch_gpu(frames)


# ═══════════════════════════════════════════════════════════════════════════
#  결과물 1의 화면: 원본 9개(3x3) | 스티칭 결과
# ═══════════════════════════════════════════════════════════════════════════

def side_by_side(frames: list[np.ndarray], panorama: np.ndarray, gap: int = 6) -> np.ndarray:
    """왼쪽에 원본 9장을 3x3으로, 오른쪽에 스티칭 결과를 같은 높이로 나란히 놓는다.

    과제의 결과물 1 "원본 영상 vs 스티칭된 영상"을 한 화면으로 보여 주기 위한 것이다.
    원본은 보정하지 않은 그대로 보여 준다 (카메라마다 밝기가 다르고 서로 겹쳐 찍힌 것이 보여야 비교가 된다).
    프레임마다 불리므로 작은 그림 9장을 만들어 붙이는 것 외에는 아무것도 하지 않는다.
    """
    height = panorama.shape[0]
    rows, cols = S.GRID_ROWS, S.GRID_COLS
    thumb_h = (height - gap * (rows - 1)) // rows                                   # 작은 그림 한 장의 세로
    thumb_w = int(round(thumb_h * frames[0].shape[1] / frames[0].shape[0]))         # 원본의 가로세로 비율 유지
    left_w = thumb_w * cols + gap * (cols - 1)
    view = np.full((height, left_w + 3 * gap + panorama.shape[1], 3), 255, np.uint8)   # 흰 바탕
    for k, frame in enumerate(frames):
        row, col = divmod(k, cols)
        x, y = col * (thumb_w + gap), row * (thumb_h + gap)
        # 작은 그림 만들기: 먼저 몇 픽셀에 하나씩만 골라(예: 한 칸 건너 하나) 크기를 대충 맞춘 뒤 정확한 크기로 줄인다.
        # 큰 원본을 한 번에 줄이는 것보다 훨씬 빠르고, 작은 그림에서는 화질 차이가 보이지 않는다.
        step = max(1, frame.shape[0] // thumb_h)
        view[y:y + thumb_h, x:x + thumb_w] = cv2.resize(frame[::step, ::step], (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 2)):                  # 검은 테두리 위에 흰 글자
            cv2.putText(view, f"cam({row},{col})", (x + 8, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thick, cv2.LINE_AA)
    view[:, left_w + 3 * gap:] = panorama
    for text, x in (("Input (3x3)", 8), ("Stitched", left_w + 3 * gap + 8)):
        for color, thick in (((0, 0, 0), 5), ((0, 255, 255), 2)):
            cv2.putText(view, text, (x, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, thick, cv2.LINE_AA)
    return view


# ═══════════════════════════════════════════════════════════════════════════
#  명령줄: 동영상 9개를 빠르게 합성하면서 속도를 잰다
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="화면 표시용 빠른 합성 (속도 측정 포함)")
    parser.add_argument("folder", help="cam_행_열.mp4 9개가 있는 폴더")
    parser.add_argument("-c", "--calibration", default="calibration.json")
    parser.add_argument("-o", "--output", default="output/fast.mp4", help="출력 동영상 (빈 문자열이면 저장 안 함)")
    parser.add_argument("--warp", default="sweep", choices=["homography", "apap", "sweep"], help="정렬 방식 (sweep = 우리 방식)")
    parser.add_argument("--blend", default="seam", choices=["seam", "feather"])
    parser.add_argument("--width", type=int, default=1920, help="출력 그림의 가로 픽셀 수")
    parser.add_argument("--device", default="cpu", help="cpu 또는 cuda")
    parser.add_argument("--input-scale", type=float, default=0.5,
                        help="합성에 넣기 전에 프레임을 이 비율로 줄인다 (기본 0.5). 출력이 화면 크기라 원본 전체가 필요 없고, "
                             "미리 줄여 두면 더 빠르고 계단 현상도 줄어든다. 카메라에서 절반 크기로 받는 상황을 흉내 낸 것이기도 하다")
    parser.add_argument("--show", action="store_true", help="합성하면서 창에 띄운다 (q 로 종료)")
    parser.add_argument("--no-equalize", action="store_true", help="기준 프레임으로 카메라들의 밝기를 서로 맞추는 보정을 끈다")
    parser.add_argument("--soften", type=float, default=SEAM_SOFTEN,
                        help="--blend seam 에서 이음새 경계를 섞는 폭 (출력 픽셀 단위의 가우시안 σ, 기본 4). "
                             "키우면 카메라 경계의 밝기 단차가 덜 보이고, 대신 어긋난 물체가 두 겹으로 보이는 띠가 넓어진다")
    parser.add_argument("--compare", action="store_true",
                        help="원본 9개(3x3)와 스티칭 결과를 좌우로 나란히 보여 준다/저장한다 (결과물 1의 화면)")
    parser.add_argument("--fov", action="store_true",
                        help="스티칭 화면 위에 가운데 카메라 1대의 범위(노랑)와 통합 영상의 범위(초록), 시야각과 배율을 표시한다 "
                             "(fov_compare.py 참고)")
    parser.add_argument("--pitch-mm", help="--fov 용: 이웃 카메라의 간격 mm (주면 거리를 어림해 시야각 계산에 반영한다)")
    parser.add_argument("--distance-m", type=float, help="--fov 용: 장면까지 줄자로 잰 거리 m")
    args = parser.parse_args()

    calibration = S.load_calibration(args.calibration)
    paths = S.find_camera_files(args.folder)
    first_frames = [S.read_first_frame(p) for p in paths]
    S.check_frame_size(first_frames[0], calibration)

    print("[준비] 배치와 지도 계산 (한 번만)")
    start = time.time()
    layout = S.build_layout(calibration, args.warp, frames=first_frames, verbose=True)
    stitcher = FastStitcher(layout, first_frames, args.blend, args.width, args.input_scale, args.device,
                            equalize=not args.no_equalize, soften=args.soften)

    def prepare(frame):   # 입력 줄이기. INTER_AREA = 여러 픽셀의 평균으로 줄이는 방식 (줄일 때 가장 깨끗하다)
        if args.input_scale == 1.0:
            return frame
        return cv2.resize(frame, None, fx=args.input_scale, fy=args.input_scale, interpolation=cv2.INTER_AREA)
    fov = None
    if args.fov:
        # 시야 범위는 캘리브레이션에서 한 번만 재 두고, 프레임마다 테두리와 글자만 그린다 (합성 속도에 거의 영향이 없다).
        # 화면의 (0, 0)은 캔버스의 (0, 0)이고, 그 점이 가운데 카메라 좌표계에서 layout["origin"] 이다.
        import fov_compare as F   # 여기서만 쓰므로 필요할 때 불러온다
        fov = F.measure_fov(calibration, F.parse_pitch(args.pitch_mm), args.distance_m)
        fov_origin, fov_scale = layout["origin"], stitcher.size[0] / layout["canvas_size"][0]
        print(f"   [시야] {F.gain_text(fov)}")
    del layout   # 원본 크기의 지도는 더 필요 없다 (메모리를 많이 쓴다)
    print(f"   준비 {time.time() - start:.1f}초, 출력 크기 {stitcher.size[0]}x{stitcher.size[1]}, 장치 {args.device}")

    captures = [cv2.VideoCapture(str(p)) for p in paths]
    fps = captures[0].get(cv2.CAP_PROP_FPS) or 15.0
    # 첫 호출은 준비 작업(GPU 표 올리기 등)이 섞이므로 시간 측정에서 뺀다. 화면 크기를 알아내는 데에도 쓴다.
    small = [prepare(f) for f in first_frames]
    view = stitcher.stitch(small)
    if fov:
        F.draw_fov(view, fov, fov_origin, fov_scale)
    if args.compare:
        view = side_by_side(small, view)
    even = (view.shape[1] - view.shape[1] % 2, view.shape[0] - view.shape[0] % 2)   # 동영상 코덱용 짝수 크기
    writer = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, even)

    read_time = shrink_time = stitch_time = view_time = 0.0
    count = 0
    while True:
        start = time.perf_counter()
        frames = []
        for cap in captures:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if len(frames) < S.NUM_CAMS:
            break
        loaded = time.perf_counter()
        frames = [prepare(f) for f in frames]
        middle = time.perf_counter()
        panorama = stitcher.stitch(frames)
        end = time.perf_counter()
        if fov:
            F.draw_fov(panorama, fov, fov_origin, fov_scale)   # 표시 시간은 아래의 "화면 만들기" 쪽에 잡힌다
        view = side_by_side(frames, panorama) if args.compare else panorama
        read_time += loaded - start
        shrink_time += middle - loaded
        stitch_time += end - middle
        view_time += time.perf_counter() - end
        count += 1
        if writer is not None:
            writer.write(view[:even[1], :even[0]])
        if args.show:
            cv2.imshow("fast stitch (q: quit)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    for cap in captures:
        cap.release()
    if writer is not None:
        writer.release()
    if count:
        # 합성만의 속도와, 동영상 파일을 읽어 푸는 시간까지 합친 속도를 따로 보여 준다.
        # 실제 카메라에서는 "파일 읽기" 대신 "카메라에서 받기"가 들어가므로 합성만의 속도가 기준이 된다.
        print(f"[속도] {count} 프레임")
        whole = read_time + shrink_time + stitch_time + view_time
        if args.compare:
            print(f"   원본 3x3과 나란히 놓기: 프레임당 {view_time / count * 1000:.1f} ms (아래 '파일 읽기까지 포함'에 들어 있다)")
        print(f"   합성만            : 프레임당 {stitch_time / count * 1000:6.1f} ms  → 초당 {count / stitch_time:5.1f} 프레임")
        print(f"   입력 줄이기 포함  : 프레임당 {(shrink_time + stitch_time) / count * 1000:6.1f} ms  → 초당 {count / (shrink_time + stitch_time):5.1f} 프레임"
              f"   (9장을 {args.input_scale}배로 줄이는 데 {shrink_time / count * 1000:.0f} ms)")
        print(f"   파일 읽기까지 포함: 프레임당 {whole / count * 1000:6.1f} ms  → 초당 {count / whole:5.1f} 프레임"
              f"   (9개 동영상 파일의 압축을 푸는 데 {read_time / count * 1000:.0f} ms)")
    if args.output:
        print(f"저장: {args.output}")


if __name__ == "__main__":
    main()
