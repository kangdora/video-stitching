"""
ar_center_touch.py — 넓게 이어 붙인 영상에서 "손으로 가상 공을 만지는" 영상을 만든다 (녹화한 원본을 나중에 처리)

═══════════════════════════════════════════════════════════════════════════
 생각: 손이 움직이는 곳은 가운데 카메라 한 대에게만 맡긴다
═══════════════════════════════════════════════════════════════════════════

 여러 카메라의 영상을 겹쳐 붙이면, 기준 평면(여기서는 연구실 칸막이)보다 앞에 있는 손은 카메라마다 다른 자리에 찍혀
 겹친 곳에서 두 겹으로 보인다 (시차). ar_postprocess.py 는 그 두 겹을 계산으로 한 자리에 모았는데,
 카메라들이 나란히 놓였을 때의 식을 쓰기 때문에 카메라를 바깥으로 벌린 지금의 리그에는 그대로 쓸 수 없다.

 더 단순한 길이 있다. 두 겹은 "한 자리를 여러 카메라가 함께 그릴 때"만 생긴다.
 가운데 카메라가 보는 영역을 가운데 카메라 영상만으로 그리면, 그 안의 손은 한 번만 그려진다.

        ┌─────────────────────────────────────────┐
        │  나머지 8대가 넓혀 준 영역 (배경)          │
        │        ┌───────────────────┐            │
        │        │ 가운데 카메라만 씀  │  ← 손과 가상 공은 이 안에서
        │        └───────────────────┘            │
        └─────────────────────────────────────────┘

 덤으로 초점도 가운데 카메라 한 대만 맞으면 되고, 손 찾기·가림·닿음 판정을 가운데 카메라의 영상 한 장에서 하면 된다.

═══════════════════════════════════════════════════════════════════════════
 처리 순서
═══════════════════════════════════════════════════════════════════════════

 준비 (한 번)
   ① 배경: 녹화의 처음 몇 프레임(아무도 없는 빈 장면)에서 카메라마다 픽셀별 중간값을 구한다.
           같은 녹화에서 얻으므로 노출·밝기·카메라 상태가 손이 나오는 프레임과 똑같다.
   ② 합성 비율: 가운데 카메라의 영역은 가운데 카메라가 100% 맡고, 가장자리 EDGE_BAND 픽셀의 띠에서만 이웃과 서서히 섞는다.
              나머지 영역은 8대의 "가장자리에서 먼 정도"를 거듭제곱해서 거의 한 대만 쓰게 한다 (섞이는 띠를 좁혀 두 겹을 줄인다).
   ③ 밝기 맞춤: 카메라마다 노출 상태가 달라서 그대로 붙이면 경계가 보인다. 배경에서 겹친 부분의 평균 밝기를 비교해
              가운데 카메라에 맞추는 배율을 카메라별로 구한다 (가운데 → 상하좌우 → 모서리 순서로 이어 간다).

 프레임마다
   ④ 손 찾기: 가운데 카메라의 지금 영상을 배경과 비교한다. "달라졌고, 그림자가 아닌" 덩어리가 손이다
              (ar_postprocess.find_hand. 긴 소매도 한 덩어리로 잡히도록 살색 비율 기준을 낮춰 부른다).
   ⑤ 합성: 9대를 ②의 비율로 붙인다.
   ⑥ 가상 공: 공의 그림자와 공을 그리고, 그 위에 손 영역의 픽셀을 다시 덮는다 → 손이 공 앞에 있는 것처럼 보인다.
             공의 자리에 손이 일정 비율 이상 겹치면 "닿았다"고 보고 공을 초록색으로 바꾸고 고리를 그린다.

 공을 놓는 자리 (--ball-pos auto)
   손이 어디로 들어올지 미리 알 수 없으므로 녹화를 먼저 훑어서 정한다:
   손이 가장 오래 머문 구간을 찾고, 그때의 손끝(손이 화면에 들어온 쪽에서 가장 먼 점)에서 조금 더 나아간 곳에 공을 놓는다.
   그러면 손이 다가오는 동안은 주황색이다가, 손이 머문 자리에 이르면 손끝이 공에 겹쳐 초록색이 된다.

═══════════════════════════════════════════════════════════════════════════
 정직하게 적어 두는 한계
═══════════════════════════════════════════════════════════════════════════
   - 실시간이 아니다. 녹화한 원본을 나중에 처리한 것이다.
   - 가림은 "손은 언제나 공 앞에 있다"고 가정한 2차원 처리이고, 닿음은 화면에서 겹친 넓이로 판정한다.
     손과 공의 실제 거리를 재는 것이 아니다.
   - 공의 자리는 녹화를 보고 손이 머문 곳에 맞춰 정한 것이다 (auto 일 때).
   - 손이 가운데 카메라의 영역을 벗어나면 두 겹이나 끊김이 보일 수 있고, 초점이 안 맞은 카메라의 영역에서는 흐리다.
   - 손 찾기는 색 기준이다. 배경과 색이 비슷한 옷이나, 녹화 도중 조명이 바뀌는 경우에는 틀릴 수 있다.

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    python ar_center_touch.py <녹화 폴더> -c experiments/fan_calibration_cam22.json --plane-m 4.0
        <녹화 폴더>          record_raw.py 의 결과 (그 안의 raw/NNNN/cam_행_열.jpg 를 읽는다. raw 폴더를 직접 줘도 된다)
        --background-frames 8   처음 몇 프레임을 빈 장면으로 볼 것인가 (그 동안에는 화면에 아무도 없어야 한다)
        --start 85 --end 300    영상으로 만들 프레임의 범위 (빈 장면 구간을 영상에서 빼려면 --start 를 준다)
        --step 2                몇 프레임마다 하나씩 쓸 것인가 (2 면 처리 시간이 절반, 영상 속도는 그대로이고 덜 부드럽다)
        --background <폴더>     빈 장면을 따로 찍은 세트를 쓰려면 (같은 노출·같은 리그 상태여야 한다)
        --ball-pos auto         공의 자리. 직접 정하려면 가운데 카메라 영상에서의 위치 "가로,세로" (0~1)
        --ball-size 150         공의 지름 mm
        --debug <폴더>          프레임마다 "가운데 카메라 영상 + 찾은 손 영역" 그림을 저장 (손 찾기가 맞는지 볼 때)
        --stitched-only         원본 3x3 없이 통합 화면만 영상으로 만든다 (ar_touch_stitched.mp4. 같은 --width 에서 훨씬 크게 보인다)

 결과 (--out 폴더, 기본 output/ar_touch)
    ar_touch.mp4          "원본 3x3 | 통합 영상 + 가상 공"
    still_stitched.jpg    손이 공에 가장 많이 겹친 순간의 통합 영상,  still_input_grid.jpg  그 순간의 원본 3x3
    info.json             공의 자리, 프레임별 닿음 여부 등
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

import ar_overlay as A
import ar_postprocess as P
import ar_wide as W
import fov_compare as F
import stitch as S

EDGE_BAND = 140         # 가운데 카메라 영역의 가장자리에서 이웃 카메라로 넘어가는 띠의 폭 (픽셀).
                        # 좁으면(48) 카메라마다 밝기가 조금 다른 것이 네모난 경계로 보인다. 넓히면 경계가 완만해져 안 보이고,
                        # 대신 그 띠 안에서는 두 카메라가 섞이므로 손이 띠에 걸치면 옅게 두 겹이 될 수 있다
SIDE_POWER = 6          # 나머지 8대의 가중치에 주는 거듭제곱. 클수록 "가장 안쪽에서 보는 한 대"만 쓰게 된다
HAND_SKIN_MIN = 0.03    # 덩어리 안에 살색이 이 비율만 있어도 손으로 본다 (긴 소매 + 손이 한 덩어리가 되는 경우를 위해 낮게)
HAND_MIN_AREA = 2500    # 이보다 작은 덩어리는 버린다 (가운데 카메라 영상의 픽셀 수)
DWELL_FRAMES = 4        # "머문 구간"으로 볼 연속 프레임 수
REACH = 0.55            # 손끝에서 공 중심까지: 공 반지름의 이 배수만큼 더 나아간 곳 (1보다 작으면 손끝이 공에 겹친다)


# ═══════════════════════════════════════════════════════════════════════════
#  녹화 읽기
# ═══════════════════════════════════════════════════════════════════════════

def list_sets(folder: Path) -> list[Path]:
    """녹화 폴더에서 프레임 폴더(NNNN)들을 순서대로 찾는다. <폴더>/raw/NNNN 과 <폴더>/NNNN 둘 다 받는다."""
    root = folder / "raw" if (folder / "raw").is_dir() else folder
    sets = sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob("cam_*")))
    if not sets:
        raise SystemExit(f"{root} 안에 cam_행_열 영상이 든 프레임 폴더가 없습니다.")
    return sets


def recorded_fps(folder: Path, count: int) -> float | None:
    """녹화할 때의 속도(초당 프레임)를 기록 파일에서 읽는다. 못 찾으면 None."""
    for path in (folder / "record.json", folder.parent / "record.json"):
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            for key in ("fps", "frames_per_second", "rate"):
                if isinstance(record.get(key), (int, float)) and record[key] > 0:
                    return float(record[key])
            seconds = record.get("seconds") or record.get("duration")
            if isinstance(seconds, (int, float)) and seconds > 0:
                return count / float(seconds)
    return None


def median_background(sets: list[Path], count: int) -> list[np.ndarray]:
    """처음 count 프레임에서 카메라마다 픽셀별 중간값을 구한다 (float32).

    중간값을 쓰는 이유: 평균은 노이즈를 줄이지만 잠깐 지나간 것이 있으면 흔적이 남는다.
    중간값은 절반 이상의 프레임에서 비어 있기만 하면 그런 흔적 없이 빈 장면이 나온다.
    """
    stacks = [[] for _ in range(S.NUM_CAMS)]
    count = min(count, len(sets))
    # 프레임이 많으면 고르게 9개만 뽑는다 (중간값에는 그 정도면 충분하고, 전부 읽으면 메모리와 시간이 많이 든다)
    chosen = sorted(set(int(round(v)) for v in np.linspace(0, count - 1, min(count, 9))))
    for folder in (sets[i] for i in chosen):
        for k, frame in enumerate(P.read_set(folder)):
            stacks[k].append(frame)
    return [np.median(np.stack(stack), axis=0).astype(np.float32) for stack in stacks]


# ═══════════════════════════════════════════════════════════════════════════
#  합성: 가운데 카메라의 영역은 가운데 카메라만
# ═══════════════════════════════════════════════════════════════════════════

class CenterStitcher:
    """가운데 카메라가 보는 영역은 가운데 카메라만 쓰고, 그 밖은 나머지 8대로 채우는 합성기."""

    def __init__(self, calibration: dict, background: list[np.ndarray]):
        self.layout = S.build_layout(calibration, "homography", frames=background)
        cams = self.layout["cameras"]
        canvas_w, canvas_h = self.layout["canvas_size"]
        width, height = self.layout["image_size"]

        # ② 가운데 카메라의 몫 alpha (캔버스 크기). cam["weight"] 는 "가장 가까운 가장자리까지의 거리"를 0~1 로 줄인 값이고
        #    1 이 min(가로, 세로) / 2 픽셀에 해당한다. 가장자리에서 EDGE_BAND 픽셀 안쪽이면 1 이 되게 한다.
        center = cams[S.CENTER]
        alpha = np.zeros((canvas_h, canvas_w), np.float32)
        box = (slice(center["y"], center["y"] + center["h"]), slice(center["x"], center["x"] + center["w"]))
        alpha[box] = np.clip(center["weight"] * (min(width, height) / 2) / EDGE_BAND, 0, 1)

        # 나머지 8대끼리의 몫을 먼저 정한다: "가장자리에서 먼 정도"를 거듭제곱해 거의 한 대만 쓰게 하고, 합이 1 이 되게 나눈다.
        # (가운데 카메라의 몫까지 한꺼번에 넣고 나누면 안 된다. 거듭제곱한 값은 가장자리 근처에서 아주 작아서,
        #  가운데 카메라의 작은 alpha 가 그 값들을 압도해 버려 경계에서 몫이 갑자기 뛰고, 밝기 차이가 선으로 보인다.)
        others = []
        others_total = np.zeros((canvas_h, canvas_w), np.float64)
        for k, cam in enumerate(cams):
            region = (slice(cam["y"], cam["y"] + cam["h"]), slice(cam["x"], cam["x"] + cam["w"]))
            weight = np.zeros((cam["h"], cam["w"]), np.float64) if k == S.CENTER else cam["weight"].astype(np.float64) ** SIDE_POWER
            others.append(weight)
            others_total[region] += weight
        covered = others_total > 1e-30                 # 나머지 8대 중 누군가는 보는 곳
        # 가운데 카메라의 몫은 alpha 그대로 (가장자리 0 → EDGE_BAND 안쪽 1). 나머지 8대는 남은 (1 − alpha) 를 나눠 갖는다.
        # 8대 중 아무도 못 보는 곳은 가운데 카메라가 전부 맡는다.
        self.shares = []
        for k, cam in enumerate(cams):
            region = (slice(cam["y"], cam["y"] + cam["h"]), slice(cam["x"], cam["x"] + cam["w"]))
            if k == S.CENTER:
                share = np.where(covered[region], alpha[region], (alpha[region] > 0).astype(np.float32))
            else:
                share = (1 - alpha[region]) * others[k] / np.maximum(others_total[region], 1e-30) * covered[region]
            self.shares.append(share.astype(np.float32))
        self.center_box = box

        # ③ 밝기 맞춤: 가운데 카메라에서 시작해 이미 맞춘 카메라들과 겹치는 부분의 평균 밝기를 비교한다
        warped = S.warp_all(background, self.layout)
        self.gains = np.ones((S.NUM_CAMS, 3), np.float32)
        ref_sum = np.zeros((canvas_h, canvas_w, 3), np.float32)
        ref_count = np.zeros((canvas_h, canvas_w), np.float32)
        order = [S.CENTER] + [k for k in (1, 3, 5, 7, 0, 2, 6, 8) if k != S.CENTER]      # 가운데 → 상하좌우 → 모서리
        for k in order:
            cam, image = cams[k], warped[k]
            region = (slice(cam["y"], cam["y"] + cam["h"]), slice(cam["x"], cam["x"] + cam["w"]))
            valid = cam["weight"] > 0.02
            if k != S.CENTER:
                brightest = image.max(axis=2)
                # 너무 어둡거나(검은 모니터) 하얗게 날아간 픽셀은 비율을 믿을 수 없으므로 뺀다
                both = valid & (ref_count[region] > 0) & (brightest > 30) & (brightest < 245)
                if both.sum() > 5000:
                    reference = ref_sum[region][both] / ref_count[region][both][:, None]
                    self.gains[k] = np.clip(reference.mean(axis=0) / np.maximum(image[both].mean(axis=0), 1.0), 0.6, 1.8)
            part_sum, part_count = ref_sum[region], ref_count[region]          # 슬라이스는 원본을 가리킨다 → 아래 += 가 캔버스에 반영된다
            part_sum[valid] += image[valid] * self.gains[k]
            part_count[valid] += 1

    def stitch(self, frames: list[np.ndarray]) -> np.ndarray:
        """9장을 한 장으로 (float32, 0~255). 비네팅 펴기와 밝기 배율은 몫에 미리 곱해 한 번에 처리한다."""
        canvas_w, canvas_h = self.layout["canvas_size"]
        canvas = np.zeros((canvas_h, canvas_w, 3), np.float32)
        for k, (frame, cam) in enumerate(zip(frames, self.layout["cameras"])):
            share = self.shares[k]
            if not share.any():
                continue
            image = S.warp_camera(frame, cam, cv2.BORDER_REFLECT).astype(np.float32)
            image *= (cam["flat"] * share)[..., None]
            image *= cam["gain"] * self.gains[k]
            canvas[cam["y"]:cam["y"] + cam["h"], cam["x"]:cam["x"] + cam["w"]] += image
        return canvas

    def to_canvas(self, center_image: np.ndarray) -> np.ndarray:
        """가운데 카메라의 영상 크기 배열(예: 손 영역)을 캔버스 크기로 옮긴다."""
        canvas_w, canvas_h = self.layout["canvas_size"]
        out = np.zeros((canvas_h, canvas_w), np.float32)
        out[self.center_box] = S.warp_camera(center_image.astype(np.float32), self.layout["cameras"][S.CENTER])
        return out

    def center_to_canvas_point(self, x: float, y: float) -> np.ndarray:
        """가운데 카메라 영상의 픽셀 → 캔버스 픽셀. (가운데 카메라의 호모그래피는 보통 그대로(단위행렬)이고 원점만 다르다.)"""
        ox, oy = self.layout["origin"]
        return np.array([x - ox, y - oy], np.float64)


# ═══════════════════════════════════════════════════════════════════════════
#  손
# ═══════════════════════════════════════════════════════════════════════════

def hand_mask(frame: np.ndarray, background: np.ndarray) -> np.ndarray:
    """가운데 카메라의 영상에서 손(배경 앞에 새로 나타난 것) 영역을 찾는다. [h, w] bool"""
    seen = np.ones(frame.shape[:2], bool)
    mask, _ = P.find_hand(frame.astype(np.float32), background, seen, skin_min=HAND_SKIN_MIN, min_area=HAND_MIN_AREA)
    return mask


def entry_and_tip(mask: np.ndarray):
    """손이 화면에 들어온 쪽과 손끝을 구한다. 반환: (들어온 점 (x, y), 손끝 (x, y)) 또는 None

    들어온 점 = 손 영역 중 화면 가장자리에 붙은 픽셀들의 한가운데 (팔이 화면 밖에서 이어져 들어오는 곳).
    손끝     = 들어온 점에서 가장 먼 손 영역의 픽셀.
    """
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    h, w = mask.shape
    border = (xs < 12) | (xs >= w - 12) | (ys < 12) | (ys >= h - 12)
    if border.sum() < 20:
        return None                       # 가장자리에 닿지 않은 덩어리 = 팔 없이 떠 있는 것 → 손이 아닐 가능성이 높다
    entry = np.array([xs[border].mean(), ys[border].mean()])
    far = np.argmax((xs - entry[0]) ** 2 + (ys - entry[1]) ** 2)
    return entry, np.array([xs[far], ys[far]], np.float64)


def choose_ball_position(tips: list, radius: float, shape: tuple[int, int]):
    """공을 놓을 자리(가운데 카메라 영상의 픽셀)를 정한다: 손이 가장 오래 머문 구간의 손끝에서 조금 더 나아간 곳.

    tips : 프레임마다 entry_and_tip 의 결과 (손이 없으면 None)
    반환 : (공 중심 (x, y), 설명 글자) 또는 (None, 이유)
    """
    h, w = shape
    best = None
    for start in range(len(tips) - DWELL_FRAMES + 1):
        window = tips[start:start + DWELL_FRAMES]
        if any(item is None for item in window):
            continue
        points = np.array([tip for _, tip in window])
        if not ((points[:, 0] > 0.12 * w) & (points[:, 0] < 0.88 * w) & (points[:, 1] > 0.12 * h) & (points[:, 1] < 0.88 * h)).all():
            continue                       # 손끝이 화면 가장자리에 걸친 구간은 "들어오는 중"이다
        moved = float(np.abs(np.diff(points, axis=0)).sum())
        if best is None or moved < best[0]:
            best = (moved, start)
    if best is None:
        return None, "손이 화면 안쪽에 머문 구간을 찾지 못함"
    window = tips[best[1]:best[1] + DWELL_FRAMES]
    entry = np.median([e for e, _ in window], axis=0)
    tip = np.median([t for _, t in window], axis=0)
    direction = (tip - entry) / max(float(np.linalg.norm(tip - entry)), 1.0)
    center = tip + direction * radius * REACH
    center = np.clip(center, [radius * 1.3, radius * 1.3], [w - radius * 1.3, h - radius * 1.3])     # 공이 화면 밖으로 나가지 않게
    return center, f"프레임 {best[1]}~{best[1] + DWELL_FRAMES - 1} 에서 손이 머묾 (손끝 {tip.round().tolist()})"


PALM_BACK = (0.04, 0.12)   # --ball-mode palm: 손끝에서 팔 쪽으로 화면 폭의 이 비율 사이를 손바닥으로 본다 (1536 폭에서 약 60~185픽셀).
                           # 처음 (0.10, 0.21) 로 했더니 공이 손목·엄지 위에 올라갔다 (HAND_001528)
PALM_MIN_REACH = 0.30      # 손끝이 들어온 쪽에서 화면 폭의 이 비율 이상 들어와야 손바닥으로 본다 (들어오는 중인 손에 공이 붙지 않게)
PALM_SINK = 0.55           # 공 아래쪽이 손바닥 윗면보다 반지름의 이 비율만큼 내려앉게 (손가락·손바닥이 공 아랫부분을 가린다)
PALM_SMOOTH = 0.5          # 프레임 사이 공 자리 흔들림을 줄이는 지수 평균 (새 값의 비율)


def palm_anchor(mask: np.ndarray, entry_tip, radius: float, width: int):
    """--ball-mode palm: 공을 손바닥 위에 올려놓을 자리(가운데 카메라 영상의 픽셀). 손이 없거나 손바닥을 못 찾으면 None.

    손끝에서 팔 쪽으로 PALM_BACK 만큼 들어간 띠를 손바닥으로 보고, 그 띠의 열마다 손 영역의 맨 위(윗면)를 구해 중앙값을 낸다.
    엄지가 위로 솟은 열이 있어도 중앙값이라 손바닥·손가락 윗면에 맞춰진다. 공 중심은 그 윗면 위로 (1 − PALM_SINK)·반지름.
    (손이 옆에서 거의 수평으로 들어온다고 보고 화면의 가로·세로 축을 그대로 쓴다)
    """
    if entry_tip is None:
        return None
    entry, tip = entry_tip
    ys, xs = np.nonzero(mask)
    side = 1.0 if tip[0] >= entry[0] else -1.0                     # 손이 왼쪽에서 들어오면 손끝이 오른쪽
    if (tip[0] - entry[0]) * side < PALM_MIN_REACH * width:
        return None                                                # 아직 들어오는 중
    back = (tip[0] - xs) * side
    sel = (back >= PALM_BACK[0] * width) & (back <= PALM_BACK[1] * width)
    if sel.sum() < 200:
        return None
    cols = {}
    for x, y in zip(xs[sel], ys[sel]):
        if y < cols.get(x, 10 ** 9):
            cols[x] = y
    top = float(np.median(list(cols.values())))
    cx = float(np.median(xs[sel]))
    return np.array([cx, top - (1 - PALM_SINK) * radius])


# ═══════════════════════════════════════════════════════════════════════════
#  명령줄
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="가운데 카메라 기준으로 손 가림·닿음을 입힌 '가상 공 만지기' 영상 (후처리)")
    parser.add_argument("raw", help="record_raw.py 의 녹화 폴더 (또는 그 안의 raw 폴더)")
    parser.add_argument("-c", "--calibration", required=True, help="stitch.py 형식의 calibration.json")
    parser.add_argument("--plane-m", type=float, required=True, help="기준 평면(칸막이)까지의 거리 m")
    parser.add_argument("--background-frames", type=int, default=8, help="처음 몇 프레임을 빈 장면으로 볼 것인가")
    parser.add_argument("--background", help="빈 장면을 따로 찍은 세트 폴더 (주면 --background-frames 대신 쓴다)")
    parser.add_argument("--start", type=int, default=0, help="영상으로 만들 첫 프레임 번호 (빈 장면 구간을 빼려면)")
    parser.add_argument("--end", type=int, help="영상으로 만들 마지막 프레임 번호 (포함하지 않음)")
    parser.add_argument("--step", type=int, default=1, help="몇 프레임마다 하나씩 쓸 것인가")
    parser.add_argument("--ball-pos", default="auto", help="공의 자리: auto 또는 가운데 카메라 영상에서의 '가로,세로' (0~1)")
    parser.add_argument("--ball-size", type=float, default=150.0, help="공의 지름 mm")
    parser.add_argument("--ball-mode", default="fixed", choices=["fixed", "palm"],
                        help="fixed = 공이 한 자리에 떠 있고 손이 다가와 닿는다. palm = 공이 손바닥 위에 올라앉아 손을 따라 움직인다"
                             " (손이 없을 때는 마지막 자리에 머문다. 손이 들어오기 전에는 처음 올라앉을 자리에 떠 있다)")
    parser.add_argument("--ball-lift", type=float, default=120.0, help="평면에서 공 중심까지 mm (그림자가 떨어지는 거리)")
    parser.add_argument("--focal-px", type=float, help="픽셀 단위 초점거리 (기본: 캘리브레이션에 적힌 값 또는 렌즈 제원)")
    parser.add_argument("--pitch-mm", default="105")
    parser.add_argument("--fps", type=float, help="영상의 초당 프레임 (기본: 녹화할 때의 속도)")
    parser.add_argument("--width", type=int, default=1920, help="영상의 가로 픽셀 수")
    parser.add_argument("--out", default="output/ar_touch")
    parser.add_argument("--debug", help="프레임마다 손 영역 확인 그림을 저장할 폴더")
    parser.add_argument("--stitched-only", action="store_true", help="원본 3x3 없이 통합 화면만 영상으로 만든다")
    args = parser.parse_args()

    started = time.time()
    raw = Path(args.raw)
    sets = list_sets(raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    calibration = S.load_calibration(args.calibration)
    first = P.read_set(sets[0])
    S.check_frame_size(first[0], calibration)
    width, height = calibration["image_size"]

    # ① 배경
    if args.background:
        background = [frame.astype(np.float32) for frame in P.read_set(Path(args.background))]
        print(f"[배경] 따로 찍은 세트 {args.background}")
    else:
        background = median_background(sets, args.background_frames)
        print(f"[배경] 녹화의 처음 {min(args.background_frames, len(sets))} 프레임의 중간값")

    # ②③ 합성 준비
    stitcher = CenterStitcher(calibration, [np.clip(b, 0, 255).astype(np.uint8) for b in background])
    layout = stitcher.layout
    print("[밝기 맞춤] 카메라별 배율(G): " + " ".join(f"{g[1]:.2f}" for g in stitcher.gains))

    # 잘라 낼 범위(안쪽 직사각형)와 시야
    fov = F.measure_fov(calibration, F.parse_pitch(args.pitch_mm), args.plane_m)
    ox, oy = layout["origin"]
    rx0, ry0, rx1, ry1 = fov["stitched"]["rect"]
    x0, y0, x1, y1 = int(math.ceil(rx0 - ox)), int(math.ceil(ry0 - oy)), int(math.floor(rx1 - ox)), int(math.floor(ry1 - oy))

    # 공의 크기 (화면 픽셀): 실제 지름 size 인 공이 (평면 − lift) 거리에 있을 때
    focal = args.focal_px or calibration.get("fan", {}).get("focal_px") or F.focal_pixels(width, args.plane_m * 1000)
    plane = args.plane_m * 1000
    radius = (args.ball_size / 2) * focal / (plane - args.ball_lift)
    shadow = args.ball_lift * A.LIGHT[:2] / A.LIGHT[2] * focal / plane          # 그림자가 떨어지는 자리까지의 화면 이동량

    # 영상으로 만들 프레임들 (배경은 위에서 이미 전체 녹화의 앞부분으로 구했다)
    recorded = len(sets)
    sets = sets[args.start:args.end:args.step]
    if not sets:
        raise SystemExit("--start / --end / --step 으로 고른 프레임이 없습니다.")

    # ④ 첫 번째 훑기: 가운데 카메라만 읽어 손 영역을 구한다 (공의 자리를 정하려고)
    center_name = f"cam_{S.CENTER // S.GRID_COLS}_{S.CENTER % S.GRID_COLS}"
    print(f"[손 찾기] {len(sets)} 프레임, 가운데 카메라 {center_name}")
    masks, tips = [], []
    for folder in sets:
        frame = S.read_first_frame(next(folder.glob(center_name + ".*")))
        mask = hand_mask(frame, background[S.CENTER])
        masks.append(mask)
        tips.append(entry_and_tip(mask))
    present = sum(mask.any() for mask in masks)
    print(f"   손이 보인 프레임 {present} / {len(sets)}")

    if args.ball_pos == "auto":
        position, why = choose_ball_position(tips, radius, (height, width))
        if position is None:
            position = np.array([width / 2, height / 2])
            print(f"   공의 자리: 자동으로 못 정해서 한가운데에 둔다 ({why})")
        else:
            print(f"   공의 자리: ({position[0]:.0f}, {position[1]:.0f}) — {why}")
    else:
        fx, fy = (float(v) for v in args.ball_pos.split(","))
        position = np.array([fx * width, fy * height])
    ball = {"center": stitcher.center_to_canvas_point(*position), "radius": float(radius), "shadow_offset": shadow}
    print(f"   공: 지름 {args.ball_size:.0f}mm = 화면 반지름 {radius:.0f}픽셀, 평면 앞 {args.ball_lift:.0f}mm")
    palm_positions, held = None, None
    if args.ball_mode == "palm":
        anchors = [palm_anchor(m, t, radius, width) for m, t in zip(masks, tips)]
        held = [a is not None for a in anchors]
        first_hold = next((a for a in anchors if a is not None), None)
        if first_hold is None:
            raise SystemExit("--ball-mode palm: 손바닥을 찾은 프레임이 없습니다")
        palm_positions, current = [], first_hold.copy()
        for a in anchors:
            if a is not None:
                current = PALM_SMOOTH * a + (1 - PALM_SMOOTH) * current
            palm_positions.append(current.copy())
        print(f"   [손바닥 모드] 공이 손바닥 위에 있는 프레임 {sum(held)} / {len(held)}, 처음 자리 ({first_hold[0]:.0f}, {first_hold[1]:.0f})")

    # 공의 자리(원)를 캔버스에서 미리 잡아 둔다 → 프레임마다 "원 안의 몇 %가 손인가"를 센다
    canvas_w, canvas_h = layout["canvas_size"]
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w]
    disc = (xx - ball["center"][0]) ** 2 + (yy - ball["center"][1]) ** 2 <= radius ** 2

    # 영상 화면 구성: 왼쪽 원본 3x3, 오른쪽 통합 영상 (같은 높이, 전체 가로가 --width)
    gap = 18
    grid_aspect = (3 * width + 2 * 6) / (3 * height + 2 * 6)
    view_aspect = (x1 - x0) / (y1 - y0)
    panel_h = int((args.width - gap) / (grid_aspect + view_aspect)) // 2 * 2
    if args.stitched_only:
        panel_h = int(args.width / view_aspect) // 2 * 2                      # 통합 화면만: 가로 전체를 통합 화면이 쓴다
    fps = args.fps or (recorded_fps(raw, recorded) or 4.0) / args.step        # 솎아 쓰면 그만큼 느리게 틀어야 실제 속도와 같다
    path = out / ("ar_touch_stitched.mp4" if args.stitched_only else "ar_touch.mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (args.width, panel_h))
    if args.debug:
        Path(args.debug).mkdir(parents=True, exist_ok=True)

    # ⑤⑥ 두 번째 훑기: 합성 + 공 + 손 덮기
    print(f"[합성] {args.width}x{panel_h}, 초당 {fps:.1f} 프레임")
    touches, overlaps = [], []
    best = (-1.0, None, None)                     # (겹친 비율, 통합 그림, 원본 격자) — 손이 공에 가장 많이 겹친 순간
    for n, folder in enumerate(sets):
        frames = P.read_set(folder)
        plain = stitcher.stitch(frames)
        hand = stitcher.to_canvas(masks[n])                                    # 0~1, 캔버스 크기
        if palm_positions is not None:          # 손바닥 모드: 공이 손을 따라간다. 손바닥 위에 있으면 "닿음"
            ball = dict(ball, center=stitcher.center_to_canvas_point(*palm_positions[n]))
            position = palm_positions[n]
            touch = held[n]
            moved = float(np.linalg.norm(palm_positions[n] - palm_positions[n - 1])) if n else 0.0
            overlap = (1.0 / (1.0 + moved)) if touch else 0.0               # 사진 고르기용: 손바닥 위에서 가장 덜 움직인 순간
        else:
            overlap = float(hand[disc].mean()) if disc.any() else 0.0
            touch = overlap >= P.TOUCH_MIN
        result = plain.copy()
        if palm_positions is None:              # 손바닥 위의 공은 벽에 그림자를 드리우지 않는 것으로 (손이 벽에서 멀다)
            P.draw_ball_shadow(result, ball)
        P.draw_ball(result, ball, P.BALL_TOUCHED if touch else P.BALL_COLOR, ring=touch)
        soft = cv2.GaussianBlur(hand, (0, 0), 1.5)[..., None]                  # 손 가장자리를 1~2픽셀 부드럽게
        result = result * (1 - soft) + plain * soft                            # 손 영역은 공을 그리기 전의 픽셀로 되돌린다 = 손이 공 앞에
        view_full = np.clip(result[y0:y1, x0:x1], 0, 255).astype(np.uint8)

        grid = W.input_grid(frames, 1400)
        if args.stitched_only:
            frame_out = cv2.resize(view_full, (args.width, panel_h), interpolation=cv2.INTER_AREA)
            W.corner_label(frame_out, "Stitched + virtual object")
        else:
            left = cv2.resize(grid, (int(round(panel_h * grid.shape[1] / grid.shape[0])), panel_h), interpolation=cv2.INTER_AREA)
            view = cv2.resize(view_full, (args.width - gap - left.shape[1], panel_h), interpolation=cv2.INTER_AREA)
            W.corner_label(view, "Stitched + virtual object")
            frame_out = np.full((panel_h, args.width, 3), 255, np.uint8)
            frame_out[:, :left.shape[1]] = left
            frame_out[:, left.shape[1] + gap:] = view
        writer.write(frame_out)

        touches.append(bool(touch))
        overlaps.append(round(overlap, 4))
        if overlap > best[0]:
            best = (overlap, view_full.copy(), grid)
        if args.debug:
            shown = frames[S.CENTER].copy()
            shown[masks[n]] = (0.5 * shown[masks[n]] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)     # 찾은 손 영역을 노랗게
            cv2.circle(shown, (int(position[0]), int(position[1])), int(radius), (0, 200, 0) if touch else (0, 90, 235), 3, cv2.LINE_AA)
            S.save_image(Path(args.debug) / f"{folder.name}.jpg", cv2.resize(shown, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        if n % 10 == 0 or n == len(sets) - 1:
            print(f"   {folder.name}: 손 {'있음' if masks[n].any() else '없음'}, 공에 겹친 비율 {overlap:.2f}{' → 닿음' if touch else ''}")
    writer.release()
    W.to_h264(path)

    # 사진: 손이 공에 가장 많이 겹친 순간
    if best[1] is not None:
        still = best[1]
        W.corner_label(still, "Stitched + virtual object")
        S.save_image(out / "still_stitched.jpg", still)
        S.save_image(out / "still_input_grid.jpg", best[2])
    info = {"raw": str(raw), "frames": len(sets), "fps": fps, "calibration": str(args.calibration), "plane_m": args.plane_m,
            "ball": {"center_in_center_camera_px": [float(position[0]), float(position[1])], "radius_px": float(radius),
                     "size_mm": args.ball_size, "lift_mm": args.ball_lift, "placement": args.ball_pos, "mode": args.ball_mode},
            "range": {"start": args.start, "end": args.end, "step": args.step, "recorded_frames": recorded},
            "hand_frames": int(present), "touch_frames": int(sum(touches)), "overlap": overlaps,
            "stitched_deg": fov["stitched"]["deg"], "center_deg": fov["center"]["deg"],
            "note": "후처리. 가림은 2차원(손이 항상 공 앞), 닿음은 화면에서 겹친 넓이로 판정"}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료: {len(sets)} 프레임 (손 {present}, 닿음 {sum(touches)}), {time.time() - started:.0f}초 → {path}")


if __name__ == "__main__":
    main()
