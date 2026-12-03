"""
depth_multi.py — 카메라 여러 대(1x4)의 깊이를 하나로 합친다: "카메라 2대(1x2)보다 4대(1x4)가 나은가"를 같은 장면에서 비교한다

═══════════════════════════════════════════════════════════════════════════
 무엇을 하나
═══════════════════════════════════════════════════════════════════════════

 기준 카메라 한 대를 정하고(기본: 안쪽의 cam_0_1), 나머지 카메라 각각과 짝을 지어 깊이 지도를 구한다(depth.py 의 방법 그대로).
 깊이 지도는 모두 "기준 카메라 영상의 픽셀"에 놓이므로 픽셀마다 최대 3개의 측정값이 생긴다. 이것을 합친다.

     cam_0_0   cam_0_1   cam_0_2   cam_0_3            기준 = cam_0_1 일 때의 짝:
        ●────────◎────────●────────●                    왼쪽 60mm (cam_0_0), 오른쪽 60mm (cam_0_2), 오른쪽 120mm (cam_0_3)

═══════════════════════════════════════════════════════════════════════════
 왜 여러 대가 유리한가 (2대의 약점 세 가지)
═══════════════════════════════════════════════════════════════════════════

 ① 한쪽에만 보이는 곳
     2대는 두 카메라가 함께 보는 곳에서만 깊이가 나온다. 기준 영상의 한쪽 끝과, 앞 물체에 가려진 뒤쪽은 비게 된다.
     짝이 왼쪽에도 오른쪽에도 있으면 한쪽 짝에서 가려진 곳을 반대쪽 짝이 본다.

 ② 틀린 짝 (반복 무늬)
     줄무늬처럼 옆으로 밀어도 똑같아 보이는 무늬에서는 2대가 엉뚱한 자리를 짝으로 고르기도 한다. 그 답이 틀렸는지 2대로는 알 수 없다.
     간격이 다른 짝은 틀리더라도 "서로 다른 값으로" 틀린다(같은 무늬 주기가 간격에 따라 다른 깊이에 해당하므로).
     그래서 두 짝 이상이 같은 깊이를 말하는 것만 받아들이면 틀린 짝이 걸러진다.

 ③ 잡음과 정밀도
     깊이의 오차는 (거리² ÷ (초점거리 × 간격)) × (시차의 오차) 다. 간격이 넓은 짝일수록 같은 시차 오차에서 깊이가 정밀하다.
     넓은 짝은 정밀하지만 함께 보는 범위가 좁고, 좁은 짝은 범위가 넓지만 거칠다. 합치면 둘 다 얻는다:
     측정값을 "간격의 제곱"으로 가중해 평균한다(분산의 역수에 비례하는 가중치 = 오차가 가장 작아지는 평균).

═══════════════════════════════════════════════════════════════════════════
 합치는 순서 (픽셀마다)
═══════════════════════════════════════════════════════════════════════════

 1. 짝끼리 맞추기 (--no-align 으로 끌 수 있다)
     짝마다 보정(캘리브레이션)을 따로 했기 때문에 깊이가 짝마다 조금씩 치우쳐 있다(실제 촬영에서 0.5% 안팎).
     그대로 합치면 "짝 A 만 보는 곳"과 "A·B 가 함께 보는 곳"의 경계에 계단이 생긴다.
     가장 많은 픽셀을 본 짝을 기준 삼아, 다른 짝의 값(1/깊이)을 일차식  u' = a·u + b  로 옮겨 맞춘다.
     (a, b 는 두 짝이 함께 본 픽셀들에서 구한다. 어느 짝이 "참"인지는 알 수 없으므로 절대 축척은 기준 삼은 짝의 것이 된다.)

 2. 뜻이 맞는 무리 찾기
     측정값 하나를 중심으로 잡고, 그것과 "허용 오차 안에서 같은" 측정값을 센다. 가장 많이 모이는 무리를 고른다.
     허용 오차 = --tol-mm + (시차 --tol-px 픽셀이 뜻하는 깊이 차이, 두 짝의 것을 더함). 간격이 좁은 짝일수록 넉넉하게 봐준다.

 3. 받아들일지 정하기
     - 두 짝 이상이 뜻이 맞으면: 그 무리의 가중 평균을 쓴다 ("확인된 깊이")
     - 측정값이 하나뿐이면: 그대로 쓴다 ("확인 안 된 깊이". --min-support 2 를 주면 버린다)
     - 측정값이 둘 이상인데 서로 다 다르면: 버린다 (틀린 짝이 섞여 있다는 뜻이므로)

═══════════════════════════════════════════════════════════════════════════
 실행
═══════════════════════════════════════════════════════════════════════════
    # 가짜 데이터 (정답이 있어서 오차가 함께 출력된다)
    python make_depth_data.py --layout 1x4 --pitch 60,60 --distance 920 --out data_depth/row4_60mm
    python depth_multi.py data_depth/row4_60mm --zmin 800 --zmax 1120

    # 실제 1x4 촬영본 (쌍마다 보정 파일이 따로 있다: rig_0-1.json, rig_1-2.json, ...)
    python depth_multi.py <세트 폴더> --rig-pattern "experiments/depth_1x4/results/rig_{a}-{b}.json" --zmin 820 --zmax 1020 --scale 0.5 --plane

    --ref 0_1 --others 0_0,0_2,0_3    기준 카메라와 짝 카메라들 (기본값)
    --pairs-table                     6가지 쌍 각각의 통계표도 만든다 (1x2 를 어느 두 대로 하는 것이 좋은지 비교)
    --plane                           평평한 판을 찍은 세트: 평면을 맞춰 "판에서 벗어난 정도"(= 깊이 잡음)를 잰다
    --out output/depth_multi          출력 폴더

 출력
    compare.jpg          기준 영상 | 짝별 깊이 지도 | 합친 깊이 지도 | 두 짝 이상이 확인한 깊이만
    fused/               합친 결과 (depth.npy, depth_16bit.png, depth_color.png, input.jpg, info.json). make_depth_figures.py 에 그대로 넣을 수 있다
    support.png          픽셀마다 뜻이 맞은 짝의 수 (어두운 회색 = 1, 밝은 회색 = 2, 흰색 = 3)
    summary.json / summary.md   통계표
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import depth as D
import stitch as S

TOL_PX = 1.0     # 뜻이 맞는지 볼 때 봐주는 시차의 오차 (계산 해상도의 픽셀)
TOL_MM = 2.0     # 거기에 더해 봐주는 깊이 차이 (mm). 짝끼리 맞춘 뒤에도 남는 작은 치우침을 위한 것


# ═══════════════════════════════════════════════════════════════════════════
#  보정값 읽기: 파일 하나에 전부 있는 경우(가짜 데이터)와 쌍마다 따로 있는 경우(실제 촬영)
# ═══════════════════════════════════════════════════════════════════════════

def load_pair(folder: Path, rig_path: str | None, rig_pattern: str | None, name_a: str, name_b: str):
    """두 카메라의 보정값을 읽는다. 반환: (카메라 a, 카메라 b, 보정한 영상 크기)

    쌍마다 보정 파일이 따로 있을 때(--rig-pattern)는 열 번호가 작은 쪽을 {a}, 큰 쪽을 {b} 에 넣어 파일 이름을 만든다.
    그 파일 안의 좌표계는 쌍마다 다르지만(각자 왼쪽 카메라가 원점), 한 쌍 안에서만 쓰므로 상관없다.
    """
    if rig_pattern:
        cols = sorted(int(n.split("_")[-1]) for n in (name_a, name_b))
        rig = D.load_rig(rig_pattern.format(a=cols[0], b=cols[1]))
    else:
        rig = D.load_rig(rig_path or folder / "rig.json")
    return D.find_camera(rig, name_a), D.find_camera(rig, name_b), rig["image_size"]


def read_scaled(folder: Path, name: str, scale: float) -> np.ndarray:
    """영상을 읽고 scale 배로 줄인다 (INTER_AREA = 여러 픽셀의 평균. 노이즈도 함께 줄어든다)."""
    image = D.read_image(folder, name if name.startswith("cam_") else f"cam_{name}")
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


# ═══════════════════════════════════════════════════════════════════════════
#  1. 짝끼리 맞추기
# ═══════════════════════════════════════════════════════════════════════════

def align_pairs(depths: list[np.ndarray], labels: list[str]) -> tuple[list[np.ndarray], list[dict]]:
    """짝마다 조금씩 다른 치우침을 없앤다. 가장 많은 픽셀을 본 짝에 나머지를 맞춘다.

    1/깊이(u)에 일정한 값을 더해 맞춘다:  u' = u + b.   b = 두 짝이 함께 본 픽셀들에서 (기준 짝의 u − 이 짝의 u)의 중앙값.
    왜 1/깊이인가: 시차는 1/깊이에 비례한다. 보정에서 두 카메라의 각도가 조금 틀리면 시차 전체가 일정한 픽셀만큼 밀리는데,
    그것이 1/깊이에 "일정한 값을 더한 것"으로 나타난다. (깊이 자체는 거리에 따라 다르게 밀리므로 더하기 하나로 표현되지 않는다.)
    중앙값을 쓰는 이유: 틀린 짝(크게 벗어난 값)이 섞여 있어도 절반이 넘지 않는 한 끌려가지 않는다.
    (배율까지 함께 맞추는 일차식 u' = a·u + b 도 시험했으나, 깊이가 드문드문 구해지는 실제 촬영에서 a 가 불안정해 엉뚱하게 10mm 를 옮긴 적이 있다.)
    """
    counts = [int((d > 0).sum()) for d in depths]
    primary = int(np.argmax(counts))
    aligned, notes = [], []
    for k, depth in enumerate(depths):
        both = (depth > 0) & (depths[primary] > 0)
        note = {"pair": labels[k], "primary": k == primary, "b": 0.0, "common": int(both.sum()), "shift_mm": 0.0}
        if k == primary or note["common"] < 5000:      # 함께 본 픽셀이 너무 적으면 맞출 근거가 없다 → 그대로 둔다
            aligned.append(depth)
            notes.append(note)
            continue
        b = float(np.median(1.0 / depths[primary][both].astype(np.float64) - 1.0 / depth[both].astype(np.float64)))
        moved = np.where(depth > 0, 1.0 / np.maximum(1.0 / np.maximum(depth, 1e-6) + b, 1e-9), 0).astype(np.float32)
        z0 = float(np.median(depth[both]))
        note.update(b=b, shift_mm=float(1.0 / (1.0 / z0 + b) - z0), at_mm=z0)   # 맞추면서 깊이가 얼마나 옮겨졌는지 (장면의 가운데 깊이에서)
        aligned.append(moved)
        notes.append(note)
    return aligned, notes


# ═══════════════════════════════════════════════════════════════════════════
#  2~3. 합치기
# ═══════════════════════════════════════════════════════════════════════════

def fuse(depths: list[np.ndarray], baselines: list[float], focal: float, tol_px: float = TOL_PX, tol_mm: float = TOL_MM,
         min_support: int = 1) -> dict:
    """짝별 깊이 지도(모두 기준 카메라의 격자, 0 = 없음)를 하나로 합친다.

    반환: {"depth": 합친 깊이 [h, w],  "support": 뜻이 맞은 짝의 수 [h, w] (0 = 깊이 없음),
           "measured": 측정값이 있던 짝의 수 [h, w],  "conflict": 측정값이 둘 이상인데 서로 달라서 버린 곳 [h, w] bool}
    """
    Z = np.stack(depths).astype(np.float64)                          # [n, h, w]
    valid = Z > 0
    n = len(depths)
    B = np.array(baselines, np.float64).reshape(n, 1, 1)
    # 시차가 tol_px 만큼 틀렸을 때의 깊이 차이: 거리² ÷ (초점거리 × 간격) × tol_px. 간격이 좁은 짝일수록 크다
    sigma = tol_px * Z ** 2 / (focal * B)

    # 측정값 i 를 중심으로 잡았을 때 뜻이 맞는 측정값들(자기 자신 포함)
    best_count = np.zeros(Z.shape[1:], np.int32)
    best_score = np.full(Z.shape[1:], -1.0)
    best_group = np.zeros_like(valid)
    for i in range(n):
        agree = valid & valid[i] & (np.abs(Z - Z[i]) <= tol_mm + sigma + sigma[i])      # [n, h, w]
        count = agree.sum(axis=0)
        # 같은 수가 모였으면 "간격의 합이 큰" 무리를 고른다 (더 정밀한 측정이 들어 있는 쪽)
        score = count + 1e-3 * (agree * B).sum(axis=0) / B.sum()
        better = score > best_score
        best_score = np.where(better, score, best_score)
        best_count = np.where(better, count, best_count)
        best_group = np.where(better[None], agree, best_group)

    measured = valid.sum(axis=0)
    # 무리의 가중 평균: 1/깊이를 간격² 으로 가중 (깊이 오차의 분산이 1/간격² 에 비례하므로, 그 역수가 가장 좋은 가중치다)
    weight = best_group * B ** 2
    inverse = (weight / np.maximum(Z, 1e-9)).sum(axis=0) / np.maximum(weight.sum(axis=0), 1e-9)
    fused = np.where(best_count > 0, 1.0 / np.maximum(inverse, 1e-12), 0)

    conflict = (measured >= 2) & (best_count < 2)                    # 여러 짝이 봤는데 서로 다른 값을 말한 곳 → 틀린 짝이 섞였다
    accept = (best_count >= 2) | ((measured == 1) & (min_support <= 1))
    fused = np.where(accept, fused, 0).astype(np.float32)
    return {"depth": fused, "support": np.where(accept, best_count, 0).astype(np.uint8), "measured": measured.astype(np.uint8),
            "conflict": conflict}


# ═══════════════════════════════════════════════════════════════════════════
#  통계와 그림
# ═══════════════════════════════════════════════════════════════════════════

def load_truth(folder: Path, name: str):
    """가짜 데이터의 정답을 읽는다. 반환: (정답 깊이, 물체 번호 그림, 물체 이름들) 또는 없으면 (None, None, None)"""
    path = folder / "depth" / f"cam_{name}.npy"
    if not path.exists():
        return None, None, None
    labels = names = None
    label_path = folder / "labels" / f"cam_{name}.png"
    if label_path.exists() and (folder / "ground_truth.json").exists():
        labels = cv2.imdecode(np.fromfile(str(label_path), np.uint8), cv2.IMREAD_GRAYSCALE)
        names = [o["name"] for o in json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))["objects"]]
    return np.load(path), labels, names


def fit_reference_plane(depth: np.ndarray, K: np.ndarray):
    """깊이 지도에 평면 z = a·x + b·y + c 를 맞추고 계수 (a, b, c) 를 돌려준다 (크게 벗어난 점은 빼고 되풀이). 점이 모자라면 None.

    평평한 판을 찍은 세트에서는 이 평면이 "정답 대신"이 된다: 판 위의 모든 점은 이 평면에 있어야 하므로,
    평면에서 조금 벗어난 정도는 잡음이고 크게 벗어난 점은 틀린 짝이다.
    """
    v, u = np.nonzero(depth > 0)
    if len(u) < 2000:
        return None
    pick = np.random.default_rng(0).choice(len(u), min(len(u), 200000), replace=False)     # 계산을 줄이려고 20만 점만
    z = depth[v[pick], u[pick]].astype(np.float64)
    A = np.stack([(u[pick] - K[0, 2]) / K[0, 0] * z, (v[pick] - K[1, 2]) / K[1, 1] * z, np.ones(len(z))], axis=1)
    keep = np.ones(len(z), bool)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        residual = z - A @ coef
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        keep = np.abs(residual) < max(3 * spread, 0.5)
    return coef


def plane_deviation(depth: np.ndarray, K: np.ndarray, coef) -> dict:
    """기준 평면에서 벗어난 정도. noise = 평면 근처(깊이의 1% 안)에 있는 점들의 RMS, bad = 1% 넘게 벗어난 점의 비율(%)."""
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype(np.float64)
    residual = z - (coef[0] * (u - K[0, 2]) / K[0, 0] * z + coef[1] * (v - K[1, 2]) / K[1, 1] * z + coef[2])
    near = np.abs(residual) <= 0.01 * z
    return {"plane_noise": float(np.sqrt((residual[near] ** 2).mean())) if near.any() else float("nan"),
            "plane_bad": 100.0 * float((~near).mean()) if len(z) else float("nan")}


def measure(depth: np.ndarray, camera: dict, truth, plane: bool, reference_plane=None) -> dict:
    """깊이 지도 하나의 통계: 구한 비율, (정답이 있으면) 오차, (평면 세트면) 판에서 벗어난 정도.

    truth = load_truth 의 반환값 (정답 깊이, 물체 번호 그림, 물체 이름들)
    reference_plane = fit_reference_plane 의 계수. 주면 그 평면을 기준으로 잡음과 틀린 점의 비율을 잰다
    """
    row = {"filled": 100.0 * float((depth > 0).mean())}
    if truth[0] is not None:
        scores = D.score_depth(depth, *truth)
        score = scores["all"]
        row.update(median=score["median"], rmse=score["rmse"], bad=score["bad"])
        if "stripes" in scores:     # 반복 무늬(세로 줄무늬) 구역: 2대가 가장 잘 틀리는 곳이라 따로 본다
            row.update(stripes_filled=scores["stripes"]["filled"], stripes_bad=scores["stripes"]["bad"])
    if plane and (depth > 0).sum() > 1000:
        fitted = D.fit_plane(depth, camera)
        row.update(plane_depth=fitted["center_depth"], plane_rms=fitted["rms"], plane_inliers=fitted["inliers"],
                   tilt_x=fitted["tilt_x_deg"], tilt_y=fitted["tilt_y_deg"])
    if reference_plane is not None and (depth > 0).any():
        row.update(plane_deviation(depth, camera["K"], reference_plane))
    return row


def format_table(rows: list[tuple[str, dict]]) -> str:
    """통계표를 마크다운 표로 만든다. 있는 항목만 열로 넣는다."""
    columns = [("filled", "구한 픽셀 %", "{:.1f}"), ("median", "오차 중앙값 mm", "{:.2f}"), ("rmse", "오차 RMS mm", "{:.2f}"),
               ("bad", "크게 틀린 픽셀 %", "{:.2f}"), ("stripes_filled", "줄무늬: 구한 %", "{:.1f}"), ("stripes_bad", "줄무늬: 크게 틀린 %", "{:.1f}"),
               ("plane_depth", "판까지 mm", "{:.1f}"), ("plane_noise", "판 기준 잡음 RMS mm", "{:.2f}"),
               ("plane_bad", "판에서 1% 넘게 벗어난 %", "{:.2f}")]
    used = [c for c in columns if any(c[0] in row for _, row in rows)]
    lines = ["| 구성 | " + " | ".join(c[1] for c in used) + " |", "|---|" + "---|" * len(used)]
    for name, row in rows:
        lines.append(f"| {name} | " + " | ".join(c[2].format(row[c[0]]) if c[0] in row else "-" for c in used) + " |")
    return "\n".join(lines)


def panel(image: np.ndarray, text: str, height: int) -> np.ndarray:
    """그림 한 칸: 높이를 맞추고 왼쪽 위에 글자를 쓴다 (OpenCV 는 한글을 못 써서 영문으로 쓴다)."""
    image = cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height), interpolation=cv2.INTER_AREA)
    for color, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, thick, cv2.LINE_AA)
    return image


def save_depth_folder(out: Path, depth: np.ndarray, image: np.ndarray, camera: dict, info: dict, zmin: float, zmax: float):
    """depth.py 와 같은 형식으로 저장한다 (make_depth_figures.py 가 그대로 읽을 수 있게)."""
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "depth.npy", depth)
    S.save_image(out / "depth_16bit.png", np.clip(np.rint(depth * 20), 0, 65535).astype(np.uint16))    # 단위 0.05mm
    S.save_image(out / "depth_color.png", D.colorize_depth(depth, zmin, zmax))
    S.save_image(out / "input.jpg", image)
    full = {"K": camera["K"].tolist(), "image_size": [image.shape[1], image.shape[0]], "zmin": zmin, "zmax": zmax,
            "filled_percent": 100 * float((depth > 0).mean()), **info}
    (out / "info.json").write_text(json.dumps(full, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="카메라 여러 대의 깊이를 합쳐 2대와 비교한다 (1x4)")
    parser.add_argument("folder", help="영상 폴더 (cam_행_열.png|jpg, 또는 그것들이 든 images 폴더의 상위 폴더)")
    parser.add_argument("--rig", help="카메라 전부가 든 보정값 파일 (기본: <folder>/rig.json)")
    parser.add_argument("--rig-pattern", help="쌍마다 보정 파일이 따로 있을 때의 이름 틀. 예: results/rig_{a}-{b}.json ({a} < {b} 는 열 번호)")
    parser.add_argument("--ref", default="0_1", help="기준 카메라")
    parser.add_argument("--others", default="0_0,0_2,0_3", help="짝 카메라들 (쉼표로 구분)")
    parser.add_argument("--zmin", type=float, required=True, help="장면에서 가장 가까운 깊이 mm")
    parser.add_argument("--zmax", type=float, required=True, help="장면에서 가장 먼 깊이 mm")
    parser.add_argument("--scale", type=float, default=1.0, help="영상을 이 비율로 줄여 계산한다 (원본 3072x2048 이면 0.5 권장)")
    parser.add_argument("--tol-px", type=float, default=TOL_PX)
    parser.add_argument("--tol-mm", type=float, default=TOL_MM)
    parser.add_argument("--min-support", type=int, default=1, choices=(1, 2), help="2 로 주면 두 짝 이상이 확인한 깊이만 남긴다")
    parser.add_argument("--no-align", action="store_true", help="짝끼리 맞추는 단계를 건너뛴다")
    parser.add_argument("--plane", action="store_true", help="평평한 판을 찍은 세트: 평면을 맞춰 깊이 잡음을 잰다")
    parser.add_argument("--pairs-table", action="store_true", help="6가지 쌍 각각(왼쪽 카메라 기준)의 통계표도 만든다")
    parser.add_argument("--out", default="output/depth_multi")
    args = parser.parse_args()

    folder, out = Path(args.folder), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    others = [n.strip() for n in args.others.split(",") if n.strip()]
    ref_image = read_scaled(folder, args.ref, args.scale)
    size = (ref_image.shape[1], ref_image.shape[0])
    truth = load_truth(folder, args.ref)                                # 가짜 데이터에만 있다

    # ── 짝마다 깊이 구하기 (모두 기준 카메라의 격자에) ──
    depths, baselines, labels, rows = [], [], [], []
    ref_camera = focal = None
    for name in others:
        start = time.time()
        ref, other, calibrated_size = load_pair(folder, args.rig, args.rig_pattern, args.ref, name)
        ref, other = D.scale_camera(ref, calibrated_size, size), D.scale_camera(other, calibrated_size, size)
        result = D.estimate_depth_from(ref_image, read_scaled(folder, name, args.scale), ref, other, args.zmin, args.zmax)
        side = "L" if (other["R"] @ (ref["C"] - other["C"]))[0] > 0 else "R"     # 짝이 기준의 왼쪽(L)에 있는가 오른쪽(R)에 있는가
        label = f"{args.ref}+{name} ({side}, {result['rect']['baseline']:.0f}mm)"
        depths.append(result["depth"])
        baselines.append(result["rect"]["baseline"])
        labels.append(label)
        if ref_camera is None:
            ref_camera, focal = ref, result["rect"]["focal"]
        print(f"   {label}: 깊이를 구한 픽셀 {100 * (result['depth'] > 0).mean():.1f}%, {time.time() - start:.1f}초")

    # ── 합치기 ──
    used, notes = (depths, []) if args.no_align else align_pairs(depths, labels)
    for note in notes:
        if not note["primary"] and note["common"] >= 5000:
            print(f"   맞추기: {note['pair']} → 장면 가운데({note['at_mm']:.0f}mm)에서 {note['shift_mm']:+.2f}mm 옮김 (함께 본 픽셀 {note['common']})")
    fused = fuse(used, baselines, focal, args.tol_px, args.tol_mm, args.min_support)

    confirmed = np.where(fused["support"] >= 2, fused["depth"], 0)
    # 평면 세트: 두 짝 이상이 확인한 점들로 기준 평면을 하나 정하고, 모든 구성을 그 평면에 대어 본다 (같은 잣대로 비교하려고)
    reference_plane = None
    if args.plane:
        reference_plane = fit_reference_plane(confirmed, ref_camera["K"])
        if reference_plane is None:
            reference_plane = fit_reference_plane(fused["depth"], ref_camera["K"])
    for label, depth in zip(labels, depths):
        rows.append((f"2대: {label}", measure(depth, ref_camera, truth, args.plane, reference_plane)))
    rows.append((f"{len(others) + 1}대 합침", measure(fused["depth"], ref_camera, truth, args.plane, reference_plane)))
    rows.append((f"{len(others) + 1}대 합침 (두 짝 이상이 확인한 곳만)", measure(confirmed, ref_camera, truth, args.plane, reference_plane)))

    table = format_table(rows)
    extra = (f"측정값이 서로 달라서 버린 픽셀 {100 * fused['conflict'].mean():.2f}%, "
             f"뜻이 맞은 짝의 수: 1개 {100 * (fused['support'] == 1).mean():.1f}% / 2개 {100 * (fused['support'] == 2).mean():.1f}% / "
             f"3개 이상 {100 * (fused['support'] >= 3).mean():.1f}%")
    print("\n" + table + "\n\n" + extra)

    # ── 6가지 쌍 비교표 (각 쌍의 왼쪽 카메라 기준. 격자가 서로 달라서 합치지는 않고 통계만 낸다) ──
    pair_rows = []
    if args.pairs_table:
        names = sorted({args.ref, *others}, key=lambda n: int(n.split("_")[-1]))
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                left, right, calibrated_size = load_pair(folder, args.rig, args.rig_pattern, names[i], names[j])
                left_image = read_scaled(folder, names[i], args.scale)
                left, right = D.scale_camera(left, calibrated_size, size), D.scale_camera(right, calibrated_size, size)
                result = D.estimate_depth(left_image, read_scaled(folder, names[j], args.scale), left, right, args.zmin, args.zmax)
                # 평면 세트에서는 쌍마다 자기 깊이 지도에 평면을 맞춰 그 평면을 기준으로 삼는다 (기준 카메라가 쌍마다 달라서 공통 평면을 쓸 수 없다)
                own_plane = fit_reference_plane(result["depth"], left["K"]) if args.plane else None
                pair_rows.append((f"{names[i]}+{names[j]} ({result['rect']['baseline']:.0f}mm)",
                                  measure(result["depth"], left, load_truth(folder, names[i]), args.plane, own_plane)))
                S.save_image(out / f"pair_{names[i]}-{names[j]}.png", D.colorize_depth(result["depth"], args.zmin, args.zmax))
        print("\n6가지 쌍 (각자 왼쪽 카메라 기준):\n" + format_table(pair_rows))

    # ── 저장 ──
    height = 480
    tiles = [panel(ref_image, f"input cam_{args.ref}", height)]
    for label, depth in zip(labels, depths):
        tiles.append(panel(D.colorize_depth(depth, args.zmin, args.zmax), f"2 cams: {label}  {100 * (depth > 0).mean():.0f}%", height))
    tiles.append(panel(D.colorize_depth(fused["depth"], args.zmin, args.zmax),
                       f"{len(others) + 1} cams fused  {100 * (fused['depth'] > 0).mean():.0f}%", height))
    tiles.append(panel(D.colorize_depth(confirmed, args.zmin, args.zmax),
                       f"{len(others) + 1} cams, confirmed by 2+ pairs  {100 * (confirmed > 0).mean():.0f}%", height))
    gap = np.full((height, 8, 3), 255, np.uint8)
    half = (len(tiles) + 1) // 2                                        # 두 줄로 놓는다
    lines = []
    for chunk in (tiles[:half], tiles[half:]):
        line = np.hstack([piece for tile in chunk for piece in (tile, gap)][:-1])
        lines.append(line)
    width = max(line.shape[1] for line in lines)
    lines = [cv2.copyMakeBorder(line, 0, 8, 0, width - line.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for line in lines]
    S.save_image(out / "compare.jpg", np.vstack(lines))
    S.save_image(out / "support.png", (np.array([0, 90, 180, 255], np.uint8)[np.minimum(fused["support"], 3)]))
    for k, (name, depth) in enumerate(zip(others, depths)):
        S.save_image(out / f"ref{args.ref}_with_{name}.png", D.colorize_depth(depth, args.zmin, args.zmax))
    save_depth_folder(out / "fused", fused["depth"], ref_image, ref_camera,
                      {"cams": [f"cam_{args.ref}"] + [f"cam_{n}" for n in others], "scale": args.scale, "baselines_mm": baselines,
                       "method": "pairwise SGBM + consistency fusion"}, args.zmin, args.zmax)
    summary = {"ref": args.ref, "others": others, "scale": args.scale, "zmin": args.zmin, "zmax": args.zmax,
               "tol_px": args.tol_px, "tol_mm": args.tol_mm, "min_support": args.min_support, "aligned": not args.no_align,
               "alignment": notes, "rows": [{"name": n, **r} for n, r in rows], "pairs": [{"name": n, **r} for n, r in pair_rows],
               "conflict_percent": 100 * float(fused["conflict"].mean()),
               "support_percent": {str(k): 100 * float((fused["support"] == k).mean()) for k in (1, 2, 3)}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "summary.md").write_text(table + "\n\n" + extra + ("\n\n6가지 쌍 (각자 왼쪽 카메라 기준):\n\n" + format_table(pair_rows) if pair_rows else "") + "\n",
                                    encoding="utf-8")
    print(f"완료 → {out}")


if __name__ == "__main__":
    main()
