"""
experiments/color_check.py — 카메라 9대의 색 차이(빨강·초록·파랑 배율)를 겹침 영역에서 잰다

estimate_vignetting.py 와 같은 방법(겹친 곳의 같은 점끼리 비교, 로그 최소제곱)을 색마다 따로 푼다.
    log I_j,c - log I_i,c = (log g_j,c - log g_i,c) + a_c·(ρ_j² - ρ_i²) + b_c·(ρ_j⁴ - ρ_i⁴)
결과 g_k,c 는 "같은 장면을 찍었을 때 카메라 k 의 색 c 가 기준 카메라(가운데)보다 몇 배로 나오는가"이다.
색조 차이는 빨강/초록, 파랑/초록 비율로 본다. 이 비율이 카메라마다 다르면 화이트밸런스(카메라별 색 비율)를 따로 맞춰야 한다.

또 기준 카메라의 흰 판 영역에서 R:G:B 를 재서, 판의 흰색이 정말 흰색으로 나오는지(전체 색감)도 알려 준다.

 사용법:  python experiments/color_check.py data/setC1_plane_blackbg_35ms [--json 결과.json]
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_rig as cr   # noqa: E402

GRID_STEP = 8
MAX_GRADIENT = 4.0
CENTER = 4               # 가운데 카메라 (cam_1_1) 를 기준으로


def main():
    parser = argparse.ArgumentParser(description="카메라별 색 배율 측정")
    parser.add_argument("folder")
    parser.add_argument("--json", help="결과를 저장할 파일")
    parser.add_argument("--min-value", type=float, default=20.0,
                        help="쓸 점의 가장 어두운 색 성분 하한 (판의 남색 띠처럼 한 성분이 어두운 곳을 쓰려면 낮춘다)")
    parser.add_argument("--min-samples", type=int, default=200, help="쌍마다 필요한 최소 점 수")
    args = parser.parse_args()

    names, claimed, images = cr.load_set(Path(args.folder))
    n = len(images)
    scale = cr.WORK_WIDTH / images[0].shape[1]
    small = [cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32) for img in images]
    blur = [cv2.GaussianBlur(s, (0, 0), 2) for s in small]
    gray = [cv2.cvtColor(s.astype(np.uint8), cv2.COLOR_BGR2GRAY) for s in small]
    grad = [np.hypot(cv2.Sobel(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2), cv2.CV_32F, 1, 0),
                     cv2.Sobel(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2), cv2.CV_32F, 0, 1)) / 8 for g in gray]
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=5000)
    feats = [sift.detectAndCompute(clahe.apply(g), None) for g in gray]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    h, w = gray[0].shape
    half_diag = np.hypot(w / 2, h / 2)

    def rho(x, y):
        return np.hypot(x - w / 2, y - h / 2) / half_diag

    ys, xs = np.mgrid[GRID_STEP // 2:h:GRID_STEP, GRID_STEP // 2:w:GRID_STEP]
    pts_i = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    samples = []    # (i, j, rho_i, rho_j, BGR_i, BGR_j)
    for i, j in combinations(range(n), 2):
        result = cr.match_pair(feats[i], feats[j], matcher)
        if result is None:
            continue
        pj = cv2.perspectiveTransform(pts_i[None], result[0])[0]
        inside = (pj[:, 0] >= 2) & (pj[:, 0] < w - 3) & (pj[:, 1] >= 2) & (pj[:, 1] < h - 3)
        pi_, pj_ = pts_i[inside], pj[inside]
        ci = blur[i][pi_[:, 1].astype(int), pi_[:, 0].astype(int)]
        cj = cv2.remap(blur[j], pj_[:, 0:1], pj_[:, 1:2], cv2.INTER_LINEAR).reshape(-1, 3)
        gi = grad[i][pi_[:, 1].astype(int), pi_[:, 0].astype(int)]
        lo = args.min_value
        ok = (ci.min(1) > lo) & (ci.max(1) < 245) & (cj.min(1) > lo) & (cj.max(1) < 245) & (gi < MAX_GRADIENT)
        print(f"   쌍 {names[i]}-{names[j]}: 쓸 점 {int(ok.sum())}개" + ("  (부족 → 뺌)" if ok.sum() < args.min_samples else ""))
        if ok.sum() < args.min_samples:
            continue
        samples.append((i, j, rho(pi_[ok, 0], pi_[ok, 1]), rho(pj_[ok, 0], pj_[ok, 1]), ci[ok], cj[ok]))
    if not samples:
        sys.exit("겹치는 쌍이 부족합니다")

    gains = np.zeros((n, 3))
    for c in range(3):
        rows, rhs = [], []
        for i, j, ri, rj, ci, cj in samples:
            A = np.zeros((len(ri), n + 2))
            A[:, j], A[:, i] = 1, -1
            A[:, n], A[:, n + 1] = rj ** 2 - ri ** 2, rj ** 4 - ri ** 4
            rows.append(A); rhs.append(np.log(cj[:, c]) - np.log(ci[:, c]))
        A = np.vstack(rows + [np.r_[np.zeros(n), 0, 0][None]])
        A[-1, CENTER] = 1                         # 기준 카메라의 로그 배율 = 0
        b = np.concatenate(rhs + [[0.0]])
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        resid = np.abs(A[:-1] @ sol - b[:-1]); keep = np.r_[resid < np.percentile(resid, 90), True]
        sol = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
        gains[:, c] = np.exp(sol[:n])

    # 기준 카메라의 흰 판: 밝고(상위 밝기) 무늬 없는 곳의 평균 색
    ref = blur[CENTER]
    bright = (cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2GRAY) > np.percentile(gray[CENTER], 80)) & (grad[CENTER] < 1.5)
    white = ref[bright].mean(0) if bright.sum() > 100 else ref.reshape(-1, 3).mean(0)

    used = {s[0] for s in samples} | {s[1] for s in samples}
    missing = [names[k] for k in range(n) if k not in used]
    if missing:
        print(f"※ 이 카메라들은 쓸 점이 없어 배율을 못 구함(1.000 으로 표시): {', '.join(missing)}")
    print(f"사용한 쌍 {len(samples)}개, 점 {sum(len(s[2]) for s in samples)}개 (기준 = 가운데 카메라 {names[CENTER]})")
    print("카메라별 색 배율 (가운데 카메라 = 1.000)            색조:  R/G     B/G")
    out = {}
    for k in sorted(range(n), key=lambda k: claimed[k]):
        b_, g_, r_ = gains[k]
        print(f"   [{claimed[k][0]},{claimed[k][1]}] {names[k]:>14}: B {b_:.3f}  G {g_:.3f}  R {r_:.3f}      {r_ / g_:.3f}   {b_ / g_:.3f}")
        out[names[k]] = {"position": list(claimed[k]), "B": round(float(b_), 4), "G": round(float(g_), 4), "R": round(float(r_), 4)}
    print(f"가운데 카메라의 흰 판 평균 색 BGR = ({white[0]:.1f}, {white[1]:.1f}, {white[2]:.1f})  "
          f"→ 흰색이 되려면 R×{white[1] / white[2]:.3f}, B×{white[1] / white[0]:.3f} (G 기준)")
    spread_rg = (gains[:, 2] / gains[:, 1]).max() / (gains[:, 2] / gains[:, 1]).min()
    spread_bg = (gains[:, 0] / gains[:, 1]).max() / (gains[:, 0] / gains[:, 1]).min()
    print(f"색조 차이(카메라 간 최대/최소): R/G {spread_rg:.3f}배, B/G {spread_bg:.3f}배")
    if args.json:
        Path(args.json).write_text(json.dumps({"gains": out, "center_white_bgr": [float(v) for v in white]},
                                              ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
