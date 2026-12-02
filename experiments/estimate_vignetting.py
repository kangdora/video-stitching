"""
experiments/estimate_vignetting.py — 9장 한 세트에서 렌즈 비네팅(가장자리가 어두워지는 정도)을 따로 추정한다
    (stitch.py 의 estimate_gains 와 같은 모델을 다른 방법으로 풀어 보는 교차 확인용)

═══════════════════════════════════════════════════════════════════════════
 원리
═══════════════════════════════════════════════════════════════════════════
 같은 장면의 한 점을 카메라 i 는 영상 중심 가까이서, 카메라 j 는 가장자리에서 찍었다면
 j 쪽이 비네팅 때문에 더 어둡게 찍힌다. 모델:
     찍힌 밝기 = 장면 밝기 × 카메라 배율 g × V(ρ),   V(ρ) = exp(a·ρ² + b·ρ⁴)
     ρ = 영상 중심에서의 거리 ÷ 중심에서 모서리까지의 거리 (모서리 = 1)
 같은 점을 두 카메라가 찍은 쌍마다 로그를 취하면 장면 밝기가 지워진다:
     log I_j - log I_i = (log g_j - log g_i) + a·(ρ_j² - ρ_i²) + b·(ρ_j⁴ - ρ_i⁴)
 모든 쌍의 겹침 영역에서 점을 많이 뽑아 이 식들을 최소제곱으로 풀면 a, b 와 카메라별 g 가 나온다.

 stitch.py 와 다른 점 (교차 확인이 되는 이유):
   - 특징점 위치만이 아니라, 호모그래피로 겹친 영역 전체에서 격자로 점을 뽑는다 (ρ 범위를 고르게 덮는다)
   - 밝기 경계(글자 테두리) 근처는 위치가 조금만 틀려도 밝기가 크게 달라지므로 기울기가 큰 곳은 뺀다

 사용법:  python experiments/estimate_vignetting.py data/setA2_plane
"""

import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_rig as cr   # noqa: E402  (같은 폴더의 점검 스크립트: 영상 읽기와 쌍 맞추기를 그대로 쓴다)

GRID_STEP = 8            # 줄인 영상(1024폭)에서 몇 픽셀마다 점을 뽑을지
MAX_GRADIENT = 4.0       # 밝기 기울기가 이보다 큰 점(글자 테두리 등)은 뺀다 (밝기 단위/픽셀, 흐리게 한 뒤)


def main():
    folder = Path(sys.argv[1])
    names, claimed, images = cr.load_set(folder)
    n = len(images)
    scale = cr.WORK_WIDTH / images[0].shape[1]
    small = [cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for img in images]
    gray = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in small]
    blur = [cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2) for g in gray]
    grad = [np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)) / 8 for b in blur]
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=5000)
    feats = [sift.detectAndCompute(clahe.apply(g), None) for g in gray]
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    h, w = gray[0].shape
    half_diag = np.hypot(w / 2, h / 2)

    def rho(x, y):
        return np.hypot(x - w / 2, y - h / 2) / half_diag

    rows, rhs = [], []
    used_pairs = 0
    ys, xs = np.mgrid[GRID_STEP // 2:h:GRID_STEP, GRID_STEP // 2:w:GRID_STEP]
    pts_i = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    for i, j in combinations(range(n), 2):
        result = cr.match_pair(feats[i], feats[j], matcher)
        if result is None:
            continue
        H = result[0]
        pts_j = cv2.perspectiveTransform(pts_i[None], H)[0]
        inside = (pts_j[:, 0] >= 2) & (pts_j[:, 0] < w - 3) & (pts_j[:, 1] >= 2) & (pts_j[:, 1] < h - 3)
        pi, pj = pts_i[inside], pts_j[inside]
        Ii = blur[i][pi[:, 1].astype(int), pi[:, 0].astype(int)]
        Ij = cv2.remap(blur[j], pj[:, 0:1], pj[:, 1:2], cv2.INTER_LINEAR).ravel()
        Gi = grad[i][pi[:, 1].astype(int), pi[:, 0].astype(int)]
        ok = (Ii > cr.VALID_LOW + 10) & (Ii < cr.VALID_HIGH) & (Ij > cr.VALID_LOW + 10) & (Ij < cr.VALID_HIGH) & (Gi < MAX_GRADIENT)
        if ok.sum() < 200:
            continue
        used_pairs += 1
        ri, rj = rho(pi[ok, 0], pi[ok, 1]), rho(pj[ok, 0], pj[ok, 1])
        for a_i, a_j, r_i, r_j in zip(Ii[ok], Ij[ok], ri, rj):
            row = np.zeros(n + 2)
            row[j], row[i] = 1, -1
            row[n], row[n + 1] = r_j ** 2 - r_i ** 2, r_j ** 4 - r_i ** 4
            rows.append(row); rhs.append(np.log(a_j) - np.log(a_i))

    if not rows:
        sys.exit("겹치는 쌍이 부족해서 추정할 수 없습니다")
    A = np.vstack(rows + [np.r_[np.ones(n), 0, 0]])     # 마지막 줄: 카메라 배율의 로그 평균을 0으로 고정
    b = np.array(rhs + [0.0])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    # 이상치(어긋난 점)에 덜 휘둘리게: 오차가 큰 점을 한 번 빼고 다시 푼다
    resid = np.abs(A[:-1] @ sol - b[:-1])
    keep = np.r_[resid < np.percentile(resid, 90), True]
    sol, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
    a, bb = sol[n], sol[n + 1]
    g = np.exp(sol[:n]); g /= g.min()

    print(f"사용한 쌍 {used_pairs}개, 점 {keep.sum() - 1}개")
    print(f"비네팅 V(ρ) = exp({a:.3f}·ρ² + {bb:.3f}·ρ⁴)")
    for r in (0.25, 0.5, 0.75, 1.0):
        print(f"   ρ={r:.2f}: 중심 대비 {np.exp(a * r * r + bb * r ** 4) * 100:5.1f}%")
    print("   (ρ=1.0 = 영상 모서리)")
    print("카메라별 밝기 배율 (비네팅을 뺀 것, 가장 어두운 카메라 = 1.00)")
    for k in sorted(range(n), key=lambda k: claimed[k]):
        print(f"   {names[k]:>14}: x{g[k]:.2f}  ({np.log2(g[k]):.2f}스톱)")


if __name__ == "__main__":
    main()
