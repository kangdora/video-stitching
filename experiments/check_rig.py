"""
experiments/check_rig.py — 9장 한 세트를 보고 리그 상태를 점검한다
    (1) 카메라 배치: 어느 시리얼번호가 3x3의 어느 칸인지 영상끼리의 겹침 방향으로 추론
    (2) 이웃끼리 겹치는 비율과 특징점 짝(inlier) 수
    (3) 카메라별 밝기 차이(= 조리개 차이)를 "겹치는 영역"에서 비교

═══════════════════════════════════════════════════════════════════════════
 왜 화면 평균 밝기로 조리개를 비교하면 안 되나
═══════════════════════════════════════════════════════════════════════════
 카메라마다 보는 장면이 다르다. 검은 물체가 크게 보이는 카메라는 평균이 낮고, 조명이 위에서 내려오면
 아래쪽을 보는 카메라는 원래 어둡다. 이건 장면의 성질이지 카메라의 차이가 아니다.
 그래서 이웃한 두 카메라가 "같은 곳"을 찍은 부분(겹침 영역)만 골라 밝기를 비교한다.
 같은 곳을 같은 노출로 찍었는데 밝기가 다르면, 그 차이는 조리개(와 렌즈 주변부 어두워짐) 때문이다.
 쌍마다 나온 밝기 비율을 모두 만족하도록 카메라별 밝기 배율을 최소제곱으로 푼다(로그를 취하면 덧셈 문제가 된다):
     log(카메라 j 배율) - log(카메라 i 배율) = log(겹침 영역에서 j 밝기 ÷ i 밝기)

═══════════════════════════════════════════════════════════════════════════
 배치 추론의 원리 (광축이 평행한 리그)
═══════════════════════════════════════════════════════════════════════════
 장면 기준으로 오른쪽에 있는 카메라는 같은 물체를 화면의 더 왼쪽에서 본다. 아래쪽 카메라는 더 위쪽에서 본다.
 그래서 두 영상 사이에서 특징점이 움직인 방향의 반대가 두 카메라의 상대 위치다.
 모든 쌍의 상대 위치를 동시에 만족하는 9개 점의 위치를 최소제곱으로 구한 뒤,
 가로 좌표 순으로 3개씩 나눠 열, 세로 좌표 순으로 3개씩 나눠 행을 정한다.
 (cam_0_0 = 장면 기준 왼쪽 위. 리그 뒤에서 카메라와 같은 방향을 보면 실제 카메라 위치와 같다)

 사용법:
     python experiments/check_rig.py data/snap3_e60000                 (시리얼번호.png 9장)
     python experiments/check_rig.py data/live/20261202_220000          (cam_행_열.png 9장)
     python experiments/check_rig.py data/snap3_e60000 --write-mapping   (추론한 배치를 cameras.json 에 저장)
"""

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent      # 저장소 맨 위 폴더 (cameras.json 이 있는 곳)
GRID = 3
WORK_WIDTH = 1024        # 특징점 찾기는 이 폭으로 줄여서 한다 (빠르고, 초점이 조금 흐려도 줄이면 덜 흐려 보인다)
MIN_INLIERS = 15         # 이 수 이상의 짝이 맞아야 "두 영상이 겹친다"고 본다
MIN_NCC = 0.5            # 짝 수만으로는 부족하다: 띠 무늬처럼 반복되는 모양에서 20개 남짓의 엉뚱한 짝이 통과한 적이 있다.
                         # 그래서 H로 겹쳐 놓은 두 영상의 겹침 영역이 실제로 닮았는지(정규화 상관, 1 = 똑같음)도 본다.
                         # 실제 무늬가 적은 장면에서는 진짜 짝도 20개 안팎이라 짝 수 기준을 높이는 것으로는 못 거른다.
VALID_LOW, VALID_HIGH = 8, 245   # 밝기 비교에서 뺄 너무 어둡거나(잡음) 하얗게 날아간 픽셀


def load_set(folder: Path):
    """폴더의 9장을 읽는다. 파일 이름이 cam_행_열 이면 그 자리를, 시리얼번호면 cameras.json 의 자리를 '주장된 자리'로 쓴다."""
    files = sorted(folder.glob("*.png"))
    if len(files) != GRID * GRID:
        sys.exit(f"{folder} 에 png가 {len(files)}장 있습니다 (9장이어야 함)")
    mapping_file = ROOT / "cameras.json"
    mapping = json.loads(mapping_file.read_text(encoding="utf-8-sig")) if mapping_file.exists() else {}
    names, claimed, images = [], [], []
    for f in files:
        m = re.fullmatch(r"cam_(\d)_(\d)", f.stem)
        names.append(f.stem)
        claimed.append((int(m.group(1)), int(m.group(2))) if m else tuple(mapping.get(f.stem, (-1, -1))))
        images.append(cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR))   # 한글 경로에서도 읽히게
    return names, claimed, images


def match_pair(feat_a, feat_b, matcher):
    """두 영상의 특징점을 짝지어 호모그래피(H: a → b)와 inlier 짝을 구한다. 겹치지 않으면 None."""
    (kp_a, des_a), (kp_b, des_b) = feat_a, feat_b
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return None
    good = [m for m, n in (p for p in matcher.knnMatch(des_a, des_b, k=2) if len(p) == 2)
            if m.distance < 0.75 * n.distance]          # 두 번째 후보보다 확실히 가까운 짝만 (Lowe의 ratio test)
    if len(good) < MIN_INLIERS:
        return None
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 3.0)
    if H is None or mask.sum() < MIN_INLIERS:
        return None
    # 엉뚱한 짝(예: 서로 다른 곳의 비슷한 글자 획)으로 만들어진 H 걸러내기.
    # 같은 리그의 이웃 카메라라면 두 영상의 배율은 거의 같고(같은 렌즈, 비슷한 거리), 원근 왜곡도 작다.
    # 배율이 0.7~1.4배를 벗어나거나, 뒤집히거나, 원근 항이 크면 진짜 겹침이 아니라고 본다.
    H = H / H[2, 2]
    singular = np.linalg.svd(H[:2, :2], compute_uv=False)
    if (np.linalg.det(H[:2, :2]) <= 0 or singular.min() < 0.7 or singular.max() > 1.4
            or np.abs(H[2, :2]).max() * WORK_WIDTH > 0.3):
        return None
    inl = mask.ravel().astype(bool)
    return H, pts_a[inl], pts_b[inl]


def main():
    parser = argparse.ArgumentParser(description="9장 한 세트로 리그 배치·겹침·조리개 밝기 차이 점검")
    parser.add_argument("folder", help="9장이 든 폴더 (시리얼번호.png 또는 cam_행_열.png)")
    parser.add_argument("--write-mapping", action="store_true", help="추론한 배치를 cameras.json 에 저장 (시리얼번호 파일일 때)")
    args = parser.parse_args()

    names, claimed, images = load_set(Path(args.folder))
    n = len(images)
    h_full, w_full = images[0].shape[:2]
    scale = WORK_WIDTH / w_full

    # ── 특징점: 줄인 흑백 영상에서. CLAHE(국소 대비 늘리기)로 어둡거나 흐린 영상에서도 특징점이 더 잡히게 한다
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=5000)
    small = [cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for img in images]
    gray = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in small]
    feats = [sift.detectAndCompute(clahe.apply(g), None) for g in gray]
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    # ── 모든 쌍(36쌍) 맞추기
    pairs = {}
    for i, j in combinations(range(n), 2):
        result = match_pair(feats[i], feats[j], matcher)
        if result is None:
            continue
        H, pa, pb = result
        shift = np.median(pb - pa, axis=0) / scale          # 원본 해상도 기준, 같은 물체가 i → j 에서 움직인 양(px)

        # 겹침 비율: i 영상 전체를 H로 j 화면에 옮겼을 때 j 화면의 몇 %를 덮는가
        h_s, w_s = gray[j].shape
        cover = cv2.warpPerspective(np.full_like(gray[i], 255), H, (w_s, h_s))
        overlap = float((cover > 0).mean())

        # 밝기 비율: 겹친 곳에서 j 밝기 ÷ i 밝기. 테두리의 보간 흔적을 피하려고 겹침 영역을 조금 깎는다
        warped_i = cv2.warpPerspective(gray[i].astype(np.float32), H, (w_s, h_s))
        valid = cv2.erode((cover > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        gi, gj = cv2.GaussianBlur(warped_i, (0, 0), 3), cv2.GaussianBlur(gray[j].astype(np.float32), (0, 0), 3)
        valid &= (gi > VALID_LOW) & (gi < VALID_HIGH) & (gj > VALID_LOW) & (gj < VALID_HIGH)
        if valid.sum() < 2000 or overlap > 0.95:
            # 겹침 95% 초과는 이 리그(간격 약 12cm)에서는 대상이 8m 넘게 멀어야 나온다 → 띠 무늬 등에 속은 것으로 본다
            continue
        # 겹쳐 놓은 두 영상이 정말 같은 장면인지 확인 (정규화 상관). 엉뚱한 짝이면 겹침 영역의 무늬가 서로 다르다
        a, b = gi[valid] - gi[valid].mean(), gj[valid] - gj[valid].mean()
        ncc = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
        if ncc < MIN_NCC:
            continue
        ratio = float(gj[valid].mean() / gi[valid].mean())
        pairs[(i, j)] = {"inliers": len(pa), "shift": shift, "overlap": overlap, "ratio": ratio, "ncc": ncc}

    # ── (1) 배치 추론: 위치 X_j - X_i = -shift_ij 를 최소제곱으로 (0번 카메라를 원점에 고정)
    rows_eq, rhs, weights = [], [], []
    for (i, j), p in pairs.items():
        row = np.zeros(n); row[j], row[i] = 1, -1
        rows_eq.append(row); rhs.append(-p["shift"]); weights.append(np.sqrt(p["inliers"]))
    anchor = np.zeros(n); anchor[0] = 1
    A = np.vstack(rows_eq + [anchor]) if rows_eq else None
    inferred = None
    if A is not None and np.linalg.matrix_rank(A) == n:
        W = np.diag(weights + [100.0])
        B = np.vstack(rhs + [np.zeros(2)])
        X = np.linalg.lstsq(W @ A, W @ B, rcond=None)[0]       # 카메라별 (x, y) 상대 위치 (px 단위)
        col_of = np.empty(n, int); row_of = np.empty(n, int)
        col_of[np.argsort(X[:, 0])] = np.repeat(np.arange(GRID), GRID)
        row_of[np.argsort(X[:, 1])] = np.repeat(np.arange(GRID), GRID)
        inferred = [(int(r), int(c)) for r, c in zip(row_of, col_of)]
        if len(set(inferred)) != n:
            print("※ 추론한 자리가 겹칩니다 (카메라가 기울어져 있거나 짝이 부족). 아래 위치값을 직접 보고 판단하세요.")
        print("[1] 배치 추론 (상대 위치 px, 오른쪽·아래가 +)")
        for k in range(n):
            mark = "" if claimed[k] == inferred[k] else f"   ← 주장된 자리 {list(claimed[k])} 와 다름"
            print(f"    {names[k]:>14}: x {X[k, 0]:8.0f}  y {X[k, 1]:8.0f}  → 추론 [{inferred[k][0]}, {inferred[k][1]}]{mark}")
    else:
        print("[1] 배치 추론 불가: 맞춰진 쌍이 부족해서 9대가 하나로 연결되지 않습니다 (초점·무늬·겹침 확인)")

    # ── (2) 이웃 쌍 (추론한 배치 기준, 없으면 주장된 배치 기준)
    layout = inferred if inferred and len(set(inferred)) == n else claimed
    at = {pos: k for k, pos in enumerate(layout)}
    print("\n[2] 이웃 12쌍 (inlier 짝 수 / 겹침 비율 / 밝기 비율 = 뒤 카메라 ÷ 앞 카메라)")
    ok = 0
    for r in range(GRID):
        for c in range(GRID):
            for dr, dc in ((0, 1), (1, 0)):
                if (r + dr, c + dc) not in at or (r, c) not in at:
                    continue
                i, j = at[(r, c)], at[(r + dr, c + dc)]
                p = pairs.get((min(i, j), max(i, j)))
                label = f"[{r},{c}]-[{r + dr},{c + dc}] {names[i][-3:]}-{names[j][-3:]}"
                if p is None:
                    print(f"    {label}: 매칭 실패")
                    continue
                ok += 1
                ratio = p["ratio"] if i < j else (1 / p["ratio"] if p["ratio"] else None)
                rtxt = f"{ratio:.2f}" if ratio else "-"
                print(f"    {label}: 짝 {p['inliers']:4d}  겹침 {p['overlap'] * 100:5.1f}%  밝기 {rtxt}  닮음 {p['ncc']:.2f}")
    print(f"    → 12쌍 중 {ok}쌍 매칭")

    # ── (3) 카메라별 밝기 배율: log g_j - log g_i = log ratio_ij (전체 평균 0으로 고정)
    eq, val, wts = [], [], []
    for (i, j), p in pairs.items():
        if p["ratio"]:
            row = np.zeros(n); row[j], row[i] = 1, -1
            eq.append(row); val.append(np.log(p["ratio"])); wts.append(np.sqrt(p["inliers"]))
    print("\n[3] 카메라별 밝기 (겹침 영역 기준, 가장 어두운 카메라 = 1.00)")
    if eq and np.linalg.matrix_rank(np.vstack(eq + [np.ones(n)])) == n:
        Wb = np.diag(wts + [100.0])
        logg = np.linalg.lstsq(Wb @ np.vstack(eq + [np.ones(n)]), Wb @ np.array(val + [0.0]), rcond=None)[0]
        g = np.exp(logg - logg.min())
        for k in sorted(range(n), key=lambda k: layout[k]):     # 칸 순서([0,0], [0,1], ...)로 출력
            stops = np.log2(g[k])
            hint = "기준(가장 어두움)" if stops < 0.15 else f"조리개 약 {stops:.1f}스톱 조이면 맞음"
            print(f"    [{layout[k][0]},{layout[k][1]}] {names[k]:>14}: x{g[k]:.2f}  ({hint})")
        print("    (1스톱 = 밝기 2배 = F값 눈금 한 칸, 예: F2.8→F4. 9대가 모두 연결돼야 정확하다)")
    else:
        print("    계산 불가: 밝기를 비교할 수 있는 쌍이 부족해서 9대가 하나로 연결되지 않습니다")

    if args.write_mapping:
        if not inferred or len(set(inferred)) != n or any(re.fullmatch(r"cam_\d_\d", s) for s in names):
            sys.exit("cameras.json 을 쓰지 않았습니다: 배치가 확실하지 않거나 파일 이름이 시리얼번호가 아닙니다")
        lines = [f'  "{names[k]}": [{inferred[k][0]}, {inferred[k][1]}]' for k in sorted(range(n), key=lambda k: inferred[k])]
        (ROOT / "cameras.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
        print(f"\ncameras.json 저장 → {ROOT / 'cameras.json'}")


if __name__ == "__main__":
    main()
