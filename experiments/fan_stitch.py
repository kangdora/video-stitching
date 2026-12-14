"""
experiments/fan_stitch.py — 배경에 무늬가 없을 때, 들고 지나간 체커보드로 9대의 위치·방향을 구해 스티칭한다 (각도를 벌린 3x3 리그용)

stitch.py calibrate 는 장면의 특징점으로 이웃끼리 호모그래피를 구하므로, 민무늬 벽(칸막이) 앞에서는 같은 점이 없어 실패한다.
대신 record_raw.py 로 녹화하는 동안 사람이 체커보드를 들고 칸 경계를 지나가게 하면, 여러 프레임에 걸쳐
"두 카메라가 같은 순간에 본 체커보드"가 모인다. 이것으로

  1) 프레임마다 카메라별 체커보드 모서리를 찾고(9x6),
  2) 카메라 8대의 방향(가운데 cam_1_1 기준)과 프레임마다의 체커보드 자세, 체커보드 칸 크기를 한꺼번에 맞춘다(묶음 최적화, 재투영 오차 최소).
     카메라 중심은 간격 --pitch-mm 의 평평한 격자 자리로 고정한다(체커보드로 구한 이동은 판이 작고 멀어 깊이 방향 잡음이 크다:
     처음 시도에서 앞뒤 ±150mm 로 흔들림). 초점거리는 고정(렌즈 제원), 왜곡은 0.
  3) 배경 평면(가운데 카메라에서 --plane-m 거리, 정면)에 맞춘 호모그래피를 만든다:
        가운데 → 카메라 i :  H = K (R_i + t_i n^T / d) K^-1   (n = (0,0,1), d = 평면까지 거리)
     stitch.py 형식(calibration.json, 카메라 i → 가운데 좌표)으로 저장하므로 fast_stitch.py·live_stitch.py 에 그대로 쓸 수 있다.
  4) (render) 녹화의 모든 프레임을 FastStitcher 로 합성하고, 가운데 1대 범위(노랑)·통합 범위(초록)를 그려 동영상으로 저장한다.

 한계: 평면 하나에 맞춘 변환이므로 그 거리에서 먼 물체(지나가는 사람, 가까운 책상)는 카메라 경계에서 어긋나 보인다(간격 105mm 의 시차).

 실행:
    python experiments/fan_stitch.py calibrate data/fov/VID_223059 --plane-m 4.0
    python experiments/fan_stitch.py render data/fov/VID_223059
"""

import argparse
import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import depth_calibrate as DC  # noqa: E402  (order_corners: 모서리 순서 통일)
import stitch as S  # noqa: E402

NAMES = [f"cam_{r}_{c}" for r in range(3) for c in range(3)]
REF = 4                                   # cam_1_1
NEIGHBORS = [(r * 3 + c, r * 3 + c + 1) for r in range(3) for c in range(2)] + [(r * 3 + c, (r + 1) * 3 + c) for r in range(2) for c in range(3)]


def detect_all(raw_dir: Path, pattern):
    """프레임마다 카메라별 모서리(54x2, 순서 통일) 또는 None."""
    frames = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)

    def one(job):
        folder, name = job
        gray = cv2.imread(str(folder / f"{name}.jpg"), cv2.IMREAD_GRAYSCALE)
        ok, c = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
        if not ok:
            return None
        c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), crit)
        return DC.order_corners(c, pattern).reshape(-1, 2)

    jobs = [(f, n) for f in frames for n in NAMES]
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(one, jobs))
    size = cv2.imread(str(frames[0] / f"{NAMES[0]}.jpg")).shape[1::-1]
    return [f.name for f in frames], [found[k * 9:(k + 1) * 9] for k in range(len(frames))], size


def to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, np.float64).reshape(3)
    return T


def from_T(T):
    return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()


def average_T(Ts):
    """여러 변환의 평균: 회전은 사원수 평균(부호 맞춤), 이동은 중앙값."""
    quats = []
    for T in Ts:
        q = rot_to_quat(T[:3, :3])
        if quats and np.dot(q, quats[0]) < 0:
            q = -q
        quats.append(q)
    q = np.mean(quats, axis=0)
    q /= np.linalg.norm(q)
    out = np.eye(4)
    out[:3, :3] = quat_to_rot(q)
    out[:3, 3] = np.median([T[:3, 3] for T in Ts], axis=0)
    return out


def rot_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def calibrate(args):
    run = Path(args.folder)
    pattern = tuple(int(v) for v in args.pattern.split("x"))
    print(f"[1] 체커보드 찾기 ({pattern[0]}x{pattern[1]}) ...", flush=True)
    cache = run / "fan_detections.json"
    if cache.exists() and not args.redetect:          # 찾은 모서리는 저장해 두고 다시 쓴다 (찾기가 가장 오래 걸린다)
        data = json.loads(cache.read_text(encoding="utf-8"))
        frame_names, found = data["frames"], [[None if c is None else np.array(c, np.float64) for c in f] for f in data["found"]]
        size = cv2.imread(str(run / "raw" / frame_names[0] / f"{NAMES[0]}.jpg")).shape[1::-1]
        print(f"   저장된 검출을 씀: {cache}", flush=True)
    else:
        frame_names, found, size = detect_all(run / "raw", pattern)
    w, h = size
    K = np.array([[args.focal_px, 0, (w - 1) / 2], [0, args.focal_px, (h - 1) / 2], [0, 0, 1]])
    obj = np.array([[x, y, 0] for y in range(pattern[1]) for x in range(pattern[0])], np.float64)   # 칸 = 1 단위
    per_cam = [sum(f[i] is not None for f in found) for i in range(9)]
    print(f"   프레임 {len(found)}, 카메라별 찾은 수 {dict(zip(NAMES, per_cam))}", flush=True)

    # 검출마다 체커보드 자세 (카메라 ← 판)
    poses = [[None] * 9 for _ in found]
    for k, f in enumerate(found):
        for i, c in enumerate(f):
            if c is not None:
                ok, rv, tv = cv2.solvePnP(obj, c, K, None)
                if ok:
                    poses[k][i] = to_T(rv, tv)
    co = np.zeros((9, 9), int)
    for k in range(len(found)):
        seen = [i for i in range(9) if poses[k][i] is not None]
        for a in seen:
            for b in seen:
                co[a, b] += a != b
    pairs_info = [{"i": a, "j": b, "both": int(co[a, b])} for a, b in NEIGHBORS]
    print("   이웃 쌍 동시 검출:", {f"{NAMES[a][4:]}-{NAMES[b][4:]}": int(co[a, b]) for a, b in NEIGHBORS}, flush=True)

    # [2] 초기값(회전만): 가운데에서 시작해 동시 검출이 많은 쌍부터 이어 간다 (카메라 i ← 가운데)
    #     이동은 체커보드에서 구하면 잡음이 크다(판이 작고 멀어서 깊이 방향이 흔들림). 리그는 간격 --pitch-mm 의 평평한 격자이므로
    #     카메라 중심은 격자 자리((열-1)·간격, (행-1)·간격, 0)로 고정하고, 방향(회전)과 판 칸 크기만 맞춘다.
    def rot_angle(R):
        return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

    # 이웃(가로·세로로 붙은) 쌍만 쓰고, 이미 이은 카메라에서 동시 검출이 가장 많은 이웃부터 잇는다(최대 신장 트리).
    # (대각선 쌍까지 쓰면 동시 검출이 몇 장뿐인 쌍으로 이어져 시작값이 크게 틀어졌다: cam_2_0 기울기 17°)
    edges = {(a, b) for a, b in NEIGHBORS} | {(b, a) for a, b in NEIGHBORS}
    cam_R = {REF: np.eye(3)}
    while True:
        cand = [(co[a, b], a, b) for a, b in edges if a in cam_R and b not in cam_R and co[a, b] >= args.min_pairs]
        if not cand:
            break
        _, a, b = max(cand)
        if True:
            rel = [poses[k][b][:3, :3] @ poses[k][a][:3, :3].T for k in range(len(found)) if poses[k][a] is not None and poses[k][b] is not None]
            Ts = []
            for R in rel:
                T = np.eye(4); T[:3, :3] = R; Ts.append(T)
            med = average_T(Ts)[:3, :3]
            good = [T for T in Ts if rot_angle(T[:3, :3] @ med.T) < 5]           # 뒤집혀 읽힌 검출(180°) 등은 뺀다
            cam_R[b] = average_T(good or Ts)[:3, :3] @ cam_R[a]
            print(f"   잇기: {NAMES[a]} → {NAMES[b]} (동시 검출 {co[a, b]}, 그중 5° 안에 드는 것 {len(good)})", flush=True)
    missing = [i for i in range(9) if i not in cam_R]
    centers = {i: np.array([(i % 3 - 1) * args.pitch_mm, (i // 3 - 1) * args.pitch_mm, 0.0]) for i in range(9)}

    def cam_T_of(i, R):
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = -R @ centers[i]
        return T

    cams = sorted(i for i in cam_R if i != REF)
    grid_centers = dict(centers)
    # 판 칸 크기 시작값: 이웃 카메라 사이 거리(칸 단위, 체커보드로 구한 것)의 중앙값이 --pitch-mm 이 되게.
    # (처음에 8mm 로 시작했더니 실제 판(약 14mm 칸, 약 3m)과 맞지 않아 최적화가 엉뚱한 곳으로 갔다)
    spans = []
    for a, b in NEIGHBORS:
        for k in range(len(found)):
            if poses[k][a] is not None and poses[k][b] is not None:
                spans.append(np.linalg.norm((poses[k][b] @ np.linalg.inv(poses[k][a]))[:3, 3]))
    square0 = args.pitch_mm / float(np.median(spans))
    print(f"   판 칸 크기 시작값 {square0:.2f} mm (이웃 간격 {np.median(spans):.2f}칸 = {args.pitch_mm}mm)", flush=True)
    # 카메라 중심 시작값: 가운데 카메라와 같이 본 프레임들에서 구한 중심의 중앙값 (없으면 격자 자리)
    for i in cams:
        Cs = [-(poses[k][i] @ np.linalg.inv(poses[k][REF]))[:3, :3].T @ (poses[k][i] @ np.linalg.inv(poses[k][REF]))[:3, 3] * square0
              for k in range(len(found)) if poses[k][i] is not None and poses[k][REF] is not None]
        if len(Cs) >= 10:
            centers[i] = np.median(Cs, axis=0)
    frames_used = [k for k in range(len(found)) if sum(poses[k][i] is not None for i in cam_R) >= 2]
    board_T = {}
    for k in frames_used:
        i = next(i for i in [REF] + cams if poses[k][i] is not None)
        Tb = poses[k][i].copy(); Tb[:3, 3] *= square0                     # 판 좌표를 mm 로 (칸 = square0 mm 로 시작)
        board_T[k] = np.linalg.inv(cam_T_of(i, cam_R[i])) @ Tb             # 가운데 ← 판

    # [3] 묶음 최적화: 카메라 회전 3 x 8 + 칸 크기 1 + 프레임별 판 자세 6, 재투영 오차 최소 (두 번: 두 번째는 큰 오차 검출을 빼고)
    cam_index = {i: n for n, i in enumerate(cams)}
    frame_index = {k: n for n, k in enumerate(frames_used)}
    nc = 6 * len(cams) + 1
    x0 = np.concatenate([np.concatenate([cv2.Rodrigues(cam_R[i])[0].ravel(), centers[i]]) for i in cams] + [[square0]] +
                        [np.concatenate(from_T(board_T[k])) for k in frames_used])
    sigma = args.center_sigma_mm

    def make_residuals(obs):
        def residuals(x):
            out = []
            s = x[nc - 1]
            for k, i in obs:
                b = x[nc + 6 * frame_index[k]: nc + 6 * frame_index[k] + 6]
                Tb = to_T(b[:3], b[3:])
                if i == REF:
                    T = Tb
                else:
                    p6 = x[6 * cam_index[i]: 6 * cam_index[i] + 6]
                    R = cv2.Rodrigues(p6[:3])[0]
                    Tc = np.eye(4); Tc[:3, :3] = R; Tc[:3, 3] = -R @ p6[3:]
                    T = Tc @ Tb
                proj, _ = cv2.projectPoints(obj * s, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, None)
                out.append((proj.reshape(-1, 2) - found[k][i]).ravel())
            # 약한 사전 정보: 카메라 중심은 격자 자리에서 크게(σ) 벗어나지 않는다
            for i in cams:
                out.append((x[6 * cam_index[i] + 3: 6 * cam_index[i] + 6] - grid_centers[i]) / sigma)
            return np.concatenate(out)
        return residuals

    def solve(obs, x_start, loss="huber"):
        n_pts = len(obj) * 2
        sparsity = lil_matrix((len(obs) * n_pts + 3 * len(cams), len(x_start)), dtype=int)
        for row, (k, i) in enumerate(obs):
            rows = slice(row * n_pts, (row + 1) * n_pts)
            sparsity[rows, nc + 6 * frame_index[k]: nc + 6 * frame_index[k] + 6] = 1
            sparsity[rows, nc - 1] = 1
            if i != REF:
                sparsity[rows, 6 * cam_index[i]: 6 * cam_index[i] + 6] = 1
        for n_, i in enumerate(cams):
            sparsity[len(obs) * n_pts + 3 * n_: len(obs) * n_pts + 3 * n_ + 3, 6 * cam_index[i] + 3: 6 * cam_index[i] + 6] = 1
        return least_squares(make_residuals(obs), x_start, jac_sparsity=sparsity, loss=loss, f_scale=2.0, x_scale="jac", max_nfev=1000)

    obs = [(k, i) for k in frames_used for i in [REF] + cams if poses[k][i] is not None]
    print(f"[2] 묶음 최적화: 카메라 {len(cams)}대(회전만, 중심은 {args.pitch_mm}mm 격자), 판 자세 {len(frames_used)}개, 검출 {len(obs)}개 ...", flush=True)
    sol = solve(obs, x0)
    # 큰 오차 검출 빼기를 몇 번 되풀이한다 (카메라마다 따로: 그 카메라 오차 중앙값의 4배, 최소 3px)
    for round_ in range(3):
        per_obs = np.sqrt(np.mean(sol.fun[:len(obs) * len(obj) * 2].reshape(len(obs), -1) ** 2, axis=1))
        med = {i: float(np.median([e for (k, j), e in zip(obs, per_obs) if j == i])) for i in {j for _, j in obs}}
        kept = [o for o, e in zip(obs, per_obs) if e <= max(3.0, 4 * med[o[1]])]
        print(f"   {round_ + 1}차 RMS {np.sqrt(np.mean(per_obs ** 2)):.2f} px, 카메라별 오차 중앙값 "
              f"{ {NAMES[i][4:]: round(v, 1) for i, v in sorted(med.items())} } → {len(obs) - len(kept)}개 빼고 다시", flush=True)
        if len(kept) == len(obs):
            break
        obs = kept
        sol = solve(obs, sol.x)
    # 마지막은 완화 없이(보통 최소제곱): Huber 는 큰 잔차를 약하게 보므로 격자 사전 정보까지 약해진다.
    # (판이 늘 약 3m 에만 있어 카메라 위치와 방향이 서로 바꿔치기될 수 있다 → cam_2_0 가 가운데 자리로 간 적이 있음)
    sol = solve(obs, sol.x, loss="linear")
    r1 = sol.fun[:len(obs) * len(obj) * 2].reshape(len(obs), -1)
    rms = float(np.sqrt(np.mean(r1 ** 2)))
    square_mm = float(sol.x[nc - 1])
    print(f"   2차 RMS {rms:.2f} px (1536 폭 기준), 판 칸 크기 {square_mm:.2f} mm", flush=True)
    per_cam_err = {}
    for row, (k, i) in enumerate(obs):
        per_cam_err.setdefault(NAMES[i], []).append(r1[row])
    per_cam_err = {n: [round(float(np.sqrt(np.mean(np.concatenate(v) ** 2))), 2), len(v)] for n, v in per_cam_err.items()}
    for i in cams:
        cam_R[i] = cv2.Rodrigues(sol.x[6 * cam_index[i]: 6 * cam_index[i] + 3])[0]
        centers[i] = sol.x[6 * cam_index[i] + 3: 6 * cam_index[i] + 6].copy()

    # 체커보드를 못 찾은 카메라: 같은 열의 위 카메라 방향에 "가운데 열에서 한 줄 내려갈 때의 회전 차이"를 더해 어림한다
    guessed = []
    for i in missing:
        r, c = divmod(i, 3)
        above, ref_step = (r - 1) * 3 + c, ((r - 1) * 3 + 1, r * 3 + 1)
        if above in cam_R and all(j in cam_R for j in ref_step):
            cam_R[i] = cam_R[ref_step[1]] @ cam_R[ref_step[0]].T @ cam_R[above]
            guessed.append(NAMES[i])
    if guessed:
        print(f"   [어림] 체커보드를 못 찾은 카메라 {guessed}: 위 카메라 방향 + 한 줄 아래 회전 차이로 어림 (정확하지 않음)", flush=True)

    # [4] 평면 호모그래피 (카메라 i → 가운데)
    d = args.plane_m * 1000
    n = np.array([0.0, 0.0, 1.0])
    Kinv = np.linalg.inv(K)
    homographies, report = [], {}
    for i in range(9):
        if i not in cam_R:
            homographies.append(None)
            continue
        R, t = cam_R[i], -cam_R[i] @ centers[i]
        H = np.linalg.inv(K @ (R + np.outer(t, n) / d) @ Kinv)
        homographies.append((H / H[2, 2]).tolist())
        # 방향을 알기 쉬운 각도로: 광축이 가운데 카메라 대비 오른쪽(+)·아래(+)로 몇 도 돌아갔나
        axis = R.T @ np.array([0, 0, 1.0])
        report[NAMES[i]] = {"center_mm": [round(float(v), 1) for v in centers[i]], "yaw_deg": round(float(np.degrees(np.arctan2(axis[0], axis[2]))), 2),
                            "pitch_deg": round(float(np.degrees(np.arctan2(axis[1], axis[2]))), 2),
                            "roll_deg": round(float(np.degrees(np.arctan2(R[0, 1], R[0, 0]))), 2) if i != REF else 0.0,
                            "reproj_rms_px": per_cam_err.get(NAMES[i], [None, 0])[0], "detections": per_cam_err.get(NAMES[i], [None, 0])[1],
                            "guessed": NAMES[i] in guessed}
    lost = [NAMES[i] for i in range(9) if homographies[i] is None]
    calibration = {"version": S.CALIBRATION_VERSION, "grid": [3, 3], "image_size": [w, h], "feature": "checkerboard (fan_stitch.py)",
                   "homographies": [H if H is not None else np.eye(3).tolist() for H in homographies],
                   "gains": np.ones((9, 3)).tolist(), "vignette": [0.0, 0.0],
                   "pairs": pairs_info, "missing": lost, "guessed": guessed,
                   "fan": {"plane_m": args.plane_m, "pitch_mm": args.pitch_mm, "focal_px": args.focal_px, "square_mm": round(square_mm, 3),
                           "reproj_rms_px": round(rms, 3), "frames_used": len(frames_used), "detections_used": len(obs),
                           "cameras": report}}
    out = run / "fan_calibration.json"
    out.write_text(json.dumps(calibration, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[3] 저장 → {out}", flush=True)
    for name, r in report.items():
        print(f"   {name}: 중심 {r['center_mm']} mm  좌우 {r['yaw_deg']:+6.2f}°  위아래 {r['pitch_deg']:+6.2f}°  기울기 {r['roll_deg']:+5.2f}°  "
              f"재투영 {r['reproj_rms_px']} px ({r['detections']}장){'  [어림]' if r['guessed'] else ''}", flush=True)
    (run / "fan_detections.json").write_text(json.dumps({"frames": frame_names, "found": [[None if c is None else np.round(c, 2).tolist() for c in f] for f in found]}),
                                              encoding="utf-8")


def render(args):
    run = Path(args.folder)
    sys.path.insert(0, str(ROOT))
    from fast_stitch import FastStitcher
    import fov_compare as F
    calibration = json.loads((run / "fan_calibration.json").read_text(encoding="utf-8"))
    missing = set(calibration.get("missing", []))
    frames = sorted(p for p in (run / "raw").iterdir() if p.is_dir())
    record = json.loads((run / "record.json").read_text(encoding="utf-8"))
    fps = record.get("fps") or 4.0

    def load(folder):
        ims = [cv2.imread(str(folder / f"{n}.jpg")) for n in NAMES]
        return [np.zeros_like(im) if n in missing else im for n, im in zip(NAMES, ims)]

    first = load(frames[len(frames) // 2])
    layout = S.build_layout(calibration, "homography", frames=first, verbose=True)
    stitcher = FastStitcher(layout, first, "feather", args.width, 1.0, "cpu", equalize=True)
    fov = F.measure_fov(calibration, F.parse_pitch(str(calibration["fan"]["pitch_mm"])), calibration["fan"]["plane_m"])
    origin, scale = layout["origin"], stitcher.size[0] / layout["canvas_size"][0]
    print(f"   [시야] {F.gain_text(fov)}", flush=True)
    out = run / "fan_stitched.mp4"
    writer = None
    for n, folder in enumerate(frames):
        pano = stitcher.stitch(load(folder)).copy()
        F.draw_fov(pano, fov, origin, scale)
        if writer is None:
            even = (pano.shape[1] // 2 * 2, pano.shape[0] // 2 * 2)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, even)
        writer.write(pano[:even[1], :even[0]])
        if n == len(frames) // 2:
            cv2.imwrite(str(run / "fan_stitched_mid.jpg"), pano, [cv2.IMWRITE_JPEG_QUALITY, 90])
    writer.release()
    (run / "fan_fov.json").write_text(json.dumps(fov, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"   {len(frames)}프레임 → {out} (초당 {fps})", flush=True)


def replane(args):
    """같은 카메라 방향·위치로 맞출 평면 거리만 바꾼 calibration 을 만든다 (묶음 최적화를 다시 하지 않는다).
    저장된 호모그래피 H(카메라 i → 가운데)에서 회전을 되살린다:  K^-1 H^-1 K = R (I - C n^T / d)  →  R = M (I - C n^T / d)^-1"""
    run = Path(args.folder)
    src = Path(args.calibration) if args.calibration else run / "fan_calibration.json"
    cal = json.loads(src.read_text(encoding="utf-8"))
    w, h = cal["image_size"]
    f = cal["fan"]["focal_px"]
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    Kinv = np.linalg.inv(K)
    n = np.array([0.0, 0.0, 1.0])
    d_old, d_new = cal["fan"]["plane_m"] * 1000, args.plane_m * 1000
    pitch = cal["fan"]["pitch_mm"]
    out = []
    for i, H in enumerate(cal["homographies"]):
        if i == REF:
            out.append(np.eye(3).tolist())
            continue
        info = cal["fan"]["cameras"][NAMES[i]]
        C = np.array(info.get("center_mm") or [(i % 3 - 1) * pitch, (i // 3 - 1) * pitch, 0.0])
        M = Kinv @ np.linalg.inv(np.array(H)) @ K
        M /= np.cbrt(np.linalg.det(M))                                    # 호모그래피의 크기 배수를 없앤다
        R = M @ np.linalg.inv(np.eye(3) - np.outer(C, n) / d_old)
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt                                                        # 가장 가까운 회전 행렬로
        Hn = np.linalg.inv(K @ R @ (np.eye(3) - np.outer(C, n) / d_new) @ Kinv)
        out.append((Hn / Hn[2, 2]).tolist())
    cal["homographies"] = out
    cal["fan"] = dict(cal["fan"], plane_m=args.plane_m, replaned_from=str(src))
    dst = run / f"fan_calibration_{args.plane_m:g}m.json"
    dst.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"   평면 {d_old / 1000:g}m → {args.plane_m:g}m : {dst}", flush=True)


def stills(args):
    """동영상 대신 그림 몇 장: fov_compare.make_figures 로 "통합 영상 + 테두리"와 "가운데 1대 | 3x3 통합" 나란히 그림.
    프레임은 사람이 가장 적게 가린 것(가운데 카메라가 가장 밝은 것)과 --frames 로 준 것."""
    run = Path(args.folder)
    import fov_compare as F
    cal_path = Path(args.calibration) if args.calibration else run / "fan_calibration.json"
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    frames = sorted(p for p in (run / "raw").iterdir() if p.is_dir())
    picks = [int(v) for v in args.frames.split(",")] if args.frames else []
    if not args.frames or args.auto:
        bright = [float(cv2.imread(str(f / "cam_1_1.jpg"), cv2.IMREAD_GRAYSCALE)[::8, ::8].mean()) for f in frames]
        picks = [int(np.argmax(bright))] + picks
    fov = F.measure_fov(calibration, F.parse_pitch(str(calibration["fan"]["pitch_mm"])), calibration["fan"]["plane_m"])
    out = run / (args.out_name or "fan_stills")
    out.mkdir(exist_ok=True)
    layout = None
    for k in picks:
        ims = [cv2.imread(str(frames[k] / f"{n}.jpg")) for n in NAMES]
        if layout is None:
            layout = S.build_layout(calibration, "homography", frames=ims, verbose=False)
            # 방향을 어림한 카메라(체커보드를 못 찾음)는 다른 카메라와 겹치는 곳에서 거의 안 섞는다 → 어긋난 두 겹이 줄어든다.
            # 섞기는 가중치 합으로 나누므로, 그 카메라만 보는 곳에서는 그대로 나온다.
            for name in calibration.get("guessed", []):
                cam = layout["cameras"][NAMES.index(name)]
                cam["weight"] = cam["weight"] * args.guessed_weight
        panorama = S.stitch_frame(ims, layout, args.blend)
        single, pair = F.make_figures(ims, layout, panorama, fov)
        S.save_image(out / f"fov_{frames[k].name}.jpg", single)
        S.save_image(out / f"fov_pair_{frames[k].name}.jpg", pair)
        print(f"   프레임 {frames[k].name} → {out}", flush=True)
    (out / "fov.json").write_text(json.dumps(fov, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    g = fov["gain"]
    print(f"   [시야] 가운데 1대 {fov['center']['deg'][0]:.1f}° x {fov['center']['deg'][1]:.1f}° → 3x3 {fov['stitched']['deg'][0]:.1f}° x {fov['stitched']['deg'][1]:.1f}°"
          f"  (가로 {g['width']:.2f}배, 세로 {g['height']:.2f}배, 넓이 {g['area']:.2f}배)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="체커보드로 벌린 리그 캘리브레이션 + 스티칭 영상")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("folder", help="record_raw.py 의 녹화 폴더 (raw/NNNN/cam_r_c.jpg)")
    p.add_argument("--pattern", default="9x6")
    p.add_argument("--plane-m", type=float, default=4.0, help="맞출 배경 평면까지 거리 (가운데 카메라 기준, m)")
    p.add_argument("--pitch-mm", type=float, default=105.0, help="이웃 카메라 간격 (축척용)")
    p.add_argument("--focal-px", type=float, default=5241.0, help="초점거리 px (비닝 2 영상 기준. 25mm/4.8µm, 4m 초점이면 약 5241)")
    p.add_argument("--redetect", action="store_true", help="저장된 검출(fan_detections.json)을 쓰지 않고 다시 찾는다")
    p.add_argument("--center-sigma-mm", type=float, default=30.0, help="카메라 중심이 격자 자리에서 벗어나는 정도의 사전 폭(mm)")
    p.add_argument("--min-pairs", type=int, default=1, help="카메라를 이을 때 필요한 동시 검출 수")
    p = sub.add_parser("render")
    p.add_argument("folder")
    p.add_argument("--width", type=int, default=1600)
    p = sub.add_parser("stills", help="동영상 대신 그림 몇 장 (시야 테두리, 가운데 1대와 나란히)")
    p.add_argument("folder")
    p.add_argument("--frames", help="그릴 프레임 번호들 (쉼표). 주지 않으면 사람이 가장 적게 가린 프레임 하나")
    p.add_argument("--auto", action="store_true", help="--frames 와 함께 사람이 가장 적게 가린 프레임도 그린다")
    p.add_argument("--calibration", help="쓸 calibration (기본: <폴더>/fan_calibration.json)")
    p.add_argument("--blend", default="feather", choices=["feather", "seam", "none"],
                   help="feather = 겹친 곳을 섞음(어긋난 물체가 반투명 두 겹), seam = 이음선을 경계로 한 카메라만(두 겹 대신 이음선에서 끊김)")
    p.add_argument("--out-name", help="그림을 둘 하위 폴더 이름 (기본 fan_stills)")
    p.add_argument("--guessed-weight", type=float, default=0.02, help="방향을 어림한 카메라의 섞는 가중치 배수 (1 = 다른 카메라와 같게)")
    p = sub.add_parser("replane", help="맞출 평면 거리만 바꾼 calibration 만들기 (최적화 다시 안 함)")
    p.add_argument("folder")
    p.add_argument("--plane-m", type=float, required=True)
    p.add_argument("--calibration")
    args = parser.parse_args()
    {"calibrate": calibrate, "render": render, "stills": stills, "replane": replane}[args.cmd](args)


if __name__ == "__main__":
    main()
