"""
parallax_sweep.py — 우리 방식: 리그 구조를 이용한 시차 보정 (rig-aware plane sweep)

═══════════════════════════════════════════════════════════════════════════
 왜 필요한가
═══════════════════════════════════════════════════════════════════════════

 호모그래피는 "기준 평면(벽)" 하나만 정확히 맞춘다. 벽에서 튀어나온 물체는 카메라마다
 조금씩 다른 자리에 찍히고(시차), 그대로 겹치면 이중상이 된다.

 기존 방법들은 이 문제를 이렇게 다룬다.
   - 호모그래피        : 무시한다 → 이중상
   - APAP              : 영상을 부드럽게 휘어서 맞춘다 → 물체 안쪽은 맞지만 가장자리가 휜다
                         (부드러운 변형으로는 "물체는 밀리고 바로 옆 배경은 안 밀리는" 급격한 변화를 못 만든다)
   - 이음새(seam)      : 어긋난 물체를 한쪽 영상에서만 가져온다 → 이음새가 물체를 피할 수 있을 때만 통한다
   - 딥러닝(UDIS 계열) : 두 장 사이의 변형을 신경망이 추정한다 → 학습 데이터와 다른 장면·배열에서는 불안정

═══════════════════════════════════════════════════════════════════════════
 핵심 아이디어: "우리 리그는 시차가 어느 방향으로 생기는지 미리 안다"
═══════════════════════════════════════════════════════════════════════════

 일반적인 스티칭은 카메라가 어떻게 놓였는지 모른다고 가정한다. 그래서 어긋남을 2차원으로
 (어느 방향으로 얼마나) 찾아야 하고, 그만큼 틀리기 쉽다.

 3x3 어레이는 다르다. 카메라들이 한 평면 위에 나란히 놓여 같은 방향을 본다. 이 경우

     호모그래피로 벽을 맞춘 뒤에 남는 어긋남  =  κ(q) × b_k

        b_k  : 카메라 k가 가운데 카메라에서 떨어져 있는 방향과 거리 ("기준선 벡터", 카메라마다 상수)
        κ(q) : 그림의 위치 q에 있는 물체가 벽에서 얼마나 튀어나왔는지 (픽셀마다 숫자 하나)

 가 성립한다. 즉 카메라 k의 영상에서 물체는 반드시 b_k 방향으로만, κ에 비례해서 밀린다.
 (달리는 기차에서 보면 가까운 전봇대일수록 진행 반대 방향으로 빨리 지나가는 것과 같다.
  어느 방향으로 밀릴지는 기차의 진행 방향이 정하고, 얼마나 밀릴지는 거리가 정한다.)

 b_k는 캘리브레이션에서 한 번 구해 두면 된다. 그러면 남는 미지수는 픽셀마다 κ 하나뿐이다.
 2차원 탐색이 1차원 탐색으로 줄어든다.

═══════════════════════════════════════════════════════════════════════════
 방법 1단계: 평면 스윕 (plane sweep) — 카메라마다 자기 시점의 κ 지도를 구한다
═══════════════════════════════════════════════════════════════════════════

 카메라 한 대(k)를 정하고, 그 카메라가 찍은 픽셀마다 κ를 구한다. (가운데 카메라를 뺀 8대에 대해 반복)

 κ 후보를 0, 0.001, 0.002, … 하나씩 시험한다. 후보 하나는 "벽과 나란하고 벽에서 조금 떨어진
 가상의 평면" 하나에 해당한다. 평면을 벽에서부터 카메라 쪽으로 쓸고(sweep) 오는 셈이다.

   1. 후보 κ를 하나 정한다.
   2. 이웃 카메라 j의 (호모그래피로 벽에 맞춘) 영상을 κ·(b_j − b_k) 만큼 민다.
      물체가 정말 그 높이에 있다면, 이렇게 밀었을 때 이웃 영상 속의 그 물체가 카메라 k의 영상과 같은 자리에 온다.
   3. 픽셀마다 "카메라 k와 이웃들의 밝기가 서로 얼마나 다른가(분산)"를 잰다.
      같은 자리에 왔다면 밝기가 같으므로 분산이 작다.
   4. 모든 후보에 대해 반복한다. 이제 픽셀마다 "후보별 불일치 점수표"가 생긴다.
   5. 픽셀마다 점수가 가장 낮은 후보를 고르되, "이웃한 픽셀끼리는 κ가 비슷해야 한다"는 조건을 함께 건다.
      (Semi-Global Matching, Hirschmüller 2008)
      이 조건이 없으면 무늬가 없는 면(예: 상자의 밋밋한 옆면)에서 답이 정해지지 않는다. 어떻게 밀어도
      밝기가 같아서 모든 후보의 점수가 똑같기 때문이다. 조건을 걸면 그런 곳은 무늬가 있는 가장자리의
      답을 따라가게 되어, 물체 하나가 통째로 같은 κ를 갖는다.
   6. 어떤 후보에서도 이웃과 일치하지 않는 픽셀은 "이웃 카메라들에서는 물체에 가려진 배경"이다.
      가려지는 쪽은 항상 뒤에 있는 것이므로, 주변 값 중 더 먼 쪽(κ가 작은 쪽)으로 메운다.

 이 방식은 카메라가 많을수록 유리하다. 가로·세로·대각선 방향의 이웃이 모두 같은 κ를
 가리켜야 하므로, 한 방향에서 우연히 비슷해 보이는 무늬에 속을 가능성이 줄어든다.
 (여러 기준선을 함께 쓰는 스테레오: Okutomi & Kanade 1993, 평면 스윕: Collins 1996)

 부산물: κ 지도는 사실상 깊이 지도다 (κ가 클수록 카메라에 가깝다).

═══════════════════════════════════════════════════════════════════════════
 방법 2단계: 가운데 시점으로 옮기기 — 가까운 것이 먼 것을 가린다
═══════════════════════════════════════════════════════════════════════════

 최종 그림은 "가운데 카메라 자리에서 넓게 본 그림"이다. 카메라 k의 픽셀 p에 찍힌 표면은
 가운데 시점에서는

        q  =  p + κ(p) · b_k

 자리에 놓인다. 모든 픽셀을 이 식대로 옮기면 되는데, 두 가지 일이 생긴다.

   - 두 픽셀이 같은 자리 q로 간다 → 가까운 쪽(κ가 큰 쪽)만 남긴다.
        가운데 시점에서는 가까운 물체가 뒤의 벽을 가리기 때문이다. (3D 그래픽의 z-buffer와 같은 원리)
   - 어떤 픽셀도 오지 않는 자리 q가 생긴다 → "카메라 k에는 그곳이 안 보인다"는 뜻이다.
        그 자리는 카메라 k에서 가져오지 않고(가중치 0), 그곳이 실제로 보이는 다른 카메라가 맡는다.

 왜 "가운데 시점에서 한 번에" 구하지 않고 "카메라마다 구한 뒤 옮기는가" (처음엔 한 번에 구했다가 고친 부분):
   아래쪽 카메라들은 물체를 아래에서 올려다본다. 그래서 가운데 카메라에서는 물체에 가려질
   "물체 밑의 벽"도 본다. 가운데 시점의 픽셀 하나에 대해 "물체"와 "그 뒤의 벽" 두 답이 모두
   카메라들끼리 잘 일치해 버려서, 어느 쪽을 고를지 흔들렸다 (물체의 아랫부분이 깨져 나왔다).
   카메라 자기 시점에서는 픽셀 하나에 보이는 표면이 하나뿐이라 이런 혼동이 없고,
   가운데 시점으로 옮길 때 "가까운 쪽만 남긴다"는 규칙이 두 답 중 옳은 쪽을 자동으로 골라 준다.

 이렇게 구한 "가운데 시점의 κ"로 각 카메라 영상을 픽셀 단위로 되돌려 놓는다.
 휘는 양이 부드럽게 변하는 APAP와 달리 픽셀 단위로 정해지므로, 물체의 가장자리에서
 "물체는 밀고 배경은 그대로 두는" 급격한 변화도 표현할 수 있다.

═══════════════════════════════════════════════════════════════════════════
 한계 (정직하게)
═══════════════════════════════════════════════════════════════════════════
   - 두 대 이상이 겹쳐 보는 곳에서만 κ를 잴 수 있다. 한 대만 보는 곳은 주변 값으로 메운다.
   - 무늬가 없는 곳(흰 벽)은 어떻게 밀어도 밝기가 같아서 κ를 알 수 없다. 그런 곳은 "벽 위(κ=0)"로 둔다.
     (어차피 무늬가 없으면 어긋나도 눈에 보이지 않는다.)
   - 물체에 가려 어떤 카메라에서도 보이지 않는 배경은 복원할 수 없다.
   - 카메라들이 한 평면 위에 있고 같은 방향을 본다는 가정이 깨질수록(예: 부채꼴 배열) 맞지 않는다.
   - 렌즈 왜곡 보정은 하지 않는다. 왜곡이 크면 가장자리에서 밀리는 방향이 조금 틀어진다.
   - 구성 요소(평면+시차 모델, 평면 스윕, graph cut 이음새)는 각각 알려진 기법이다.
     "3x3 평행 어레이의 구조를 써서 이들을 묶은 것"이 우리 방식의 내용이다.
"""

import cv2
import numpy as np

# ───────────────────────── 설정값 ─────────────────────────
SWEEP_MEGAPIX = 2.0      # κ 탐색은 캔버스를 이 크기(백만 화소)로 줄여서 한다 (원본 크기로 하면 너무 느리다)
SWEEP_STEP = 0.5         # κ 후보의 간격: 가장 먼 카메라의 영상이 한 단계에 (축소본 기준) 0.5픽셀씩 밀리도록 잡는다
SWEEP_WINDOW = 5         # 밝기 차이를 잴 때 주변 5x5 픽셀을 묶어서 본다 (한 픽셀만 보면 노이즈에 속는다)
SWEEP_HIGHPASS = 21      # 밝기 비교 전에 주변 21x21 평균을 빼서 "무늬"만 남긴다 (카메라별 밝기 차이·비네팅 제거)
SWEEP_TRUNC = 40.0       # 밝기 차이가 이 값을 넘으면 그 이상은 똑같이 "많이 다름"으로 친다 (가려진 곳의 영향 제한)
SGM_SMALL = 6.0          # 이웃 픽셀과 κ가 한 단계 다를 때의 벌점 (완만한 기울기는 거의 허용)
SGM_LARGE = 60.0         # 이웃 픽셀과 κ가 두 단계 이상 다를 때의 벌점 (물체 경계처럼 뚝 끊기는 곳에서만 감수)
                         # 두 벌점은 불일치 점수(0~255)와 같은 단위다. 노이즈 수준의 점수가 5 안팎이다.
EDGE_GROW = 4            # 물체 경계를 다듬을 때 물체 쪽을 최대 몇 픽셀(축소본 기준)까지 넓혀 볼지
EDGE_MARGIN = 6.0        # 넓혔을 때 불일치 점수가 이만큼까지만 나빠져도 받아들인다 (노이즈 수준)
EDGE_JUMP = 3            # 이웃과 κ가 이 단계 이상 다를 때만 "물체 경계"로 본다
MATCH_GOOD = 12.0        # 고른 후보의 불일치 점수가 이 이하면 "잘 맞는다"고 본다 (노이즈 수준의 두 배쯤)
MATCH_RATIO = 0.5        # 그보다 높더라도 "벽 위"일 때의 점수를 절반 이하로 줄였다면 받아들인다
EVIDENCE_MIN = 20.0      # "벽 위"일 때보다 불일치 점수가 이만큼은 줄어야 "벽에서 떨어져 있다"는 근거로 친다
EVIDENCE_REACH = 20      # 그런 근거가 주변 이 픽셀(축소본 기준) 안에 하나도 없으면 벽 위(κ=0)로 되돌린다
UNMATCHED = 80.0         # 어떤 후보에서도 불일치 점수가 이보다 높으면 "맞는 답이 없는 픽셀"(가려진 곳)로 본다
BASELINE_PRIOR = 0.01    # 기준선 벡터를 다듬을 때 "처음 값 근처에 있어라"는 조건의 세기
BIG = 1e9                # "값 없음"을 나타내는 큰 수


# ═══════════════════════════════════════════════════════════════════════════
#  1. 기준선 벡터 b_k
# ═══════════════════════════════════════════════════════════════════════════

def grid_baselines(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """카메라별로 어림한 기준선 벡터들을 "규칙적인 격자"에 맞춘다.

    raw[k] 는 "카메라 k의 영상 한가운데가 가운데 카메라 좌표계에서 얼마나 옮겨지는가"로 어림한 값이다.
    그런데 이 값에는 카메라가 살짝 틀어져 장착된 영향이 섞여 있다. 초점거리가 긴 렌즈에서는
    카메라가 0.5도만 돌아가도 영상이 수십 픽셀 움직이는데, 그건 카메라의 "위치"와는 무관한 움직임이다.
    시차는 카메라의 위치 차이에서만 생기므로, 틀어짐의 영향은 걸러 내야 한다.

    리그는 카메라를 일정한 간격으로 배치한 것이므로 위치는 규칙적이다:

        b_k  ≈  (열 − 가운데 열) × bx  +  (행 − 가운데 행) × by

    bx(오른쪽 이웃까지의 벡터)와 by(아래쪽 이웃까지의 벡터) 두 개만 구하면 9대의 b_k가 모두 정해진다.
    9대의 어림값에 최소제곱법으로 맞추면, 제각각인 틀어짐의 영향은 서로 상쇄되어 줄어든다.
    """
    row, col = np.divmod(np.arange(rows * cols), cols)
    A = np.column_stack([col - cols // 2, row - rows // 2]).astype(np.float64)   # [카메라 수, 2]
    solution, *_ = np.linalg.lstsq(A, raw, rcond=None)                            # [[bx], [by]]
    return A @ solution


def solve_tracks(track_id: np.ndarray, cam_id: np.ndarray, points: np.ndarray,
                 baselines: np.ndarray, num_tracks: int):
    """같은 지점을 본 관측들(track)마다 "가운데 카메라에서 본 위치 t"와 "튀어나온 정도 κ"를 구한다.

    관측 하나 = (어느 묶음인가 track_id, 어느 카메라인가 cam_id, 호모그래피로 옮긴 위치 p)
    모델:  p  =  t  −  κ · b_cam          (파일 맨 위 설명의 식)

    묶음 하나에 대해 이 식을 최소제곱법으로 풀면 답이 간단한 공식으로 나온다.
        p̄, b̄ : 그 묶음에 속한 관측들의 p, b 평균
        κ  =  − Σ (p − p̄)·(b − b̄)  /  Σ ‖b − b̄‖²      ← "b가 달라질 때 p가 반대 방향으로 얼마나 따라 움직이는가"
        t  =  p̄ + κ · b̄
    묶음이 수천 개라 하나씩 풀면 느리므로, np.bincount(같은 번호끼리 합산)로 한꺼번에 계산한다.

    반환: (t [묶음 수, 2],  κ [묶음 수],  묶음별 최대 오차 [묶음 수] — 식에 얼마나 안 맞는가(픽셀))
    """
    count = np.bincount(track_id, minlength=num_tracks).astype(np.float64)
    b_obs = baselines[cam_id]                                           # 관측마다 그 카메라의 b

    def mean_per_track(values):   # [관측 수, 2] → 묶음별 평균 [묶음 수, 2]
        return np.column_stack([np.bincount(track_id, values[:, d], num_tracks) for d in range(2)]) / count[:, None]

    p_mean, b_mean = mean_per_track(points), mean_per_track(b_obs)
    dp, db = points - p_mean[track_id], b_obs - b_mean[track_id]

    numerator = np.bincount(track_id, (dp * db).sum(axis=1), num_tracks)
    denominator = np.bincount(track_id, (db * db).sum(axis=1), num_tracks)
    kappa = -numerator / np.maximum(denominator, 1e-9)
    target = p_mean + kappa[:, None] * b_mean

    # 식과의 차이: 관측별로 구한 뒤 묶음마다 가장 큰 값을 남긴다
    error = np.abs(dp + kappa[track_id, None] * db).max(axis=1)
    worst = np.zeros(num_tracks)
    np.maximum.at(worst, track_id, error)
    return target, kappa, worst


def refine_baselines(track_id: np.ndarray, cam_id: np.ndarray, points: np.ndarray,
                     start: np.ndarray, center: int, tolerance: float, iterations: int = 10) -> np.ndarray:
    """기준선 벡터 b_k 를 실제 특징점 짝에 맞게 다듬는다.

    grid_baselines()의 값은 "리그가 규칙적이다"라는 가정에서 나온 어림값이다.
    튀어나온 물체 위의 특징점은 실제로 b_k 방향으로 밀려 있으므로, 그 점들을 보면 b_k를 직접 잴 수 있다.

    풀어야 할 것: 모든 관측에 대해  p ≈ t − κ·b_cam  이 되게 하는 t, κ(묶음마다)와 b(카메라마다).
    t, κ 와 b 가 곱해져 있어서 한 번에 풀리지 않는다. 그래서 번갈아 가며 푼다 (교대 최소제곱법).
        (가) b를 고정하고 묶음마다 t, κ를 구한다          → solve_tracks()
        (나) t, κ를 고정하고 카메라마다 b를 구한다
                b_k  =  Σ κ·(t − p)  /  Σ κ²             (그 카메라가 포함된 관측들에 대한 합)
        를 몇 번 반복하면 수렴한다.

    주의할 점 두 가지:
      - 튀어나온 물체가 없는 장면에서는 κ가 전부 0에 가까워 (나)의 분모가 0이 된다. b를 정할 정보가
        없다는 뜻이다. 그럴 때는 처음 값을 그대로 쓰도록 "처음 값 근처에 있어라"는 약한 조건을 넣는다.
        (그런 장면에서는 시차 자체가 없으므로 b가 조금 틀려도 문제가 되지 않는다.)
      - 가운데 카메라는 기준이므로 b = (0, 0)으로 고정한다.
    """
    baselines = start.astype(np.float64).copy()
    num_tracks = int(track_id.max()) + 1 if len(track_id) else 0
    reach = np.linalg.norm(start, axis=1).max()   # 가장 먼 카메라까지의 거리 (오차 허용량을 정할 때 쓴다)

    for _ in range(iterations):
        target, kappa, worst = solve_tracks(track_id, cam_id, points, baselines, num_tracks)

        # 식에 잘 맞는 묶음만 쓴다. 시차가 큰 점은 b가 아직 부정확해서 생기는 오차가 섞여 있으므로 조금 더 봐준다.
        good = worst < tolerance + 0.15 * np.abs(kappa) * reach
        use = good[track_id]
        k_obs = kappa[track_id][use]
        diff = (target[track_id] - points)[use]          # t − p  (모델대로라면 κ·b 와 같다)

        new = np.zeros_like(baselines)
        for d in range(2):
            numerator = np.bincount(cam_id[use], k_obs * diff[:, d], len(baselines))
            denominator = np.bincount(cam_id[use], k_obs * k_obs, len(baselines))
            new[:, d] = (numerator + BASELINE_PRIOR * start[:, d]) / (denominator + BASELINE_PRIOR)
        new[center] = 0.0
        baselines = new
    return baselines


# ═══════════════════════════════════════════════════════════════════════════
#  2. 평면 스윕으로 κ 지도 구하기
# ═══════════════════════════════════════════════════════════════════════════

def semi_global(volume: np.ndarray, small: float, large: float) -> np.ndarray:
    """Semi-Global Matching: "이웃 픽셀끼리 κ가 비슷해야 한다"는 조건을 반영해 점수표를 고쳐 쓴다.

    volume[d, y, x] = 픽셀 (x, y)에서 후보 d의 불일치 점수 (작을수록 좋다)

    픽셀마다 따로 최솟값을 고르면 노이즈나 밋밋한 면에서 들쭉날쭉한 답이 나온다.
    그래서 "이웃과 다른 후보를 고르면 벌점"을 주고, 점수 + 벌점의 합이 전체적으로 가장 작은 답을 찾고 싶다.
    그림 전체에 대해 이 문제를 정확히 푸는 것은 매우 어렵지만, 한 줄(1차원)에 대해서는 쉽게 풀린다.
    SGM은 여러 방향의 줄(여기서는 →, ←, ↓, ↑ 네 방향)로 각각 풀어서 결과를 더하는 근사 방법이다.

    한 방향(→)의 계산: 왼쪽에서 오른쪽으로 한 칸씩 가면서
        L(x, d) = 점수(x, d) + min( L(x−1, d),              ← 왼쪽 픽셀과 같은 후보: 벌점 없음
                                   L(x−1, d±1) + small,     ← 한 단계 차이: 작은 벌점
                                   min_k L(x−1, k) + large ) ← 그 이상 차이: 큰 벌점 (얼마나 다르든 같은 벌점)
                  − min_k L(x−1, k)                          ← 값이 끝없이 커지지 않게 매번 빼 준다
    L(x, d)는 "왼쪽 끝에서 여기까지 오면서 여기서 후보 d를 골랐을 때의 최소 비용"이다.
    large가 차이의 크기와 무관하게 일정하다는 점이 중요하다. 물체 경계에서는 κ가 한 번에 크게 변하는데,
    그걸 "한 번의 큰 벌점"만 내고 허용한다는 뜻이다. 그래서 경계가 뭉개지지 않는다.

    반환: 네 방향의 L을 더한 것 [D, h, w]. 픽셀마다 이 값이 가장 작은 d가 최종 답이다.
    """
    total = np.zeros(volume.shape, np.uint16)
    for axis in (2, 1):                                   # 2: 가로줄을 따라, 1: 세로줄을 따라
        length = volume.shape[axis]
        for order in (range(length), range(length - 1, -1, -1)):   # 정방향, 역방향
            previous = None
            for n in order:
                # 줄에 수직인 방향은 한꺼번에 계산한다: 가로로 갈 때는 모든 행을 동시에 [D, h]
                data = (volume[:, :, n] if axis == 2 else volume[:, n, :]).astype(np.float32)
                if previous is None:
                    current = data
                else:
                    lowest = previous.min(axis=0)
                    neighbor = np.full_like(previous, BIG)                           # 한 단계 위/아래 후보 중 작은 쪽
                    neighbor[1:] = previous[:-1]
                    neighbor[:-1] = np.minimum(neighbor[:-1], previous[1:])
                    reach = np.minimum(np.minimum(previous, neighbor + small), lowest + large)
                    current = data + reach - lowest
                if axis == 2:
                    total[:, :, n] += current.astype(np.uint16)
                else:
                    total[:, n, :] += current.astype(np.uint16)
                previous = current
    return total


def fill_unknown(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """모르는 곳(known=False)을 주변의 아는 값으로 부드럽게 메운다 (pull-push 방식).

    그림을 절반씩 줄여 나가면 "아는 픽셀"이 점점 넓은 범위를 대표하게 된다 (pull).
    가장 작은 그림에서부터 다시 키워 오면서, 아는 값이 없는 곳만 더 작은 그림의 값으로 채운다 (push).
    결과적으로 아는 값에 가까운 곳은 그 값을 닮고, 먼 곳은 넓은 범위의 평균을 닮는다.
    """
    value_sum = (values * known).astype(np.float32)   # "값 × 아는가" 의 합
    weight = known.astype(np.float32)                 # "아는가" 의 합
    levels = [(value_sum, weight)]
    while min(value_sum.shape) > 8:
        value_sum, weight = cv2.pyrDown(value_sum), cv2.pyrDown(weight)
        levels.append((value_sum, weight))

    filled = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)   # 가장 작은 그림: 전체 평균에 가까운 값
    for value_sum, weight in reversed(levels[:-1]):
        coarse = cv2.pyrUp(filled, dstsize=(value_sum.shape[1], value_sum.shape[0]))
        fine = value_sum / np.maximum(weight, 1e-6)
        trust = np.clip(weight * 4.0, 0, 1)            # 아는 값이 주변에 충분히 있으면 그 값을, 없으면 작은 그림의 값을
        filled = trust * fine + (1 - trust) * coarse
    return np.where(known, values, filled).astype(np.float32)


def prepare_views(frames: list[np.ndarray], homographies: list[np.ndarray], gains: np.ndarray,
                  rois: list, origin: tuple, canvas_size: tuple, flat: np.ndarray | None = None):
    """카메라 영상 9장을 "호모그래피로 벽에 맞춘 상태의, 축소된 흑백 무늬 영상"으로 바꾼다.

    좌표 변환 순서: 카메라 픽셀 →(H)→ 가운데 좌표계 →(−xmin, −ymin)→ 캔버스 →(×scale)→ 축소 캔버스
    카메라마다 자기 ROI 크기의 작은 배열만 만든다 (캔버스 전체 크기로 만들면 대부분이 빈 공간이다).

    반환: (texture — 무늬 영상들,  valid — 비교에 쓸 수 있는 영역들,  footprint — 영상이 있는 영역들,
           offsets — 축소 캔버스에서 각 배열의 왼쪽 위 위치,  scale — 축소 비율)
    """
    xmin, ymin = origin
    canvas_w, canvas_h = canvas_size
    scale = min(1.0, float(np.sqrt(SWEEP_MEGAPIX * 1e6 / (canvas_w * canvas_h))))
    to_canvas = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], np.float64)
    shrink = np.diag([scale, scale, 1.0])

    texture, valid, footprint, offsets = [], [], [], []
    for k in range(len(frames)):
        x0, y0, w, h = rois[k]
        # 축소 캔버스에서 이 카메라 ROI의 위치. 왼쪽 위 끝을 정수로 맞춰야 9대가 같은 격자 위에 정확히 놓인다.
        ox, oy = int(np.floor((x0 - xmin) * scale)), int(np.floor((y0 - ymin) * scale))
        size = (int(np.ceil((x0 - xmin + w) * scale)) - ox + 1, int(np.ceil((y0 - ymin + h) * scale)) - oy + 1)
        to_roi = np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1]], np.float64)
        M = to_roi @ shrink @ to_canvas @ homographies[k]

        # 밝기 보정을 적용한 흑백 영상 (B, G, R 에 0.114, 0.587, 0.299 를 곱해 더하는 것이 표준 흑백 변환)
        gray = (frames[k].astype(np.float32) * (gains[k] * np.float32([0.114, 0.587, 0.299]))).sum(axis=2)
        if flat is not None:
            gray *= flat   # 비네팅 펴기 (가장자리가 어두운 것을 중심과 같은 밝기로)
        if scale < 1:   # 줄이기 전에 살짝 흐리게 해야 계단 현상(aliasing)이 안 생긴다
            gray = cv2.GaussianBlur(gray, (0, 0), 0.5 / scale)
        gray = cv2.warpPerspective(gray, M, size, flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones(frames[k].shape[:2], np.float32), M, size, flags=cv2.INTER_LINEAR)
        mask = cv2.erode((mask > 0.999).astype(np.float32), np.ones((3, 3), np.uint8))   # 가장자리 1픽셀은 버린다

        # 주변 평균을 빼서 무늬만 남긴다 (high-pass). 카메라마다 밝기가 조금 다르거나 렌즈 가장자리가
        # 어두워도(비네팅) 무늬는 같으므로, 무늬끼리 비교해야 공정하다.
        size_hp = (SWEEP_HIGHPASS, SWEEP_HIGHPASS)
        local_mean = cv2.blur(gray * mask, size_hp) / np.maximum(cv2.blur(mask, size_hp), 1e-3)
        # 영상 가장자리 근처에서는 "주변 평균"이 반쪽짜리 창으로 계산되어 다른 카메라와 값이 달라진다.
        # 그 차이가 가짜 불일치를 만들므로, 창의 절반 폭만큼 가장자리를 비교 대상에서 뺀다.
        border = SWEEP_HIGHPASS // 2
        inner = cv2.erode(mask, np.ones((2 * border + 1, 2 * border + 1), np.uint8))
        detail = cv2.GaussianBlur((gray - local_mean) * inner, (0, 0), 0.8) * inner

        texture.append(detail)
        valid.append(inner)
        footprint.append(mask > 0)
        offsets.append((ox, oy))
    return texture, valid, footprint, offsets, scale


def sweep_camera(ref: int, texture: list, valid: list, offsets: list, baselines: np.ndarray,
                 scale: float, first: int, last: int, step: float, max_shift: float):
    """방법 1단계: 카메라 ref 의 시점에서, 그 카메라 영상의 픽셀마다 κ를 구한다.

    여기서 "픽셀 위치 p"는 카메라 ref 의 영상을 호모그래피로 벽에 맞춰 놓은 상태에서의 위치다.
    (벽 위의 점이라면 p가 곧 가운데 시점에서의 위치이고, 튀어나온 점이라면 κ·b_ref 만큼 어긋나 있다.)

    반환: (κ 지도 [h, w],  measured — 이웃 카메라와 실제로 비교해서 잰 픽셀 [h, w] bool)
    """
    h, w = texture[ref].shape
    size = (w, h)
    ox, oy = offsets[ref]
    own, own_mask = texture[ref], valid[ref]

    # 이 카메라의 ROI와 겹칠 수 있는 이웃만 고른다 (멀리 떨어진 카메라는 밀어 봐야 겹치지 않는다)
    slack = 2 * max_shift * scale + 2
    others = []
    for j in range(len(texture)):
        hj, wj = texture[j].shape
        oxj, oyj = offsets[j]
        if j != ref and oxj < ox + w + slack and ox < oxj + wj + slack and oyj < oy + h + slack and oy < oyj + hj + slack:
            others.append(j)

    # ── 후보마다 "카메라들이 얼마나 일치하는가"를 계산해 점수표(volume)에 적는다 ──
    total, total_sq, count = (np.zeros((h, w), np.float32) for _ in range(3))
    # 점수는 0~255 정수로 저장한다 (float32로 두면 메모리를 4배 쓴다).
    # 분산의 제곱근(= 밝기 차이의 크기)에 비례하게 해서, SWEEP_TRUNC 이상이면 255가 되도록 한다.
    quantize = 255.0 / SWEEP_TRUNC
    volume = np.empty((last - first + 1, h, w), np.uint8)
    measured = own_mask > 0              # 모든 후보에서 이웃이 한 대 이상 겹쳐 본 픽셀 (= 비교가 공정하게 된 픽셀)
    window = (SWEEP_WINDOW, SWEEP_WINDOW)

    for index in range(first, last + 1):
        kappa = index * step
        total[:], total_sq[:], count[:] = own, own * own, own_mask     # 자기 자신은 밀지 않고 그대로
        for j in others:
            # 이웃 j의 영상을 카메라 ref 의 자리로 가져온다:
            #   κ·(b_j − b_ref) 만큼 밀고 (그 높이의 물체가 ref 영상과 같은 자리에 오도록),
            #   두 배열의 왼쪽 위 위치 차이만큼 옮긴다 (j의 배열 좌표 → ref의 배열 좌표).
            # 소수점 이동이므로 이웃 픽셀을 섞어서 계산된다 (선형 보간).
            tx, ty = kappa * (baselines[j] - baselines[ref]) * scale + (offsets[j][0] - ox, offsets[j][1] - oy)
            move = np.float32([[1, 0, tx], [0, 1, ty]])
            mask = (cv2.warpAffine(valid[j], move, size, flags=cv2.INTER_LINEAR) > 0.999).astype(np.float32)
            image = cv2.warpAffine(texture[j], move, size, flags=cv2.INTER_LINEAR) * mask
            total += image               # Σ x
            total_sq += image * image    # Σ x²
            count += mask                # 그 픽셀을 보는 카메라 수 n (자기 자신 포함)

        # 분산 = (Σx²)/n − (Σx/n)²  : 카메라들의 밝기가 서로 같으면 0, 다를수록 크다
        overlap = ((count >= 2) & (own_mask > 0)).astype(np.float32)   # 자기 + 이웃 한 대 이상이 보는 곳
        n = np.maximum(count, 1)
        variance = np.minimum(total_sq / n - (total / n) ** 2, SWEEP_TRUNC ** 2) * overlap
        # 주변 5x5의 평균으로 뭉친다. 겹치는 픽셀만 평균에 넣으려고 "합 / 개수" 형태로 나눈다.
        support = cv2.blur(overlap, window)
        cost = np.sqrt(np.maximum(cv2.blur(variance, window), 0) / np.maximum(support, 1e-6)) * quantize
        volume[index - first] = np.minimum(cost, 255)
        measured &= support > 0.3

    # 어떤 후보에서는 이웃이 보고 다른 후보에서는 안 보는 픽셀(겹침 영역의 경계 부근)은
    # 후보끼리 점수를 공정하게 비교할 수 없다. 그런 픽셀은 점수를 전부 0으로 지워서 "의견 없음"으로 만든다.
    volume[:, ~measured] = 0
    # 어떤 후보에서도 이웃과 일치하지 않는 픽셀 = 이웃 카메라들에서는 가려진 곳
    unmatched = measured & (volume.min(axis=0) > UNMATCHED)

    # ── 이웃끼리 비슷해야 한다는 조건을 걸고 픽셀마다 가장 좋은 후보를 고른다 (SGM) ──
    summed = semi_global(volume, SGM_SMALL, SGM_LARGE)
    best = summed.argmin(axis=0).astype(np.int16)                  # 픽셀마다 가장 좋은 후보의 번호 (0부터)
    last_index = summed.shape[0] - 1

    # ── 물체 경계 다듬기: 어느 쪽인지 애매한 경계 픽셀은 가까운 물체 쪽에 붙인다 ──
    # 물체의 테두리 선이 "카메라들이 떨어져 있는 방향"과 나란하면(예: 좌우로 놓인 카메라들이 보는 가로 테두리),
    # 그 선은 옆으로 밀어도 똑같아 보여서 물체 쪽인지 배경 쪽인지 점수로는 구별되지 않는다.
    # 물체의 윤곽선은 물체에 속하는 것이므로, 그런 픽셀은 물체 쪽 κ를 갖게 한다.
    # 무한정 번지지 않도록 경계에서 EDGE_GROW 픽셀까지만, 점수가 나빠지지 않는 경우에만 넓힌다.
    def data_at(index):   # 픽셀마다 "후보 index 를 골랐을 때의 불일치 점수"
        return np.take_along_axis(volume, index[None].astype(np.int64), axis=0)[0].astype(np.float32)

    for _ in range(EDGE_GROW):
        nearer = cv2.dilate(best, np.ones((3, 3), np.uint8))       # 주변 3x3에서 가장 큰(가장 가까운) 후보 번호
        accept = measured & (nearer - best >= EDGE_JUMP) & (data_at(nearer) <= data_at(best) + EDGE_MARGIN)
        if not accept.any():
            break
        best[accept] = nearer[accept]

    # ── 고른 후보가 정말로 잘 맞는지 확인하고, 아니면 벽 위(κ=0)로 되돌린다 ──
    # 탐색 범위 밖의 깊이에 있는 것(예: 기준 평면보다 한참 뒤에 있는 배경)은 어떤 후보를 시험해도 맞지 않는다.
    # 그래도 "그중 가장 덜 나쁜 후보"는 뽑히는데, 그 값으로 영상을 밀면 깊이 경계가 계단처럼 깨진다.
    # (실제 카메라 영상에서, 판과 그 뒤 배경의 경계에서 확인된 문제다.) 다음 둘 중 하나면 믿지 않는다:
    #   - 탐색 범위의 맨 끝 후보가 뽑혔다 → 진짜 답은 범위 밖에 있을 가능성이 높다
    #   - 뽑힌 후보의 점수가 여전히 높고(MATCH_GOOD 초과), 벽 위일 때에 비해 절반도 못 줄였다
    zero = np.full_like(best, -first)                                   # κ=0 에 해당하는 후보 번호
    chosen, plane = data_at(best), data_at(zero)
    at_end = (best <= 0) | (best >= last_index)
    poor = (chosen > MATCH_GOOD) & (chosen > MATCH_RATIO * plane)
    best[measured & (best != -first) & (at_end | poor)] = -first

    # ── 근거가 없는 곳은 벽 위(κ=0)로 되돌린다 ("확실할 때만 고친다") ──
    # 무늬가 없는 넓은 면(흰 벽, 초점이 나간 배경)에서는 어떤 후보든 점수가 비슷해서, 위의 선택이 사실상
    # 이웃 값이나 노이즈를 따라간 것일 뿐이다. 그런 값으로 영상을 밀면 엉뚱한 무늬가 끌려와 얼룩이 생긴다.
    # (실제 카메라 영상에서 확인된 문제다.) 그래서 다음 규칙을 둔다:
    #   근거 = "벽 위(κ=0)라고 했을 때의 점수" − "고른 후보의 점수"   (클수록 벽 위가 아니라는 증거가 뚜렷하다)
    #   주변 EVIDENCE_REACH 픽셀 안에 뚜렷한 근거(EVIDENCE_MIN 이상)가 하나도 없으면 κ=0 으로 되돌린다.
    # 주변까지 보는 이유: 물체의 밋밋한 안쪽은 자기 자리에는 근거가 없지만 가까운 테두리·글자에 근거가 있다.
    # κ=0 은 "호모그래피만 쓴 것"과 같으므로, 이 규칙은 최악의 경우에도 기존 방식보다 나빠지지 않게 하는 안전장치다.
    evidence = np.where(measured, np.maximum(data_at(zero) - data_at(best), 0), 0).astype(np.float32)
    reach = 2 * EVIDENCE_REACH + 1
    supported = cv2.dilate(evidence, np.ones((reach, reach), np.uint8)) >= EVIDENCE_MIN   # 주변의 가장 강한 근거
    best[~supported] = -first
    del volume
    best = best.astype(np.int64)

    # 소수점 보정: 후보는 띄엄띄엄 있지만 진짜 최소점은 그 사이 어딘가에 있다.
    # 최선의 후보와 그 앞뒤 후보의 점수 세 개를 지나는 포물선을 그리고, 그 꼭짓점을 최소점으로 삼는다.
    def score_at(index):
        return np.take_along_axis(summed, index[None], axis=0)[0].astype(np.float32)

    here = score_at(best)
    before = score_at(np.maximum(best - 1, 0))
    after = score_at(np.minimum(best + 1, last_index))
    del summed
    curvature = before - 2 * here + after
    usable = (best > 0) & (best < last_index) & (curvature > 1e-6)
    offset = np.where(usable, 0.5 * (before - after) / np.where(usable, curvature, 1), 0)
    kappa_map = ((best + first + np.clip(offset, -0.5, 0.5)) * step).astype(np.float32)
    # "벽 위" 후보(κ=0)가 뽑힌 픽셀은 소수점 보정 없이 정확히 0으로 둔다.
    # 벽은 호모그래피로 이미 정밀하게 맞춰져 있으므로, 노이즈 수준의 미세한 값으로 다시 흔들 이유가 없다.
    kappa_map[best + first == 0] = 0

    # ── 답이 없는 픽셀(이웃에서는 가려진 배경)은 주변의 "먼 쪽" 값으로 메운다 ──
    # 방법: 그런 픽셀을 아주 큰 값으로 바꿔 놓고, "주변 3x3의 최솟값으로 바꾸기"를 반복한다.
    # 한 번 할 때마다 주변의 작은 값이 한 픽셀씩 번져 들어오므로, 띠의 양옆 값 중 작은 쪽(배경)이 띠를 채운다.
    if unmatched.any():
        spread = np.where(unmatched, BIG, kappa_map).astype(np.float32)
        for _ in range(int(np.ceil(2 * max_shift * scale)) + 2):   # 띠의 폭은 최대 시차를 넘지 않는다
            still = spread > BIG / 2
            if not still.any():
                break
            spread = np.where(still, cv2.erode(spread, np.ones((3, 3), np.uint8)), spread)
        kappa_map = np.where(unmatched & (spread < BIG / 2), spread, kappa_map).astype(np.float32)

    # ── 재지 못한 곳(이 카메라만 보는 곳)은 잰 곳의 값으로 부드럽게 메우고, 튀는 값을 정리한다 ──
    kappa_map = fill_unknown(kappa_map, measured)
    kappa_map = cv2.medianBlur(kappa_map, 5)    # 주변 5x5의 중간값으로 바꾼다: 혼자 튀는 값이 사라진다
    return kappa_map, measured


def to_center_view(kappa: np.ndarray, footprint: np.ndarray, baseline: np.ndarray, scale: float):
    """방법 2단계: 카메라 시점의 κ 지도를 가운데 시점으로 옮기고, 그 카메라에 안 보이는 자리를 찾는다.

    카메라의 픽셀 p에 있는 표면은 가운데 시점에서 q = p + κ(p)·b 에 놓인다.

        1. 모든 픽셀 p를 q로 보낸다. 같은 q에 여럿이 오면 κ가 가장 큰(가장 가까운) 것만 남긴다.
        2. 아무것도 오지 않은 q는 이 카메라에 안 보이는 자리다 (물체에 가려진 배경).
        3. 확인: q에서 거꾸로 p' = q − κ(q)·b 로 되짚어 갔을 때, 그 자리의 κ가 q에 적힌 κ와 같아야 한다.
           다르다면 반올림으로 어긋난 것이므로 그 q도 안 보이는 자리로 친다.

    반환: (가운데 시점의 κ 지도 [h, w],  visible — 이 카메라에 보이는 자리 [h, w] bool)
    """
    h, w = kappa.shape
    reach = float(np.linalg.norm(baseline)) * scale
    ys, xs = np.mgrid[0:h, 0:w]

    # 1. 보내기 (z-buffer)
    qx = np.rint(xs + kappa * baseline[0] * scale).astype(np.int64)
    qy = np.rint(ys + kappa * baseline[1] * scale).astype(np.int64)
    inside = footprint & (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
    nearest = np.full(h * w, -BIG, np.float32)
    np.maximum.at(nearest, (qy * w + qx)[inside], kappa[inside])
    nearest = nearest.reshape(h, w)
    # 반올림 때문에 1픽셀짜리 빈칸이 생길 수 있다. 빈칸만 이웃 값으로 채워 본다 (3번에서 다시 확인한다).
    empty = nearest < -BIG / 2
    nearest = np.where(empty, cv2.dilate(nearest, np.ones((3, 3), np.uint8)), nearest)

    # 2. 빈칸
    empty = nearest < -BIG / 2
    center = np.where(empty, 0, nearest).astype(np.float32)

    # 3. 되짚어 확인
    px = np.clip(np.rint(xs - center * baseline[0] * scale), 0, w - 1).astype(np.int64)
    py = np.clip(np.rint(ys - center * baseline[1] * scale), 0, h - 1).astype(np.int64)
    tolerance = 1.5 / reach   # 1.5픽셀 밀리는 정도의 κ 차이는 같은 표면으로 본다
    visible = ~empty & footprint[py, px] & (np.abs(kappa[py, px] - center) <= tolerance)

    # 안 보이는 자리의 κ는 색을 가져오는 데 쓰이지 않지만, 지도가 매끄럽도록 주변 값으로 메워 둔다
    center = fill_unknown(center, visible)
    # 경계는 불확실하므로 "보인다" 쪽을 1픽셀 깎아 낸다
    visible = cv2.erode(visible.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return center, visible


def sweep_parallax(frames: list[np.ndarray], homographies: list[np.ndarray], baselines: np.ndarray,
                   gains: np.ndarray, rois: list, origin: tuple, canvas_size: tuple,
                   kappa_range: tuple, max_shift: float, verbose: bool = True,
                   flat: np.ndarray | None = None) -> dict:
    """우리 방식의 전체 과정: 카메라마다 κ 지도를 구하고(1단계) 가운데 시점으로 옮긴다(2단계).

    frames       : 카메라 영상 9장 (원본)
    homographies : 카메라 k → 가운데 카메라 좌표계
    baselines    : 기준선 벡터 b_k [9, 2] (가운데 좌표계의 픽셀 단위)
    gains        : 밝기 보정 배율 [9, 3]
    rois         : 카메라별 (x0, y0, w, h) — 가운데 좌표계에서 차지하는 직사각형
    origin       : 캔버스의 왼쪽 위 끝이 가운데 좌표계에서 어디인가 (xmin, ymin)
    canvas_size  : (가로, 세로)
    kappa_range  : 탐색할 κ의 범위 (작은 값, 큰 값) — 캘리브레이션에서 특징점으로 어림한 범위
    max_shift    : 어떤 카메라든 이 픽셀 이상은 밀지 않는다 (ROI에 둔 여유의 크기)
    flat         : 비네팅을 펴는 지도 (원본 영상 크기, 없으면 보정하지 않음)

    반환: {"kappa": 카메라별 가운데 시점 κ 지도(축소본), "visible": 카메라별 "보이는 자리"(축소본),
           "offsets": 카메라별 축소본 배열의 왼쪽 위 위치, "scale": 축소 비율, "step": 후보 간격,
           "display": 구경용으로 9대의 κ 지도를 캔버스 한 장에 합친 것}
    """
    say = print if verbose else (lambda *a, **k: None)
    num_cams = len(frames)
    canvas_w, canvas_h = canvas_size
    texture, valid, footprint, offsets, scale = prepare_views(frames, homographies, gains, rois, origin, canvas_size, flat)

    # κ 후보: 번호 × step  (0번이 κ=0, 즉 벽)
    reach = float(np.linalg.norm(baselines, axis=1).max())     # 가장 먼 카메라의 기준선 길이
    step = SWEEP_STEP / (reach * scale)                        # 후보 사이의 간격
    limit = max_shift / reach                                  # ROI 여유를 넘지 않는 κ의 한계
    first = min(int(np.floor(max(kappa_range[0], -limit) / step)), -2)
    last = max(int(np.ceil(min(kappa_range[1], limit) / step)), 2)
    say(f"   κ 탐색: 축소 비율 {scale:.2f}, 후보 {last - first + 1}개 "
        f"(가장 먼 카메라 기준 시차 {first * step * reach:.0f} ~ {last * step * reach:.0f}px)")

    small_w, small_h = int(np.ceil(canvas_w * scale)) + 1, int(np.ceil(canvas_h * scale)) + 1
    display = np.full((small_h, small_w), -BIG, np.float32)
    kappas, visibles = [], []
    for k in range(num_cams):
        h, w = texture[k].shape
        if np.linalg.norm(baselines[k]) < 1e-6:
            # 가운데 카메라: 기준선이 0이라 κ가 얼마든 밀리지 않는다. 구할 필요가 없다.
            kappas.append(np.zeros((h, w), np.float32))
            visibles.append(footprint[k].copy())
            continue
        own_kappa, measured = sweep_camera(k, texture, valid, offsets, baselines, scale, first, last, step, max_shift)
        center_kappa, visible = to_center_view(own_kappa, footprint[k], baselines[k], scale)
        kappas.append(center_kappa)
        visibles.append(visible)

        ox, oy = offsets[k]
        region = display[oy:oy + h, ox:ox + w]
        region[visible] = np.maximum(region[visible], center_kappa[visible])   # 구경용: 보이는 것 중 가장 가까운 값
        inside = footprint[k].sum()
        say(f"   카메라 {k}: 이웃과 비교해 잰 영역 {measured.sum() / inside * 100:3.0f}%, "
            f"벽에서 벗어난 영역 {(np.abs(own_kappa[footprint[k]]) > step).mean() * 100:4.1f}%, "
            f"가운데 시점에서 가려지는 영역 {(footprint[k] & ~visible).sum() / inside * 100:4.1f}%")

    display[display < -BIG / 2] = 0
    return {"kappa": kappas, "visible": visibles, "offsets": offsets, "scale": scale, "step": step, "display": display}


# ═══════════════════════════════════════════════════════════════════════════
#  3. κ 지도를 실제 워핑에 쓰기
# ═══════════════════════════════════════════════════════════════════════════

def build_sweep_map(H: np.ndarray, baseline: np.ndarray, roi: tuple, origin: tuple, parallax: dict, cam: int):
    """카메라 한 대의 "최종 그림의 각 픽셀이 원본 영상의 어느 좌표에서 색을 가져오는가" 지도를 만든다.

        원본 좌표 = H⁻¹ · ( q − κ(q)·b )

            q      : 최종 그림(가운데 카메라 시점)에서의 위치
            κ(q)   : 이 카메라가 본 표면을 가운데 시점으로 옮겨 놓은 κ 지도 (to_center_view 의 결과)
            κ(q)·b : 그 자리의 물체가 이 카메라에서는 그만큼 밀려 보인다
            H⁻¹    : 가운데 좌표계 → 이 카메라의 원본 픽셀 좌표

    반환: ((map_x, map_y) — cv2.remap 에 넣을 지도,  visible — 이 카메라에 보이는 픽셀 [h, w] bool)
    """
    x0, y0, w, h = roi
    xmin, ymin = origin
    scale = parallax["scale"]
    ox, oy = parallax["offsets"][cam]
    px, py = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    # 이 ROI 픽셀들이 축소본 배열에서 어디인지 계산해 κ를 읽어 온다 (축소본 → 원래 크기로 부드럽게 확대)
    sx, sy = (px + (x0 - xmin)) * scale - ox, (py + (y0 - ymin)) * scale - oy
    kappa = cv2.remap(parallax["kappa"][cam], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    visible = cv2.remap(parallax["visible"][cam].astype(np.float32), sx, sy,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0.5

    X = px + x0 - kappa * np.float32(baseline[0])
    Y = py + y0 - kappa * np.float32(baseline[1])
    Hi = np.linalg.inv(H).astype(np.float32)
    denom = Hi[2, 0] * X + Hi[2, 1] * Y + Hi[2, 2]
    map_x = (Hi[0, 0] * X + Hi[0, 1] * Y + Hi[0, 2]) / denom
    map_y = (Hi[1, 0] * X + Hi[1, 1] * Y + Hi[1, 2]) / denom
    return (map_x, map_y), visible


def colorize_parallax(parallax: dict, canvas_size: tuple) -> np.ndarray:
    """κ 지도를 사람이 볼 수 있는 그림으로 바꾼다: 벽(κ=0)은 파랑, 많이 튀어나올수록 빨강.

    κ가 클수록 카메라에 가깝다는 뜻이므로, 이 그림은 대략적인 깊이 지도이기도 하다.
    """
    kappa = cv2.resize(parallax["display"], canvas_size, interpolation=cv2.INTER_LINEAR)
    top = max(float(np.abs(kappa).max()), 1e-6)
    level = np.clip(kappa / top * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(level, cv2.COLORMAP_JET)
