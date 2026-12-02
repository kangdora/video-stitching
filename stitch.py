"""
stitch.py — 3x3 카메라 어레이 영상 스티칭

═══════════════════════════════════════════════════════════════════════════
 전체 흐름 (이 파일도 위에서 아래로 이 순서대로 적혀 있다)
═══════════════════════════════════════════════════════════════════════════

 [1부] 캘리브레이션 — 카메라 리그당 "딱 한 번"만 하면 된다
    ① 특징점 찾기      : 각 영상에서 "눈에 띄는 점"들을 찾는다 (SIFT 또는 ORB)
    ② 특징점 짝짓기    : 이웃한 두 카메라에서 "같은 지점"을 찍은 점끼리 짝을 짓는다
    ③ 호모그래피 추정  : 짝들로부터 "카메라 j 영상을 카메라 i 영상에 맞추는 변환"을 구한다 (RANSAC)
    ④ 전체 정렬        : 쌍별 변환을 이어 붙여 9대 모두를 가운데 카메라 기준으로 맞춘다 (대략)
    ④-2 동시 최적화    : 12쌍 전부가 동시에 잘 맞도록 9대의 변환을 한꺼번에 다듬는다 (정밀)
    ④-3 시차 분석      : 튀어나온 물체가 카메라마다 "어느 방향으로" 밀려 보이는지(기준선 벡터)를 구한다
    ④-4 국소 워핑(APAP): 호모그래피로 안 맞는 부분(시차)을 영상을 부분부분 살짝 휘어서 맞춘다
    ⑤ 밝기/색 보정     : 카메라마다 다른 밝기를 맞추는 배율(gain)을 구한다
    → 결과를 calibration.json 에 저장

 [2부] 스티칭 — 매 프레임마다 반복 (캘리브레이션 결과를 재사용)
    ⑥ 배치 준비        : 최종 그림(캔버스) 크기, 각 카메라가 붙을 위치, 블렌딩 가중치 계산
    ⑥-2 시차 지도      : (우리 방식 sweep 일 때만) 장면의 픽셀마다 "얼마나 튀어나왔는지"를 구한다
    ⑦ 프레임 합성      : 워핑(변형) → gain 곱하기 → 섞기(블렌딩)

 왜 둘로 나누나?
    카메라는 리그에 고정되어 있으므로 "어느 카메라가 어디에 붙는가"는 프레임마다 변하지 않는다.
    그래서 비싸고 실패할 수도 있는 [1부]는 한 번만 하고, 영상에서는 싸고 안정적인 [2부]만 반복한다.
    (매 프레임 특징점을 새로 찾으면 느릴 뿐 아니라 프레임마다 결과가 미세하게 달라져 화면이 떨린다.)

═══════════════════════════════════════════════════════════════════════════
 핵심 개념: 호모그래피(homography)
═══════════════════════════════════════════════════════════════════════════

 3x3 행렬 H 하나로 "한 영상의 픽셀 (x, y)가 다른 영상의 어디 (x', y')에 해당하는가"를 나타낸 것.

        [x'·w]       [x]
        [y'·w] = H · [y]        ← 계산 후 마지막 값 w로 나눠야 진짜 (x', y')가 된다
        [  w ]       [1]

 이동·회전·확대뿐 아니라 "비스듬히 본 것처럼 기울어지는" 원근 변형까지 표현할 수 있다.

 ※ 중요한 한계: 호모그래피 하나로 두 영상이 "정확히" 맞는 건 아래 경우뿐이다.
      (a) 찍는 대상이 평면일 때 (벽, 바닥, 문서 등)
      (b) 대상이 카메라 간격에 비해 충분히 멀 때
    평면에서 튀어나온 입체 물체는 카메라 위치가 달라서 생기는 시차(parallax) 때문에
    어떤 H를 써도 완벽히 맞지 않는다. 그 나머지를 줄이려는 방법이 아래 두 가지다.

═══════════════════════════════════════════════════════════════════════════
 이 파일이 지원하는 알고리즘 조합 (결과물 3 "알고리즘별 비교"의 대상)
═══════════════════════════════════════════════════════════════════════════

 "정렬(어떻게 겹쳐 놓을까)"과 "블렌딩(겹친 곳을 어떻게 섞을까)"은 서로 독립된 선택이다.

   정렬 --warp
     homography : 카메라마다 호모그래피 하나 (기본. 평면 대상이면 이것으로 충분)
     apap       : 호모그래피 + 국소 워핑. 영상을 격자로 나눠 부분마다 조금씩 다른 변환을 써서
                  시차로 어긋난 부분까지 맞춘다 (APAP: As-Projective-As-Possible, Zaragoza 외 2013)

   블렌딩 --blend
     feather    : 겹친 곳을 "가장자리에서 먼 정도"에 비례해 가중 평균 (기본. 단순하고 빠름)
     seam       : 겹친 곳에서 두 영상이 가장 비슷한 경로(이음새)를 찾아 그 선을 경계로 한쪽 영상만 쓰고
                  (graph cut, Kwatra 외 2003), 경계는 주파수 대역별로 섞는다 (multi-band, Burt & Adelson 1983)
     none       : 섞지 않고 덮어쓰기 (비교용)

     sweep      : ★우리 방식★ 호모그래피 + 리그 구조를 이용한 시차 보정.
                  3x3 어레이는 카메라들이 나란히 놓여 있어서 시차가 생기는 "방향"을 미리 알 수 있다.
                  그래서 픽셀마다 "얼마나 튀어나왔는지" 숫자 하나만 찾으면 되고, 그 값으로 각 카메라 영상을
                  픽셀 단위로 되돌려 놓는다. 자세한 설명과 구현은 parallax_sweep.py 에 있다.

   어긋난 두 영상을 평균 내면 이중상(ghost)이 생긴다. apap와 sweep은 "어긋남 자체를 줄이는" 방법이고,
   seam은 "어긋난 곳을 평균 내지 않고 한쪽만 고르는" 방법이다. 둘은 같이 쓸 수 있다.

═══════════════════════════════════════════════════════════════════════════
 실행 방법
═══════════════════════════════════════════════════════════════════════════
    python stitch.py calibrate data/images                     # [1부] → calibration.json 생성
    python stitch.py image data/images                         # [2부] 정지 영상 9장 → output/panorama.png
    python stitch.py image data/images --warp apap --blend seam
    python stitch.py image data/images --warp sweep --blend seam   # 우리 방식
    python stitch.py video data/video                          # [2부] 동영상 9개  → output/panorama.mp4

    python stitch.py calibrate data/images --feature orb       # ①을 SIFT 대신 ORB로
    python stitch.py image data/images --no-gain --blend none  # 보정을 꺼서 각 단계의 효과 확인

 입력 파일 이름 규칙: cam_{행}_{열}.확장자   예) cam_0_0.png (좌상단) … cam_2_2.png (우하단)
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import parallax_sweep as ps   # 우리 방식(리그 구조를 이용한 시차 보정)의 구현

# ───────────────────────── 설정값 ─────────────────────────
GRID_ROWS, GRID_COLS = 3, 3
NUM_CAMS = GRID_ROWS * GRID_COLS
CENTER = (GRID_ROWS // 2) * GRID_COLS + (GRID_COLS // 2)   # 가운데 카메라 번호 (3x3이면 4)

MAX_FEATURES = 8000      # ①에서 영상 한 장당 쓸 특징점 최대 개수 (많을수록 정확하지만 ②가 느려진다)
RATIO_TEST = 0.75        # ②에서 "애매한 짝"을 버리는 기준. 작을수록 엄격 (보통 0.7~0.8)
RANSAC_THRESHOLD = 3.0   # ③에서 "이 짝은 H와 잘 맞는다"고 인정하는 오차 한계 (픽셀)
MIN_INLIERS = 20         # ③에서 잘 맞는 짝이 이보다 적으면 그 카메라 쌍은 실패로 본다
GAIN_PATCH = 31          # ⑤에서 밝기를 잴 때 주변 몇 픽셀을 평균 낼지 (31x31)
MAX_CANVAS_PIXELS = 400_000_000   # 캔버스가 이보다 크면 캘리브레이션이 틀린 것으로 보고 중단
CALIBRATION_VERSION = 2  # calibration.json 의 형식 번호. 저장 내용이 바뀌면 올린다 (옛 파일을 잘못 쓰지 않게)

# 시차(튀어나온 물체가 카메라마다 밀려 보이는 양) 관련 — ④-3, ④-4, ⑥-2 공통
MAX_PARALLAX = 0.04      # 다룰 수 있는 최대 시차 = 영상 가로 길이의 4% (1920이면 77픽셀, 3072면 123픽셀)
                         # 이보다 더 벗어난 짝은 틀린 짝으로 보고, 카메라 ROI에도 사방으로 이만큼 여유를 둔다
APAP_EPIPOLAR_TOL = 3.0  # 시차가 "카메라가 떨어진 방향"에서 이 픽셀 이상 벗어난 짝도 틀린 짝으로 본다

# ④-4 국소 워핑(APAP) 관련
APAP_CELL = 40           # 격자 한 칸의 크기(픽셀). 칸마다 변환을 따로 구한다
APAP_SIGMA = 60.0        # 한 격자점이 "주변 몇 픽셀 안의 짝"을 주로 참고할지 (가우시안 폭)
APAP_GAMMA = 0.02        # 멀리 있는 짝에도 주는 최소 가중치 (0이면 불안정, 1이면 그냥 호모그래피)
APAP_ANCHORS = (9, 6)    # "여기는 그대로 둬라"는 고정점을 가로 9 x 세로 6개 깐다

# ⑦ seam 블렌딩 관련
SEAM_MEGAPIX = 0.15      # 이음새는 이 크기(백만 화소)로 줄인 영상에서 찾는다 (원본 크기는 너무 느림)
BLEND_BANDS = 5          # 멀티밴드 블렌딩의 대역(피라미드 층) 수

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# ═══════════════════════════════════════════════════════════════════════════
#  입출력 도우미
# ═══════════════════════════════════════════════════════════════════════════

def cam_index(row: int, col: int) -> int:
    """(행, 열) → 카메라 번호. 왼쪽 위부터 오른쪽으로 0,1,2 / 3,4,5 / 6,7,8.

        0 1 2
        3 4 5      ← 4번이 가운데(CENTER)
        6 7 8
    """
    return row * GRID_COLS + col


def find_camera_files(folder: str) -> list[Path]:
    """폴더에서 cam_{행}_{열}.* 파일 9개를 찾아 카메라 번호 순서대로 돌려준다."""
    if not Path(folder).is_dir():
        raise SystemExit(f"폴더가 없습니다: {folder}")
    files: dict[int, Path] = {}
    for path in sorted(Path(folder).iterdir()):
        m = re.fullmatch(r"cam_(\d+)_(\d+)", path.stem)
        if m and path.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
            files[cam_index(int(m.group(1)), int(m.group(2)))] = path
    missing = [i for i in range(NUM_CAMS) if i not in files]
    if missing:
        raise SystemExit(f"{folder} 에 카메라 파일이 부족합니다. 없는 번호: {missing} "
                         f"(이름 규칙: cam_행_열.png 또는 .mp4)")
    return [files[i] for i in range(NUM_CAMS)]


def read_first_frame(path: Path) -> np.ndarray:
    """정지 영상이면 그대로, 동영상이면 첫 프레임을 읽는다. (BGR 컬러, uint8)

    ※ 실제 카메라를 쓸 때 필요할 수 있는 것: 렌즈 왜곡 보정
       실제 렌즈는 직선을 살짝 휘게 찍는다(특히 광각). 호모그래피는 "직선은 직선으로" 가는 변환이라
       휜 영상끼리는 가장자리에서 안 맞는다. 이 리그의 25mm 렌즈는 화각이 좁아 왜곡이 작을 것으로
       예상되지만, 결과의 가장자리가 안 맞으면 체커보드로 왜곡 계수를 구해
       여기서 cv2.undistort(image, K, dist)를 먼저 적용해야 한다.
    """
    if path.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"동영상을 읽을 수 없습니다: {path}")
        return frame
    # np.fromfile + imdecode: cv2.imread는 Windows에서 한글이 들어간 경로를 못 읽기 때문에 이렇게 읽는다
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"영상을 읽을 수 없습니다: {path}")
    return image


def save_image(path, image: np.ndarray):
    """영상을 저장한다. (cv2.imwrite 대신: 한글 경로에서도 동작하게)"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise SystemExit(f"영상을 저장할 수 없습니다: {path}")
    encoded.tofile(str(path))


# ═══════════════════════════════════════════════════════════════════════════
#  [1부] 캘리브레이션
# ═══════════════════════════════════════════════════════════════════════════

# ───────────── ① 특징점 찾기 ─────────────

def detect_features(image: np.ndarray, method: str = "sift"):
    """영상에서 특징점을 찾고, 점마다 "지문(descriptor)"을 만든다.

    특징점(keypoint)  : 모서리·점·글자 획처럼 주변과 뚜렷이 구별되는 위치.
                        밋밋한 영역(하늘, 흰 벽)에서는 거의 안 나온다.
    지문(descriptor)  : 그 점 주변 무늬를 숫자 여러 개로 요약한 것.
                        같은 지점을 다른 카메라가 찍어도(약간 회전·확대·밝기가 달라도)
                        비슷한 숫자가 나오도록 설계되어 있다. → 이걸로 ②에서 짝을 찾는다.

    method — 두 가지 대표 알고리즘을 고를 수 있다 (결과물 2 "특징점 매칭 결과"에서 둘을 비교한다)
        "sift" : SIFT (Lowe 2004). 지문 = 실수 128개. 정확하고 크기·회전 변화에 강하다. 느린 편. (기본)
        "orb"  : ORB (Rublee 외 2011). 지문 = 0/1 비트 256개. 매우 빠르지만 SIFT보다 덜 정밀하다.

    반환: (점 좌표 배열 [N, 2] (x, y), 지문 배열 [N, D])
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   # 특징점은 밝기 무늬만 보므로 흑백으로
    # 대비 보정 (CLAHE: Contrast Limited Adaptive Histogram Equalization)
    #   영상을 8x8 구역으로 나누고 구역마다 밝기 분포를 넓게 펴 준다. 어둡거나 흐릿해서 무늬가 약한 곳도
    #   모서리가 또렷해져 특징점이 잡힌다. 실제 카메라 영상에서 이것이 없으면 겹침이 좁은 쌍이 실패했다.
    #   (clipLimit 은 대비를 얼마나 세게 올릴지의 한계. 너무 크면 노이즈까지 무늬처럼 보인다.)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if method == "sift":
        detector = cv2.SIFT_create(nfeatures=MAX_FEATURES)
    elif method == "orb":
        detector = cv2.ORB_create(nfeatures=MAX_FEATURES)
    else:
        raise SystemExit(f"모르는 특징점 방식: {method} (sift 또는 orb)")
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    points = np.float32([kp.pt for kp in keypoints]).reshape(-1, 2)
    return points, descriptors


# ───────────── ② 특징점 짝짓기 ─────────────

def neighbor_pairs() -> list[tuple[int, int]]:
    """격자에서 상하좌우로 붙어 있는 카메라 쌍 목록. 3x3이면 12쌍.

        0─1─2
        │ │ │      가로 6쌍 + 세로 6쌍 = 12쌍
        3─4─5      (대각선 쌍은 겹치는 면적이 작아서 쓰지 않는다)
        │ │ │
        6─7─8

    왜 이웃끼리만? 떨어진 카메라는 겹치는 영역이 작거나 없어서 짝이 잘 안 나오고,
    괜히 시도하면 우연히 비슷한 무늬끼리 엉뚱하게 짝지어질 위험만 있다.
    "어느 카메라가 어디 달려 있는지"는 우리가 이미 아는 정보이므로 적극 활용한다.
    """
    pairs = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if c + 1 < GRID_COLS:
                pairs.append((cam_index(r, c), cam_index(r, c + 1)))   # 오른쪽 이웃
            if r + 1 < GRID_ROWS:
                pairs.append((cam_index(r, c), cam_index(r + 1, c)))   # 아래쪽 이웃
    return pairs


def match_features(desc_i: np.ndarray, desc_j: np.ndarray, method: str = "sift") -> list[tuple[int, int]]:
    """카메라 i와 j의 지문을 비교해 "같은 지점일 것 같은" 점끼리 짝을 짓는다.

    방법: j의 점 하나마다, i의 모든 점 중 지문이 가장 비슷한 점 2개(1등, 2등)를 찾는다.
          "비슷함"의 기준은 지문 종류에 따라 다르다.
              SIFT(실수)  → 숫자들의 차이를 제곱해서 더한 거리 (L2 거리)
              ORB(비트)   → 서로 다른 비트의 개수 (해밍 거리)

    비율 검사(ratio test):
        1등이 2등보다 "확실히" 더 비슷할 때만 짝으로 인정한다.
        (1등 거리 < 0.75 × 2등 거리)
        1등과 2등이 비슷비슷하다면 = 비슷한 무늬가 여러 곳에 있다는 뜻 = 어느 게 진짜인지 모름 → 버림.
        예: 벽돌 벽처럼 반복 무늬가 있으면 이 검사에서 많이 걸러진다.

    반환: [(i쪽 점 번호, j쪽 점 번호), ...]
    """
    if desc_i is None or desc_j is None or len(desc_i) < 2 or len(desc_j) < 2:
        return []
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm)   # BF = Brute Force, 전부 다 비교해 보는 단순한 방식
    candidates = matcher.knnMatch(desc_j, desc_i, k=2)   # j의 각 점에 대해 i에서 가장 가까운 2개
    good = []
    for pair in candidates:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < RATIO_TEST * second.distance:
            good.append((best.trainIdx, best.queryIdx))   # train = i쪽, query = j쪽
    return good


# ───────────── ③ 호모그래피 추정 ─────────────

def estimate_homography(points_i: np.ndarray, points_j: np.ndarray):
    """짝지어진 점들로부터 "j 영상의 좌표 → i 영상의 좌표" 호모그래피를 구한다.

    문제: ②를 통과한 짝 중에도 틀린 짝(outlier)이 섞여 있다. 그대로 평균 내면 H가 망가진다.

    RANSAC (틀린 짝을 걸러내는 방법):
        1. 짝 중 4개를 무작위로 뽑는다. (H를 정하는 데 필요한 최소 개수가 4쌍)
        2. 그 4개로 H를 계산한다.
        3. 나머지 모든 짝에 이 H를 적용해 보고, 오차가 3픽셀 이내인 짝(inlier)이 몇 개인지 센다.
        4. 이걸 여러 번 반복해서 inlier가 가장 많았던 H를 고른다.
        5. 마지막으로 그 inlier들만 가지고 H를 다시 정밀하게 계산한다.
        → 틀린 짝이 절반 가까이 섞여 있어도 올바른 H를 찾아낸다.

    시차가 있는 장면에서는: 가장 많은 짝이 지지하는 평면(보통 배경)에 맞는 H가 뽑히고,
        그 평면에서 튀어나온 물체 위의 짝은 "맞는 짝인데도" outlier로 분류된다.
        이 짝들은 버리지 않고 ④-3 국소 워핑에서 다시 쓴다.

    반환: (H [3x3], inlier 여부 배열 [N] (True/False))  — 실패하면 (None, None)
    """
    if len(points_i) < 4:
        return None, None
    H, mask = cv2.findHomography(points_j, points_i, cv2.RANSAC, RANSAC_THRESHOLD)
    if H is None:
        return None, None
    return H, mask.ravel().astype(bool)


def apply_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """점들 [N, 2]에 호모그래피를 적용한다. (맨 위 설명의 "곱하고 w로 나누기"를 해 주는 함수)"""
    # float64(배정밀도)로 계산한다. ④-2 최적화가 "숫자를 아주 조금 바꿨을 때 오차가 얼마나 변하나"를
    # 재는데, float32는 정밀도가 낮아 그 미세한 변화가 묻혀 버린다.
    points = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, np.asarray(H, np.float64)).reshape(-1, 2)


def match_pair(features_i, features_j, method: str = "sift"):
    """카메라 쌍 하나에 대해 ②(짝짓기)와 ③(호모그래피)을 수행하고 결과를 한 묶음으로 돌려준다.

    반환 (실패하면 None):
        H            : j 좌표 → i 좌표 호모그래피
        matches      : ②를 통과한 짝의 수
        inliers      : 그중 ③에서 H와 맞는다고 인정된 짝의 수
        error        : inlier들의 평균 어긋남 (픽셀) — "재투영 오차"
        points_i/j   : inlier 짝의 좌표 (⑤ 밝기 보정, 디버그 그림에 사용)
        all_*        : ②를 통과한 "모든" 짝의 특징점 번호와 좌표 (④-3 국소 워핑에 사용)
    """
    points_i_all, desc_i = features_i
    points_j_all, desc_j = features_j
    matches = match_features(desc_i, desc_j, method)
    if len(matches) < 4:
        return None
    index_i = np.array([a for a, _ in matches])
    index_j = np.array([b for _, b in matches])
    points_i, points_j = points_i_all[index_i], points_j_all[index_j]

    H, inlier = estimate_homography(points_i, points_j)
    if H is None or inlier.sum() < MIN_INLIERS:
        return None
    error = float(np.linalg.norm(apply_homography(H, points_j[inlier]) - points_i[inlier], axis=1).mean())
    return {"H": H, "matches": len(matches), "inliers": int(inlier.sum()), "error": error,
            "points_i": points_i[inlier], "points_j": points_j[inlier],
            "all_index_i": index_i, "all_index_j": index_j,
            "all_points_i": points_i, "all_points_j": points_j}


# ───────────── ④ 전체 정렬 ─────────────

def chain_to_center(pair_results: dict) -> list[np.ndarray]:
    """쌍별 호모그래피를 이어 붙여, 모든 카메라를 "가운데 카메라 좌표계"로 보내는 H를 만든다.

    ③에서 얻은 건 "이웃끼리"의 관계뿐이다 (예: 0→1, 1→4).
    구석 카메라(0번)를 가운데(4번)에 맞추려면 관계를 이어 붙여야 한다:

        H(0→4) = H(1→4) · H(0→1)        ← 행렬 곱은 오른쪽부터 적용된다: 먼저 0→1, 그다음 1→4

    0번에서 4번으로 가는 길은 여러 개다 (0→1→4 또는 0→3→4). 어느 길로 갈까?
    → inlier가 많은(= 더 믿을 만한) 연결부터 골라 쓴다. 구체적으로:
        1. 가운데 카메라만 "연결됨" 상태로 시작한다.
        2. "연결된 카메라 ↔ 아직 안 된 카메라" 사이의 쌍 중 inlier가 가장 많은 쌍을 고른다.
        3. 그 쌍으로 새 카메라를 연결하고, 2번으로 돌아간다. 9대가 다 연결되면 끝.
       (그래프 이론에서 말하는 "최대 신장 트리"를 만드는 것과 같다.)

    왜 가운데가 기준인가? 어떤 카메라든 최대 2번만 이어 붙이면 닿기 때문.
    이어 붙일 때마다 오차가 조금씩 쌓이므로 단계 수가 적을수록 좋다.

    반환: 길이 9의 리스트. [k]번째 = "카메라 k 좌표 → 가운데 카메라 좌표" 호모그래피
    """
    H_to_center = {CENTER: np.eye(3)}   # 가운데 카메라는 자기 자신이므로 단위행렬(변환 없음)

    while len(H_to_center) < NUM_CAMS:
        best = None   # (inlier 수, 새로 연결할 카메라 번호, 그 카메라의 H)
        for (i, j), result in pair_results.items():
            H_j_to_i, n = result["H"], result["inliers"]
            if i in H_to_center and j not in H_to_center:
                # i는 이미 연결됨. j를 연결: (j→i) 다음에 (i→가운데)
                candidate = (n, j, H_to_center[i] @ H_j_to_i)
            elif j in H_to_center and i not in H_to_center:
                # j는 이미 연결됨. i를 연결: (i→j)는 (j→i)의 역행렬. 그다음 (j→가운데)
                candidate = (n, i, H_to_center[j] @ np.linalg.inv(H_j_to_i))
            else:
                continue   # 둘 다 연결됐거나 둘 다 안 된 쌍은 지금 쓸 수 없다
            if best is None or candidate[0] > best[0]:
                best = candidate

        if best is None:
            unlinked = [k for k in range(NUM_CAMS) if k not in H_to_center]
            raise SystemExit(f"카메라 {unlinked} 를 다른 카메라와 연결하지 못했습니다. "
                             f"겹치는 영역이 너무 좁거나(촬영 거리가 너무 가까움), 장면에 무늬가 부족하거나, "
                             f"파일 이름의 행·열이 실제 카메라 위치와 다를 수 있습니다.")
        _, cam, H = best
        H_to_center[cam] = H / H[2, 2]   # 관례상 오른쪽 아래 값이 1이 되도록 정규화 (의미는 동일)

    return [H_to_center[k] for k in range(NUM_CAMS)]


# ───────────── ④-2 전체 동시 최적화 ─────────────

def joint_residuals(homographies: list[np.ndarray], pair_results: dict) -> np.ndarray:
    """모든 쌍의 모든 짝에 대해 "가운데 좌표계로 옮겼을 때 두 점이 얼마나 떨어져 있는가"를 모은다.

    짝 (p_i, p_j)는 같은 지점을 찍은 것이므로, 정렬이 완벽하다면
        H_i · p_i  =  H_j · p_j       (둘 다 가운데 좌표계의 같은 위치로 가야 한다)
    그 차이(x 방향, y 방향)를 전부 한 줄로 이어 붙여 돌려준다. 전부 0에 가까울수록 좋다.
    """
    parts = []
    for (i, j), result in pair_results.items():
        moved_i = apply_homography(homographies[i], result["points_i"])
        moved_j = apply_homography(homographies[j], result["points_j"])
        parts.append((moved_i - moved_j).ravel())
    return np.concatenate(parts)


def refine_jointly(homographies: list[np.ndarray], pair_results: dict, verbose: bool = True) -> list[np.ndarray]:
    """④에서 이어 붙여 만든 H들을 "12쌍 전부를 동시에 만족하도록" 다듬는다.
    (스티칭 논문에서 번들 조정(bundle adjustment)이라 부르는 단계의 단순한 형태)

    왜 필요한가 — ④까지만 하면 생기는 문제:
      (1) 좁은 띠에서 구한 H는 띠 밖에서 부정확하다.
          이웃과 겹치는 영역은 영상의 일부(띠)뿐이다. 그 띠 안의 점들만으로 구한 H는
          띠 안에서는 0.3px 수준으로 잘 맞지만, 띠에서 멀어질수록 오차가 지렛대처럼 커진다.
          (자의 한쪽 끝만 잡고 방향을 맞추면 반대쪽 끝이 크게 흔들리는 것과 같다.)
      (2) ④는 9대를 잇는 데 필요한 8쌍만 쓰고 나머지 4쌍은 버린다.
          예를 들어 5번이 8번을 통해 연결됐다면 4-5, 2-5 쌍은 한 번도 고려되지 않았으므로
          그 경계에서 (1)의 오차가 그대로 드러난다. 이어 붙인 단계가 많을수록 더 쌓인다.
      실제로 이 단계 없이 돌리면 바깥쪽 카메라가 수십 픽셀 어긋나 글자가 이중으로 보이는 일이 생긴다.

    해결 아이디어:
      카메라 한 대는 보통 2~4개의 이웃과 "서로 다른 방향의 띠"로 겹친다 (5번이라면 위·왼쪽·아래).
      이 띠들을 한꺼번에 맞추면 영상의 여러 가장자리가 동시에 붙들리므로 H가 훨씬 단단히 정해진다.

    방법:
      미지수 : 가운데를 뺀 8대의 H. H는 전체에 같은 수를 곱해도 같은 변환이라 9칸 중 마지막 칸을 1로
               고정하면 카메라당 숫자 8개, 총 64개다. (가운데 카메라는 기준이므로 단위행렬로 고정)
      목표   : joint_residuals()가 돌려주는 차이들의 제곱합을 최소로 만드는 64개 숫자 찾기
      시작점 : ④의 결과 (이미 대략 맞으므로 조금만 움직이면 된다)
      도구   : scipy의 least_squares — "숫자들을 조금씩 바꿔 보며 오차가 줄어드는 방향으로 반복 이동"
               하는 범용 최적화 함수. loss="huber"는 혹시 남아 있는 틀린 짝이 결과를 끌고 가지 못하게
               큰 오차의 영향력을 줄이는 옵션이다.
    """
    from scipy.optimize import least_squares

    others = [k for k in range(NUM_CAMS) if k != CENTER]   # 최적화할 카메라들 (가운데 제외)

    def unpack(params: np.ndarray) -> list[np.ndarray]:
        """숫자 64개짜리 한 줄 → 3x3 행렬 9개 (least_squares는 미지수를 한 줄로만 다루기 때문)"""
        result = [np.eye(3) for _ in range(NUM_CAMS)]
        for n, k in enumerate(others):
            result[k] = np.append(params[n * 8:(n + 1) * 8], 1.0).reshape(3, 3)   # 9번째 칸은 1로 고정
        return result

    start = np.concatenate([(homographies[k] / homographies[k][2, 2]).ravel()[:8] for k in others])

    before = joint_residuals(homographies, pair_results)
    solution = least_squares(lambda p: joint_residuals(unpack(p), pair_results), start,
                             loss="huber", f_scale=2.0,
                             x_scale="jac")   # 64개 숫자의 크기가 제각각(이동은 수백, 원근 항은 0.00001)이라 자동 보정
    refined = unpack(solution.x)
    after = joint_residuals(refined, pair_results)

    # RMS = 차이들의 "평균적인 크기". 12쌍 전체를 통틀어 짝끼리 몇 픽셀 떨어져 있는지를 뜻한다.
    if verbose:
        print(f"   전체 정렬 오차(RMS): {np.sqrt((before ** 2).mean()):.2f}px → {np.sqrt((after ** 2).mean()):.2f}px")
    return refined


# ───────────── ④-3 시차 분석, ④-4 국소 워핑 (APAP) ─────────────

def max_parallax(width: int) -> int:
    """다룰 수 있는 최대 시차(픽셀). 영상이 클수록 같은 물체도 더 많은 픽셀만큼 밀리므로 가로 길이에 비례시킨다."""
    return int(round(MAX_PARALLAX * width))


def camera_roi(H: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """카메라 영상이 가운데 좌표계에서 차지하는 직사각형 (x0, y0, 너비, 높이).

    영상의 네 모서리를 H로 옮겨서 그걸 감싸는 직사각형을 구하고,
    시차 보정(apap, sweep)으로 내용이 조금 더 밀려날 수 있으므로 사방으로 max_parallax() 픽셀의 여유를 둔다.
    ④-4와 ⑥이 반드시 같은 직사각형을 써야 하므로 함수 하나로 묶어 두었다.
    """
    corners = apply_homography(H, np.float32([[0, 0], [width, 0], [width, height], [0, height]]))
    pad = max_parallax(width)
    x0, y0 = np.floor(corners.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + pad
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def build_tracks(homographies: list[np.ndarray], pair_results: dict, width: int, height: int):
    """④-3: 같은 지점을 찍은 특징점들을 카메라를 넘나들며 한 묶음(track)으로 모으고,
    카메라별 "기준선 벡터"와 묶음별 "목표 위치"를 구한다.

    (1) 묶기
        쌍별 짝은 "0번의 a점 = 1번의 b점", "1번의 b점 = 2번의 c점"처럼 둘씩만 알려 준다.
        b점이 공통이므로 a, b, c는 모두 같은 지점이다 → 한 묶음 {0:a, 1:b, 2:c}.
        이렇게 고리를 따라가며 묶는 일을 union-find(서로소 집합)라는 자료구조로 한다.

    (2) 시차의 규칙
        호모그래피로 가운데 좌표계에 옮겼을 때 각 카메라가 주장하는 위치 p_k 는, 그 점이 기준 평면 위에
        있으면 모두 같고, 평면에서 튀어나와 있으면 카메라마다 다르다 (시차).
        카메라들이 나란히 놓인 배열에서는 그 어긋남이 규칙적이다:

            p_k  =  t  −  κ · b_k

            t   : 가운데 카메라에서 본 위치 (구하려는 목표 위치)
            b_k : 카메라 k가 가운데 카메라에서 떨어져 있는 방향과 거리 ("기준선 벡터")
                  오른쪽 카메라는 (+, 0), 아래쪽 카메라는 (0, +) 방향이고 가운데 카메라는 (0, 0)이다.
            κ   : 그 점이 평면에서 얼마나 튀어나왔는지를 나타내는 숫자 하나 (평면 위면 0)

        즉 "가까운 물체일수록, 그리고 카메라가 가운데에서 멀수록 더 많이 밀려 보인다"는 뜻이다.

    (3) 기준선 벡터 b_k 구하기
        처음 어림: "카메라 k의 영상 한가운데가 가운데 좌표계에서 얼마나 옮겨지는가".
        → 리그가 규칙적인 격자라는 점을 써서 9대의 값을 고르게 다듬고 (ps.grid_baselines)
        → 튀어나온 물체 위의 특징점들이 실제로 밀린 방향에 맞게 한 번 더 다듬는다 (ps.refine_baselines)

    (4) 묶음마다 t 와 κ 구하기 (ps.solve_tracks)
        묶음 하나당 미지수는 t(2개)와 κ(1개) 총 3개이고, 카메라 한 대가 식 2개(x, y)를 주므로
        두 대 이상이 본 점이면 최소제곱법으로 풀 수 있다.
        이렇게 하면 묶음에 어떤 카메라들이 들어 있든 목표 위치가 "가운데 카메라 시점"으로 통일된다.
        (단순히 묶음 안의 평균을 목표로 삼으면, 같은 물체 위의 점인데도 묶음마다 목표가 달라져서
         카메라들이 서로 다른 곳으로 휘고 이중상이 남는다. 처음에 그렇게 했다가 고친 부분이다.)

    (5) 틀린 짝 걸러내기
        시차는 반드시 b_k 방향으로만 생긴다. 그 방향과 어긋나게 벗어난 짝은 위 식에 맞지 않으므로
        (식과의 차이가 APAP_EPIPOLAR_TOL 픽셀을 넘으면) 틀린 짝으로 보고 버린다.

    반환: (묶음 목록 [{"target": t, "members": {카메라 번호: p_k}, "parallax": κ}, ...],  기준선 벡터 [9, 2])
    """
    # (1) union-find
    parent: dict = {}

    def find(node):
        """node가 속한 묶음의 대표를 찾는다."""
        while parent[node] != node:
            parent[node] = parent[parent[node]]   # 찾는 김에 길을 줄여 둔다 (다음에 빨리 찾도록)
            node = parent[node]
        return node

    position = {}   # (카메라 번호, 특징점 번호) → 가운데 좌표계에서의 위치
    limit = max_parallax(width)
    for (i, j), result in pair_results.items():
        moved_i = apply_homography(homographies[i], result["all_points_i"])
        moved_j = apply_homography(homographies[j], result["all_points_j"])
        # 호모그래피 예측과 너무 동떨어진 짝은 시차가 아니라 그냥 틀린 짝일 가능성이 높다 → 제외
        plausible = np.linalg.norm(moved_i - moved_j, axis=1) < limit
        for a, b, pos_a, pos_b in zip(result["all_index_i"][plausible], result["all_index_j"][plausible],
                                      moved_i[plausible], moved_j[plausible]):
            node_a, node_b = (i, int(a)), (j, int(b))
            position[node_a], position[node_b] = pos_a, pos_b
            parent.setdefault(node_a, node_a)
            parent.setdefault(node_b, node_b)
            parent[find(node_a)] = find(node_b)   # 두 묶음을 하나로 합친다

    groups = defaultdict(list)
    for node in position:
        groups[find(node)].append(node)

    # 계산을 한꺼번에 하려고 "관측" 단위의 배열로 풀어 놓는다: 관측 하나 = (묶음 번호, 카메라 번호, 위치)
    members_list, track_id, cam_id, points = [], [], [], []
    for nodes in groups.values():
        cams = [cam for cam, _ in nodes]
        if len(set(cams)) < len(cams):
            continue   # 한 카메라의 서로 다른 두 점이 "같은 지점"으로 묶였다 = 어딘가 틀린 짝이 끼었다 → 버림
        for cam, idx in nodes:
            track_id.append(len(members_list))
            cam_id.append(cam)
            points.append(position[(cam, idx)])
        members_list.append({cam: position[(cam, idx)] for cam, idx in nodes})

    # (3) 기준선 벡터
    image_center = np.array([[width / 2, height / 2]])
    rough = np.array([apply_homography(H, image_center)[0] - image_center[0] for H in homographies])
    baselines = ps.grid_baselines(rough, GRID_ROWS, GRID_COLS)
    if not members_list:
        return [], baselines
    track_id, cam_id, points = np.array(track_id), np.array(cam_id), np.array(points, np.float64)
    baselines = ps.refine_baselines(track_id, cam_id, points, baselines, CENTER, APAP_EPIPOLAR_TOL)

    # (4)(5) 묶음마다 t, κ 를 구하고 식에 잘 맞는 묶음만 남긴다
    target, kappa, worst = ps.solve_tracks(track_id, cam_id, points, baselines, len(members_list))
    tracks = [{"target": target[n], "members": members_list[n], "parallax": float(kappa[n])}
              for n in range(len(members_list)) if worst[n] <= APAP_EPIPOLAR_TOL]
    return tracks, baselines


def parallax_range(tracks: list[dict], baselines: np.ndarray) -> tuple[float, float]:
    """특징점 묶음들의 κ 분포로부터 "이 장면에서 κ가 대략 어느 범위에 있는지"를 어림한다.

    ⑥-2(우리 방식)에서 κ 후보를 이 범위 안에서만 시험한다. 범위가 좁을수록 빠르고 엉뚱한 값에 속을 일도 적다.
    특징점이 안 잡힌 물체가 더 튀어나와 있을 수도 있으므로 양쪽으로 여유를 둔다.
    """
    kappas = np.array([t["parallax"] for t in tracks]) if tracks else np.zeros(1)
    low, high = np.percentile(kappas, [0.5, 99.5])     # 양 끝 0.5%는 튀는 값일 수 있어 버린다
    low, high = min(float(low), 0.0), max(float(high), 0.0)
    reach = float(np.linalg.norm(baselines, axis=1).max())
    margin = 0.15 * (high - low) + 4.0 / reach         # 범위의 15% + (가장 먼 카메라 기준) 4픽셀
    return low - margin, high + margin


def moving_dlt(source: np.ndarray, target: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """APAP의 핵심 계산 "Moving DLT": 격자점마다 그 주변에 맞는 호모그래피를 따로 구한다.

    보통의 호모그래피 추정(DLT)은 모든 짝을 똑같이 취급해서 H를 하나 구한다.
        짝 하나 (x, y) → (u, v) 는 H의 9개 숫자 h에 대한 식 2줄이 된다:
            [0 0 0  −x −y −1   v·x  v·y  v] · h = 0
            [x y 1   0  0  0  −u·x −u·y −u] · h = 0
        모든 짝의 식을 쌓은 행렬을 A라 하면 "A·h 가 최대한 0에 가까운 h"가 답이다.
        (수학적으로는 AᵀA 의 가장 작은 고유값에 해당하는 고유벡터)

    Moving DLT는 격자점 x* 마다 짝들에 가중치를 다르게 준다:
            w_i = max( exp(−‖x* − x_i‖² / σ²),  γ )
        x*에 가까운 짝은 가중치가 1에 가깝고, 먼 짝은 γ(작은 값)가 된다.
        → 격자점마다 "자기 주변 짝들에 특히 잘 맞는" 호모그래피가 나온다.
        → 짝이 없는 곳은 모든 짝이 똑같이 γ를 받으므로 그냥 전체 호모그래피와 같아진다.
        이웃한 격자점끼리는 가중치가 조금씩만 다르므로 변환도 부드럽게 이어진다.

    source, target : 짝 [N, 2] → [N, 2]
    nodes          : 격자점 [M, 2] (source와 같은 좌표계)
    반환           : 각 격자점이 "자기 호모그래피로" 옮겨진 위치 [M, 2]
    """
    def normalize(points):
        """좌표를 평균 0, 평균 거리 √2로 바꾼다. 좌표값이 수천 단위면 계산이 불안정해지기 때문."""
        mean = points.mean(axis=0)
        scale = np.sqrt(2) / (np.linalg.norm(points - mean, axis=1).mean() + 1e-12)
        T = np.array([[scale, 0, -scale * mean[0]], [0, scale, -scale * mean[1]], [0, 0, 1]])
        return (points - mean) * scale, T

    src, T_src = normalize(np.asarray(source, np.float64))
    dst, T_dst = normalize(np.asarray(target, np.float64))
    x, y, u, v = src[:, 0], src[:, 1], dst[:, 0], dst[:, 1]
    zero, one = np.zeros_like(x), np.ones_like(x)

    # 짝마다 식 2줄 (위 설명의 두 줄)
    row1 = np.stack([zero, zero, zero, -x, -y, -one, v * x, v * y, v], axis=1)   # [N, 9]
    row2 = np.stack([x, y, one, zero, zero, zero, -u * x, -u * y, -u], axis=1)   # [N, 9]
    # 짝 하나가 AᵀA 에 기여하는 9x9 조각. 격자점마다 가중치만 바꿔 더하면 되도록 미리 계산해 둔다.
    pieces = (row1[:, :, None] * row1[:, None, :] + row2[:, :, None] * row2[:, None, :]).reshape(len(x), 81)

    # 격자점마다 모든 짝까지의 거리 → 가중치
    dist2 = ((nodes[:, None, :] - np.asarray(source, np.float64)[None, :, :]) ** 2).sum(axis=2)   # [M, N]
    weight2 = np.maximum(np.exp(-dist2 / APAP_SIGMA ** 2), APAP_GAMMA) ** 2

    # 격자점마다의 (가중치가 반영된) AᵀA 와 그 가장 작은 고유값의 고유벡터 = 그 격자점의 호모그래피
    AtA = (weight2 @ pieces).reshape(-1, 9, 9)        # [M, 9, 9]
    _, vectors = np.linalg.eigh(AtA)                  # 고유값이 작은 순서로 정렬되어 나온다
    H_local = vectors[:, :, 0].reshape(-1, 3, 3)      # [M, 3, 3]
    H_local = np.linalg.inv(T_dst) @ H_local @ T_src  # 정규화했던 좌표를 원래대로

    # 각 격자점을 자기 호모그래피로 옮긴다
    nodes_h = np.column_stack([nodes, np.ones(len(nodes))])     # (x, y) → (x, y, 1)
    moved = np.einsum("mij,mj->mi", H_local, nodes_h)
    return moved[:, :2] / moved[:, 2:3]


def compute_local_warps(homographies: list[np.ndarray], tracks: list[dict],
                        width: int, height: int, verbose: bool = True) -> list[dict]:
    """④-4: 카메라마다 "호모그래피로 옮긴 뒤 추가로 얼마나 더 휘어야 하는가"를 격자 위의 이동량으로 구한다.

    왜 필요한가:
        호모그래피는 평면 하나만 정확히 맞춘다. 그 평면에서 튀어나온 물체는 겹침 영역에서
        카메라마다 조금씩 다른 위치에 놓이고, 그대로 섞으면 이중상이 된다.
        APAP (As-Projective-As-Possible, Zaragoza 외 CVPR 2013)는 영상을 격자로 나누고 칸마다
        조금씩 다른 호모그래피를 써서, 전체적으로는 호모그래피처럼 보이되 국소적으로는 짝에 더 잘 맞게 한다.

    여기서의 구현 (카메라 9대에 맞게 구성):
        1. ④-3의 build_tracks()가 구한, 모든 카메라에 걸친 "같은 지점" 묶음과 그 목표 위치를 받는다.
           목표 위치는 "가운데 카메라에서 본 위치"이므로, 결과 파노라마는 가운데 카메라 한 대가
           넓게 찍은 것처럼 시점이 통일된다. (가운데 카메라 자신은 휘지 않는다.)
        2. 카메라 k에 대해 짝 (목표 위치 → 카메라 k가 호모그래피로 주장하는 위치)를 모은다.
           시차가 없는 점은 두 위치가 같고, 시차가 있는 점은 그만큼 다르다.
        3. 고정점(anchor)을 영상 전체에 드문드문 추가한다: (그 자리 → 그 자리).
           짝이 없는 영역(겹치지 않는 안쪽)이 엉뚱하게 휘지 않고 호모그래피 그대로 남게 하는 장치다.
        4. moving_dlt()로 격자점마다 국소 변환을 구해 "그 격자점이 얼마나 움직이는가"를 저장한다.

    방향에 주의: 저장하는 건 "최종 그림의 위치 q → 호모그래피만 썼을 때의 위치 q + d(q)"이다.
        ⑥에서 최종 그림의 픽셀 q를 채울 때 "원본 영상의 어디서 색을 가져올까?"를 계산해야 하므로
        이 방향(결과 → 원본)이 필요하다:   원본 좌표 = H⁻¹ · (q + d(q))

    반환: 카메라별 {"roi": (x0, y0, w, h), "grid": 격자점별 이동량 [ny, nx, 2]}
    """
    warps = []
    for k in range(NUM_CAMS):
        x0, y0, w, h = camera_roi(homographies[k], width, height)

        # 2. 이 카메라가 포함된 묶음에서 (목표 위치 → 이 카메라가 주장하는 위치)
        mine = [t for t in tracks if k in t["members"]]
        source = [t["target"] for t in mine]
        target = [t["members"][k] for t in mine]

        # 3. 고정점: ROI 전체에 고르게
        ax, ay = np.meshgrid(np.linspace(x0, x0 + w, APAP_ANCHORS[0]), np.linspace(y0, y0 + h, APAP_ANCHORS[1]))
        anchors = np.column_stack([ax.ravel(), ay.ravel()])
        source = np.vstack(source + [anchors]) if source else anchors
        target = np.vstack(target + [anchors]) if target else anchors

        # 4. 격자점 (ROI의 왼쪽 위 끝부터 오른쪽 아래 끝까지 고르게)
        nx, ny = int(np.ceil(w / APAP_CELL)) + 1, int(np.ceil(h / APAP_CELL)) + 1
        gx, gy = np.meshgrid(np.linspace(x0, x0 + w, nx), np.linspace(y0, y0 + h, ny))
        nodes = np.column_stack([gx.ravel(), gy.ravel()])
        moved = moving_dlt(source, target, nodes)
        grid = (moved - nodes).reshape(ny, nx, 2)

        warps.append({"roi": [x0, y0, w, h], "grid": grid})
        if verbose:
            shift = np.linalg.norm(grid, axis=2)
            print(f"   카메라 {k}: 참고한 지점 {len(mine):5d}개, 격자 {nx}x{ny}, "
                  f"휘는 양 평균 {shift.mean():.2f}px / 최대 {shift.max():.1f}px")
    return warps


# ───────────── ⑤ 밝기/색 보정 ─────────────

def vignette_profile(width: int, height: int, coeffs) -> np.ndarray:
    """비네팅 지도를 만든다: 영상의 각 픽셀이 중심에 비해 몇 배로 어둡게 찍히는가 (중심 1, 가장자리로 갈수록 작아진다).

        V(ρ) = exp( a·ρ² + b·ρ⁴ )        ρ = 중심에서의 거리 ÷ 모서리까지의 거리  (중심 0, 모서리 1)

    렌즈의 밝기 감쇠는 중심에서의 거리에만 좌우되고 매끄럽게 변하므로, ρ²과 ρ⁴ 두 항이면 충분히 표현된다.
    exp 꼴로 쓰는 이유는 로그를 취하면 a, b에 대한 1차식이 되어 최소제곱법으로 바로 풀리기 때문이다.
    """
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    rho2 = ((xs - width / 2) ** 2 + (ys - height / 2) ** 2) / ((width / 2) ** 2 + (height / 2) ** 2)
    return np.exp(coeffs[0] * rho2 + coeffs[1] * rho2 * rho2).astype(np.float32)


def estimate_gains(images: list[np.ndarray], pair_results: dict):
    """카메라마다 곱해 줄 밝기 배율(gain)과, 9대 공통의 비네팅(가장자리 어두워짐)을 구한다.

    원리: 겹치는 영역에서는 두 카메라가 "같은 것"을 찍었으므로 보정 후의 밝기가 같아야 한다.
          카메라 k가 찍은 밝기 I 는 실제 밝기에 두 가지가 곱해진 것이다:
              I  =  실제 밝기 × V(ρ) ÷ g_k
                    V(ρ) : 비네팅. 영상 안의 위치(중심에서의 거리 ρ)에 따라 정해진다. 9대가 같은 렌즈이므로 공통.
                    g_k  : 이 카메라에 곱해 줘야 할 배율 (카메라마다 노출·조리개가 조금씩 달라서 생기는 차이)
          같은 지점을 카메라 i는 ρ_i 위치에서, 카메라 j는 ρ_j 위치에서 찍었다면

              log I_i − log I_j  =  (log g_j − log g_i)  +  a·(ρ_i² − ρ_j²)  +  b·(ρ_i⁴ − ρ_j⁴)

          구할 값은 log g_0 … log g_8 과 a, b 로 모두 11개이고, 식은 같은 지점 하나당 하나씩(수천 개) 나온다.
          → 최소제곱법으로 푼다.

    왜 비네팅을 구할 수 있나: 이웃 카메라는 같은 지점을 "한쪽은 가장자리로, 다른 쪽은 안쪽으로" 찍는다.
          그 밝기 차이가 ρ에 따라 규칙적으로 변하는 것을 보고 감쇠 곡선을 알아내는 것이다.
          (9대의 제원이 같다는 리그의 조건을 이용한 것이다. 카메라마다 렌즈가 다르면 이 방법은 맞지 않는다.)

    함정: g가 전부 2배가 되어도 위 식은 그대로 성립한다. 즉 "전체 밝기 수준"은 정해지지 않는다.
          그래서 "가능하면 g는 1 근처에 있어라"라는 약한 조건을 식에 추가한다.

    밝기는 어디서 재나: ③에서 얻은 inlier 점들의 위치. 그 점들은 두 영상에서 같은 지점임이 확인된 곳이다.
          한 픽셀만 보면 노이즈에 흔들리니 주변 31x31 픽셀의 평균을 쓴다.

    순서: (1) 세 채널을 평균한 "밝기"로 비네팅 a, b 를 구하고
          (2) 비네팅을 나눠 없앤 값으로 채널별(B, G, R) 배율을 구한다 → 카메라별 색 차이까지 맞춘다.

    ※ 캘리브레이션 때 한 번 구한 값을 계속 쓴다. 카메라 노출을 수동으로 고정했을 때 맞는 방식이다.

    반환: (gains [9, 3] — 카메라별 (B, G, R) 배율,  vignette [2] — (a, b))
    """
    height, width = images[0].shape[:2]
    # 영상마다 "주변 평균 밝기" 영상을 미리 만들어 둔다 (blur = 주변 픽셀 평균)
    blurred = [cv2.blur(img, (GAIN_PATCH, GAIN_PATCH)).astype(np.float32) for img in images]

    def sample(cam: int, points: np.ndarray):
        """카메라 cam 영상에서 주어진 점들의 (평균 색 [N, 3], ρ² [N])"""
        xs = np.clip(np.round(points[:, 0]).astype(int), 0, width - 1)
        ys = np.clip(np.round(points[:, 1]).astype(int), 0, height - 1)
        rho2 = ((xs - width / 2) ** 2 + (ys - height / 2) ** 2) / ((width / 2) ** 2 + (height / 2) ** 2)
        return blurred[cam][ys, xs], rho2

    samples = {pair: sample(pair[0], r["points_i"]) + sample(pair[1], r["points_j"]) for pair, r in pair_results.items()}

    # (1) 비네팅: 미지수 순서 = [log g_0 … log g_8, a, b]
    rows, targets = [], []
    for (i, j), (color_i, rho_i, color_j, rho_j) in samples.items():
        light_i, light_j = color_i.mean(axis=1), color_j.mean(axis=1)
        ok = (light_i > 10) & (light_i < 245) & (light_j > 10) & (light_j < 245)   # 너무 어둡거나 하얗게 날아간 점은 제외
        A = np.zeros((int(ok.sum()), NUM_CAMS + 2))
        A[:, i], A[:, j] = -1, 1                               # (log g_j − log g_i)
        A[:, NUM_CAMS] = rho_i[ok] - rho_j[ok]                 # a 에 곱해지는 값 (ρ² 의 차이)
        A[:, NUM_CAMS + 1] = rho_i[ok] ** 2 - rho_j[ok] ** 2   # b 에 곱해지는 값 (ρ⁴ 의 차이)
        rows.append(A)
        targets.append(np.log(light_i[ok]) - np.log(light_j[ok]))
    prior = np.hstack([np.eye(NUM_CAMS), np.zeros((NUM_CAMS, 2))])    # 식: log g_k = 0  (g는 1 근처)
    A, b = np.vstack(rows + [prior]), np.concatenate(targets + [np.zeros(NUM_CAMS)])
    solution, *_ = np.linalg.lstsq(A, b, rcond=None)
    # 튀는 점(시차 때문에 서로 다른 것을 본 점, 반사 등)을 빼고 한 번 더 푼다
    error = np.abs(A @ solution - b)
    keep = error < 3 * np.median(error) + 1e-6
    keep[-NUM_CAMS:] = True
    solution, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
    vignette = solution[NUM_CAMS:]
    # 모서리 밝기가 중심의 30% 미만이거나 120% 초과로 나오면 추정이 틀린 것으로 보고 보정하지 않는다
    if not 0.3 < np.exp(vignette.sum()) < 1.2:
        vignette = np.zeros(2)

    def falloff(rho2):
        return np.exp(vignette[0] * rho2 + vignette[1] * rho2 * rho2)

    # (2) 채널별 배율: 비네팅을 나눠 없앤 밝기로, 이웃 쌍마다 "g_i·m_ij = g_j·m_ji" 식을 하나씩 세운다
    PRIOR_WEIGHT = 0.1   # "g는 1 근처" 조건의 세기. 작게 둬서 쌍 사이의 일치가 우선되게 한다
    gains = np.ones((NUM_CAMS, 3), np.float32)
    for ch in range(3):   # B, G, R 각각 독립적으로 푼다
        rows, targets = [], []
        for (i, j), (color_i, rho_i, color_j, rho_j) in samples.items():
            m_ij = (color_i[:, ch] / falloff(rho_i)).mean()   # 카메라 i가 본 겹침 영역의 평균 밝기 (비네팅 제거 후)
            m_ji = (color_j[:, ch] / falloff(rho_j)).mean()
            scale = (m_ij + m_ji) / 2 + 1e-6   # 밝은 쌍이 식을 지배하지 않도록 평균 밝기로 나눠 준다
            row = np.zeros(NUM_CAMS)
            row[i] = m_ij / scale
            row[j] = -m_ji / scale
            rows.append(row)      # 식:  g_i·m_ij − g_j·m_ji = 0
            targets.append(0.0)
        for k in range(NUM_CAMS):
            row = np.zeros(NUM_CAMS)
            row[k] = PRIOR_WEIGHT
            rows.append(row)      # 식:  g_k = 1   (약하게)
            targets.append(PRIOR_WEIGHT)
        solution, *_ = np.linalg.lstsq(np.array(rows), np.array(targets), rcond=None)
        gains[:, ch] = solution
    return gains, vignette


# ───────────── [1부] 전체 실행 ─────────────

def draw_matches(image_i, image_j, points_i, points_j, max_lines: int = 80) -> np.ndarray:
    """두 영상을 나란히 놓고 짝지어진 점끼리 선으로 잇는다. (결과물 2와 디버그 그림에 사용)

    캘리브레이션이 이상할 때 제일 먼저 볼 그림이다. 정상이라면 선들이 서로 거의 평행하다.
    제멋대로 엇갈리는 선이 많다면 짝이 틀린 것이다.
    """
    h = max(image_i.shape[0], image_j.shape[0])
    w_i = image_i.shape[1]
    canvas = np.zeros((h, w_i + image_j.shape[1], 3), np.uint8)
    canvas[:image_i.shape[0], :w_i] = image_i
    canvas[:image_j.shape[0], w_i:] = image_j
    thickness = max(1, w_i // 400)
    step = max(1, len(points_i) // max_lines)   # 선이 너무 많으면 안 보이므로 일부만 그린다
    rng = np.random.default_rng(0)              # 선마다 다른 색 (매번 같은 색이 나오게 시드 고정)
    for (xi, yi), (xj, yj) in zip(points_i[::step], points_j[::step]):
        # 선명한 색을 고르려고 HSV(색상, 채도, 밝기)에서 색상만 무작위로 뽑아 BGR로 바꾼다
        hsv = np.uint8([[[rng.integers(0, 180), 255, 255]]])
        color = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        a, b = (int(xi), int(yi)), (int(xj) + w_i, int(yj))
        cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)
        cv2.circle(canvas, a, thickness * 3, color, thickness, cv2.LINE_AA)
        cv2.circle(canvas, b, thickness * 3, color, thickness, cv2.LINE_AA)
    return canvas


def run_calibration(images: list[np.ndarray], feature: str = "sift",
                    debug_dir: str | None = None, verbose: bool = True):
    """[1부] 전체: 영상 9장으로 ①~⑤를 수행한다.

    반환: (calibration.json 에 저장할 내용, 쌍별 결과 — 그림 그릴 때 다시 쓰려고 같이 돌려준다)
    """
    say = print if verbose else (lambda *a, **k: None)
    height, width = images[0].shape[:2]
    if any(img.shape[:2] != (height, width) for img in images):
        raise SystemExit("카메라 영상의 해상도가 서로 다릅니다. 이 코드는 9대가 같은 해상도라고 가정합니다.")

    # ① 특징점 찾기 (카메라당 한 번)
    say(f"① 특징점 찾는 중... ({feature.upper()})")
    features = [detect_features(img, feature) for img in images]
    for k, (points, _) in enumerate(features):
        say(f"   카메라 {k}: 특징점 {len(points)}개")

    # ②③ 이웃 쌍마다 짝짓기 + 호모그래피
    say("②③ 이웃 쌍 맞추는 중...   (재투영 오차 = H를 적용했을 때 짝끼리 평균 몇 픽셀 어긋나는가)")
    pair_results = {}
    for i, j in neighbor_pairs():
        result = match_pair(features[i], features[j], feature)
        if result is None:
            say(f"   쌍 {i}-{j}: 실패 (맞는 짝이 {MIN_INLIERS}개 미만) → 이 쌍은 사용 안 함")
            continue
        pair_results[(i, j)] = result
        say(f"   쌍 {i}-{j}: 짝 {result['matches']:4d}개 → inlier {result['inliers']:4d}개, "
            f"재투영 오차 {result['error']:.2f}px")
        if debug_dir:
            save_image(Path(debug_dir) / f"matches_{i}_{j}.jpg",
                       draw_matches(images[i], images[j], result["points_i"], result["points_j"]))

    # ④ 전체 정렬
    say("④ 모든 카메라를 가운데 카메라 기준으로 정렬하는 중...")
    homographies = chain_to_center(pair_results)

    # ④-2 전체 동시 최적화
    say("④-2 모든 쌍을 동시에 맞추도록 다듬는 중...")
    homographies = refine_jointly(homographies, pair_results, verbose)

    # ④-3 시차 분석
    say("④-3 시차 분석 중...   (튀어나온 물체가 카메라마다 어느 방향으로 밀려 보이는지 = 기준선 벡터)")
    tracks, baselines = build_tracks(homographies, pair_results, width, height)
    kappa_range = parallax_range(tracks, baselines)
    reach = float(np.linalg.norm(baselines, axis=1).max())
    say(f"   여러 카메라에 걸친 같은 지점 묶음 {len(tracks)}개")
    for k in range(NUM_CAMS):
        say(f"   카메라 {k}: 기준선 벡터 ({baselines[k][0]:8.1f}, {baselines[k][1]:8.1f})")
    say(f"   이 장면의 시차 범위(가장 먼 카메라 기준): {kappa_range[0] * reach:.0f} ~ {kappa_range[1] * reach:.0f}px")

    # ④-4 국소 워핑
    say("④-4 국소 워핑(APAP) 계산 중...   (휘는 양이 0에 가까우면 시차가 거의 없는 장면이라는 뜻)")
    local_warps = compute_local_warps(homographies, tracks, width, height, verbose)

    # ⑤ 밝기/색 보정
    say("⑤ 밝기/색 보정 계수 계산 중...")
    gains, vignette = estimate_gains(images, pair_results)
    say(f"   비네팅: 영상 모서리의 밝기가 중심의 {np.exp(vignette.sum()) * 100:.0f}% (100%면 비네팅 없음)")
    for k in range(NUM_CAMS):
        b, g, r = gains[k]
        say(f"   카메라 {k}: gain  B {b:.3f}  G {g:.3f}  R {r:.3f}")

    calibration = {
        "version": CALIBRATION_VERSION,
        "grid": [GRID_ROWS, GRID_COLS],
        "image_size": [width, height],
        "feature": feature,
        "homographies": [H.tolist() for H in homographies],   # 카메라 k → 가운데 카메라
        "gains": gains.tolist(),                              # 카메라 k의 (B, G, R) 배율
        "vignette": vignette.tolist(),                        # 비네팅 계수 (a, b) — 9대 공통
        "baselines": np.round(baselines, 3).tolist(),         # 카메라 k의 기준선 벡터 b_k (우리 방식에서 사용)
        "parallax_range": list(kappa_range),                  # 이 장면의 κ 범위 어림 (우리 방식에서 사용)
        "local_warps": [{"roi": w["roi"], "grid": np.round(w["grid"], 3).tolist()} for w in local_warps],
        "pairs": [{"i": i, "j": j, "matches": r["matches"], "inliers": r["inliers"], "error": round(r["error"], 3)}
                  for (i, j), r in pair_results.items()],
    }
    return calibration, pair_results


def adapt_to_scene(calibration: dict, images: list[np.ndarray], feature: str = "sift", verbose: bool = True) -> dict:
    """이미 해 둔 리그 캘리브레이션을 "다른 장면"에 쓸 수 있게 맞춘다.

    왜 필요한가:
        호모그래피는 "기준 평면 하나"를 맞추는 변환이다. 물체가 놓인 장면으로 캘리브레이션을 하면,
        카메라 쌍마다 그 쌍의 겹침 영역에서 넓게 보이는 면(어떤 쌍은 벽, 어떤 쌍은 물체)에 맞춰져서
        9대의 기준 평면이 서로 어긋난다. 그러면 평평한 벽의 글자까지 겹쳐 보이고, 남은 어긋남이
        우리 방식의 탐색 범위를 넘어 버린다. (실제 카메라의 입체 세트에서 확인된 문제다.)

    해결: 캘리브레이션은 "무늬가 많은 평면만" 찍은 세트로 한 번 하고, 그 결과를 물체가 놓인 장면에 그대로 쓴다.
        리그가 고정이면 카메라끼리의 관계(호모그래피, 밝기 배율, 비네팅)는 장면이 바뀌어도 같다.
        장면에 따라 달라지는 것은 "튀어나온 물체가 어디에 얼마나 있는가"뿐이므로 그것만 새 영상에서 다시 구한다:
          - 특징점 묶음과 시차의 범위 (우리 방식이 탐색할 범위)
          - 기준선 벡터의 미세 조정 (튀어나온 물체가 있어야 정확히 잴 수 있다)
          - APAP의 국소 워핑

    반환: 새 장면용으로 고친 캘리브레이션 (원래 것은 바꾸지 않는다)
    """
    say = print if verbose else (lambda *a, **k: None)
    width, height = calibration["image_size"]
    homographies = [np.array(H) for H in calibration["homographies"]]

    say(f"새 장면의 특징점으로 시차만 다시 분석하는 중... (호모그래피·밝기 보정은 기존 캘리브레이션 그대로)")
    features = [detect_features(img, feature) for img in images]
    pair_results = {}
    for i, j in neighbor_pairs():
        result = match_pair(features[i], features[j], feature)
        if result is not None:
            pair_results[(i, j)] = result
    tracks, baselines = build_tracks(homographies, pair_results, width, height)
    kappa_range = parallax_range(tracks, baselines)
    reach = float(np.linalg.norm(baselines, axis=1).max())
    say(f"   같은 지점 묶음 {len(tracks)}개, 이 장면의 시차 범위(가장 먼 카메라 기준): "
        f"{kappa_range[0] * reach:.0f} ~ {kappa_range[1] * reach:.0f}px")
    local_warps = compute_local_warps(homographies, tracks, width, height, verbose=False)

    adapted = dict(calibration)
    adapted["baselines"] = np.round(baselines, 3).tolist()
    adapted["parallax_range"] = list(kappa_range)
    adapted["local_warps"] = [{"roi": w["roi"], "grid": np.round(w["grid"], 3).tolist()} for w in local_warps]
    return adapted


def calibrate(folder: str, out_path: str, debug_dir: str | None, feature: str):
    """명령줄용: 폴더에서 9장을 읽어 캘리브레이션하고 JSON으로 저장한다."""
    images = [read_first_frame(p) for p in find_camera_files(folder)]
    calibration, _ = run_calibration(images, feature, debug_dir)
    Path(out_path).write_text(json.dumps(calibration), encoding="utf-8")
    print(f"저장 완료: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  [2부] 스티칭
# ═══════════════════════════════════════════════════════════════════════════

# ───────────── ⑥ 배치 준비 ─────────────

def build_layout(calibration: dict, warp: str = "homography", use_gain: bool = True,
                 frames: list[np.ndarray] | None = None, verbose: bool = False) -> dict:
    """캘리브레이션 결과로부터 "프레임마다 반복해서 쓸 것들"을 미리 계산해 둔다.

    frames 는 warp="sweep"(우리 방식)일 때만 필요하다. 시차 지도는 "장면에 무엇이 어디에 놓여 있는가"에
    따라 달라지므로, 캘리브레이션 결과만으로는 만들 수 없고 실제 영상 9장을 봐야 하기 때문이다.

    (a) 캔버스 크기
        각 카메라 영상이 가운데 카메라 좌표계에서 차지하는 직사각형(ROI)을 구하고,
        9개의 ROI를 전부 감싸는 가장 작은 직사각형을 최종 그림(캔버스)으로 삼는다.

        가운데 카메라 좌표계에서는 왼쪽·위쪽 카메라들이 음수 좌표에 놓인다 (가운데 영상의 (0,0)보다 왼쪽 위).
        그림의 픽셀 좌표는 0부터 시작해야 하므로, 전체를 (-xmin, -ymin)만큼 밀어서 양수로 만든다.

    (b) 카메라별 ROI (Region Of Interest, 관심 영역)
        카메라 한 대는 캔버스의 일부만 차지한다.
        캔버스 전체 크기로 워핑하면 대부분이 빈 공간이라 시간과 메모리가 낭비되므로,
        그 카메라가 차지하는 직사각형(ROI)만큼만 워핑하고 캔버스의 해당 위치에 더한다.

            캔버스
            ┌──────────────────────┐
            │      (x, y)          │
            │        ┌───────┐     │   ← 카메라 k의 ROI. 워핑 결과는 이 크기로만 만든다.
            │        │ cam k │     │
            │        └───────┘     │
            └──────────────────────┘

    (c) 워핑 방법 (warp)
        "homography": H 하나로 변형한다. cv2.warpPerspective 가 알아서 해 준다.
        "apap"      : ④-4에서 구한 격자 이동량까지 반영한다. 행렬 하나로 표현되지 않으므로
                      "결과의 각 픽셀이 원본의 어느 좌표에서 색을 가져오는가"를 적은 지도(map)를
                      미리 만들어 두고, 프레임마다 cv2.remap 으로 그 지도대로 옮긴다.
        "sweep"     : ★우리 방식★ ⑥-2에서 픽셀마다 구한 κ(튀어나온 정도)만큼 되돌려 놓는다.
                      apap와 마찬가지로 지도를 만들어 두고 cv2.remap 으로 옮긴다.
                      추가로, 다른 물체에 가려서 그 카메라에서는 보이지 않는 픽셀을 찾아 가중치를 0으로 만든다.
                      (그 픽셀은 그곳이 실제로 보이는 다른 카메라가 맡는다.)

    (d) 블렌딩 가중치
        겹치는 영역에서 여러 카메라를 어떤 비율로 섞을지 정하는 값.
        "영상 가장자리에서 얼마나 떨어져 있는가"를 가중치로 쓴다: 한가운데 = 1, 가장자리 = 0.

            가중치 단면:    0 ─── 1 ─── 0
                           가장자리 중앙 가장자리

        겹치는 영역은 각 영상의 가장자리 쪽이므로, 한 카메라의 영역에서 다음 카메라의 영역으로
        넘어갈 때 비율이 100:0 → 50:50 → 0:100 으로 서서히 바뀐다. (이걸 feather 블렌딩이라 한다)

        이 가중치 지도를 영상과 똑같이 워핑해 두면 캔버스 위에서의 가중치가 된다.
        워핑했을 때 영상이 없는 곳은 자동으로 0이 되므로 "여기 영상이 있나?" 마스크 역할도 겸한다.
    """
    width, height = calibration["image_size"]
    homographies = [np.array(H) for H in calibration["homographies"]]
    gains = np.array(calibration["gains"], np.float32)
    if not use_gain:
        gains = np.ones_like(gains)

    # (a)(b) 카메라별 ROI와 그것들을 감싸는 캔버스
    rois = [camera_roi(H, width, height) for H in homographies]
    xmin = min(x for x, _, _, _ in rois)
    ymin = min(y for _, y, _, _ in rois)
    canvas_w = max(x + w for x, _, w, _ in rois) - xmin
    canvas_h = max(y + h for _, y, _, h in rois) - ymin

    # 호모그래피가 엉터리면 모서리가 수십만 픽셀 밖으로 튀어서 캔버스가 터무니없이 커진다.
    # 메모리를 다 잡아먹기 전에 여기서 멈춘다.
    if canvas_w * canvas_h > MAX_CANVAS_PIXELS:
        raise SystemExit(f"캔버스가 비정상적으로 큽니다 ({canvas_w}x{canvas_h}). 캘리브레이션을 다시 확인하세요.")

    # 비네팅을 펴는 지도: 원본 영상에 곱하면 가장자리가 중심과 같은 밝기가 된다 (중심 1, 가장자리 > 1)
    flat_src = 1.0 / vignette_profile(width, height, calibration.get("vignette", [0.0, 0.0]))

    # ⑥-2 (우리 방식) 시차 지도: 영상 9장을 직접 비교해서 픽셀마다 κ를 구한다
    parallax = None
    if warp == "sweep":
        if frames is None:
            raise SystemExit("warp='sweep' 은 영상 9장이 있어야 시차 지도를 만들 수 있습니다.")
        if "baselines" not in calibration:
            raise SystemExit("이 calibration.json 은 옛 형식입니다. 'python stitch.py calibrate <폴더>' 를 다시 실행하세요.")
        baselines = np.array(calibration["baselines"], np.float64)
        # 밝기 비교가 목적이므로 --no-gain 이어도 여기서는 항상 보정된 밝기로 비교한다
        parallax = ps.sweep_parallax(frames, homographies, baselines, np.array(calibration["gains"], np.float32),
                                     rois, (xmin, ymin), (canvas_w, canvas_h),
                                     calibration["parallax_range"], max_parallax(width), verbose, flat_src)

    # (d) 원본 영상 크기의 가중치 지도: 가장 가까운 가장자리까지의 거리
    dist_x = np.minimum(np.arange(width) + 1, width - np.arange(width))      # 좌우 가장자리까지 거리
    dist_y = np.minimum(np.arange(height) + 1, height - np.arange(height))   # 상하 가장자리까지 거리
    weight_src = np.minimum.outer(dist_y, dist_x).astype(np.float32)         # 둘 중 작은 값
    weight_src /= weight_src.max()                                            # 0~1 범위로

    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    cameras = []
    for k in range(NUM_CAMS):
        rx, ry, rw, rh = rois[k]
        cam = {"x": rx - xmin, "y": ry - ymin, "w": rw, "h": rh,   # 캔버스에서 ROI의 좌상단 위치와 크기
               "gain": gains[k],
               "outline": apply_homography(homographies[k], corners) - [xmin, ymin]}   # 디버그 그림용 테두리

        if warp == "homography":
            # "ROI의 좌상단이 (0,0)이 되도록" 이동시키는 행렬을 H 앞에 곱한다.
            # 순서: 먼저 H(카메라 → 가운데 좌표계), 그다음 이동(가운데 좌표계 → ROI 좌표)
            shift = np.array([[1, 0, -rx], [0, 1, -ry], [0, 0, 1]], np.float64)
            cam["H_roi"] = shift @ homographies[k]
            cam["map"] = None
        elif warp == "apap":
            cam["H_roi"] = None
            cam["map"] = build_local_map(homographies[k], calibration["local_warps"][k])
        elif warp == "sweep":
            cam["H_roi"] = None
            cam["map"], visible = ps.build_sweep_map(homographies[k], baselines[k], rois[k], (xmin, ymin), parallax, k)
        else:
            raise SystemExit(f"모르는 워핑 방식: {warp} (homography, apap, sweep)")

        cam["weight"] = warp_camera(weight_src, cam)   # (d) 영상과 똑같이 워핑한 가중치
        # 비네팅을 펴는 지도도 영상과 똑같이 워핑해 둔다 (--no-gain 이면 보정하지 않으므로 전부 1)
        cam["flat"] = warp_camera(flat_src, cam, cv2.BORDER_REPLICATE) if use_gain else np.ones((rh, rw), np.float32)
        if warp == "sweep":
            # 가려진 픽셀은 가중치 0. 경계가 칼같이 끊기면 섞을 때 선이 보일 수 있어서,
            # "보이는 쪽"의 가장자리 몇 픽셀은 가중치를 서서히 줄인다 (가려진 쪽은 계속 0).
            soft = cv2.GaussianBlur(visible.astype(np.float32), (0, 0), 2.0) * visible
            cam["weight_unmasked"] = cam["weight"]
            cam["weight"] = cam["weight"] * soft
        cameras.append(cam)

    if warp == "sweep":
        # 가려짐 판정 때문에 "아무 카메라도 맡지 않는" 구멍이 생기면 안 된다.
        # (한 대만 보는 곳인데 그 한 대가 가려졌다고 판정된 경우. 실제로 어느 카메라에도 안 보이는 배경이거나
        #  판정이 틀린 경우다.) 그런 곳은 가려짐 판정을 무시하고 원래 가중치를 되돌린다.
        before = np.zeros((canvas_h, canvas_w), bool)
        after = np.zeros((canvas_h, canvas_w), bool)
        for cam in cameras:
            region = (slice(cam["y"], cam["y"] + cam["h"]), slice(cam["x"], cam["x"] + cam["w"]))
            before[region] |= cam["weight_unmasked"] > 0.005
            after[region] |= cam["weight"] > 0.005
        hole = before & ~after
        for cam in cameras:
            region = (slice(cam["y"], cam["y"] + cam["h"]), slice(cam["x"], cam["x"] + cam["w"]))
            cam["weight"][hole[region]] = cam["weight_unmasked"][hole[region]]
            del cam["weight_unmasked"]

    return {"canvas_size": (canvas_w, canvas_h), "image_size": (width, height),
            "origin": (xmin, ymin),      # 캔버스의 (0, 0)이 가운데 카메라 좌표계에서 어디인가 (정답과 비교할 때 쓴다)
            "parallax": parallax,        # 우리 방식일 때의 시차 지도 (그 외에는 None)
            "cameras": cameras, "seam_masks": None}


def build_local_map(H: np.ndarray, local_warp: dict) -> tuple[np.ndarray, np.ndarray]:
    """APAP용 지도 만들기: ROI의 각 픽셀이 원본 영상의 어느 좌표에서 색을 가져오는지 계산한다.

        원본 좌표 = H⁻¹ · ( q + d(q) )
            q    : ROI 픽셀의 가운데 좌표계 위치
            d(q) : ④-3에서 구한 이동량. 격자점에서만 알고 있으므로 그 사이는 부드럽게 보간한다.
            H⁻¹  : 가운데 좌표계 → 카메라 원본 좌표 (H의 역방향)

    반환: (map_x, map_y) — cv2.remap 에 그대로 넣을 수 있는 두 장의 float32 배열 [h, w]
    """
    x0, y0, w, h = local_warp["roi"]
    grid = np.asarray(local_warp["grid"], np.float32)   # [ny, nx, 2]
    ny, nx = grid.shape[:2]

    # 격자 이동량을 ROI 전체 픽셀로 늘린다 (이웃한 격자점 4개 사이를 선형 보간).
    # 픽셀 px 는 격자에서 px / w × (nx−1) 번째 위치에 해당한다.
    px, py = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    shift = cv2.remap(grid, px / w * (nx - 1), py / h * (ny - 1), cv2.INTER_LINEAR)   # [h, w, 2]

    # q + d(q): 호모그래피만 썼을 때의 위치 (가운데 좌표계)
    X = px + x0 + shift[..., 0]
    Y = py + y0 + shift[..., 1]

    # H⁻¹ 적용: 행렬 곱을 풀어 쓰고 마지막 값(w)으로 나눈다
    Hi = np.linalg.inv(H).astype(np.float32)
    denom = Hi[2, 0] * X + Hi[2, 1] * Y + Hi[2, 2]
    map_x = (Hi[0, 0] * X + Hi[0, 1] * Y + Hi[0, 2]) / denom
    map_y = (Hi[1, 0] * X + Hi[1, 1] * Y + Hi[1, 2]) / denom
    return map_x, map_y


def warp_camera(image: np.ndarray, cam: dict, border: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    """카메라 영상(또는 가중치 지도)을 ROI 크기의 그림으로 변형한다.

    border — 영상 바깥(원본에 없는 부분)을 무엇으로 채울지
        BORDER_CONSTANT : 0(검정). 가중치 지도는 이걸 써야 "영상이 없는 곳 = 가중치 0"이 된다.
        BORDER_REFLECT  : 가장자리를 거울처럼 접어서 채운다. 영상은 이걸 쓴다.
                          검정으로 채우면 영상 테두리에 "밝음→검정"의 급격한 경계가 생기는데,
                          멀티밴드 블렌딩은 주변 수십 픽셀을 함께 보기 때문에 그 검정이 번져서
                          테두리 근처에 띠 모양 얼룩을 만든다. 거울로 채우면 그런 경계가 없다.
                          (어차피 바깥 부분은 가중치가 0이라 최종 결과에 직접 쓰이지는 않는다.)
    """
    if cam["map"] is None:
        return cv2.warpPerspective(image, cam["H_roi"], (cam["w"], cam["h"]), borderMode=border)
    return cv2.remap(image, cam["map"][0], cam["map"][1], cv2.INTER_LINEAR, borderMode=border)


# ───────────── ⑦ 프레임 합성 ─────────────

def warp_all(frames: list[np.ndarray], layout: dict) -> list[np.ndarray]:
    """9장을 각자의 ROI로 워핑하고 ⑤의 비네팅 보정과 밝기/색 배율을 곱한다. (float32, 값 범위 0~255)"""
    warped = []
    for frame, cam in zip(frames, layout["cameras"]):
        image = warp_camera(frame, cam, cv2.BORDER_REFLECT).astype(np.float32)
        image *= cam["flat"][..., None]   # 비네팅 펴기: 가장자리일수록 큰 값을 곱한다
        image *= cam["gain"]              # 카메라별 밝기/색 배율: (B, G, R) 3개 값이 채널별로 곱해진다
        warped.append(image)
    return warped


def blend_feather(warped: list[np.ndarray], layout: dict) -> np.ndarray:
    """feather 블렌딩: 겹친 곳을 가중 평균한다.

    계산식 (캔버스의 픽셀 하나하나에 대해):

                    Σ ( 카메라 k의 색 × 가중치_k )
        결과 색 = ─────────────────────────────         (Σ는 그 픽셀을 보는 카메라들에 대한 합)
                          Σ 가중치_k

        - 카메라 한 대만 보는 픽셀: 가중치가 약분되어 그 카메라의 색 그대로.
        - 두 대 이상이 보는 픽셀  : 가중치 비율대로 섞인 색.
        - 아무도 안 보는 픽셀     : 분모가 0 → 검은색으로 둔다.

    그래서 구현은 "분자를 쌓는 그림(color_sum)"과 "분모를 쌓는 그림(weight_sum)" 두 장을 만들고
    마지막에 나누는 것이 전부다.

    장점: 단순하고 빠르다. 정렬이 1~2픽셀 어긋나거나 밝기가 조금 달라도 이음새가 선으로 보이지 않는다.
    단점: 영상이 많이 어긋난 곳(시차)에서는 두 영상이 반투명하게 겹쳐 이중상이 된다.
    """
    canvas_w, canvas_h = layout["canvas_size"]
    color_sum = np.zeros((canvas_h, canvas_w, 3), np.float32)   # 분자
    weight_sum = np.zeros((canvas_h, canvas_w), np.float32)     # 분모

    for image, cam in zip(warped, layout["cameras"]):
        # 캔버스에서 이 카메라의 ROI에 해당하는 부분 (numpy 슬라이스는 원본을 직접 가리키므로 += 가 캔버스에 반영된다)
        ys = slice(cam["y"], cam["y"] + cam["h"])
        xs = slice(cam["x"], cam["x"] + cam["w"])
        color_sum[ys, xs] += image * cam["weight"][..., None]   # [..., None]: [h,w] → [h,w,1] 로 만들어 3채널에 곱함
        weight_sum[ys, xs] += cam["weight"]

    result = color_sum / np.maximum(weight_sum, 1e-6)[..., None]   # 0으로 나누기 방지
    return np.clip(result, 0, 255).astype(np.uint8)


def blend_none(warped: list[np.ndarray], layout: dict) -> np.ndarray:
    """블렌딩 없음(비교용): 섞지 않고 나중 카메라가 그냥 덮어쓴다 → 이음새가 그대로 드러난다."""
    canvas_w, canvas_h = layout["canvas_size"]
    result = np.zeros((canvas_h, canvas_w, 3), np.float32)
    for image, cam in zip(warped, layout["cameras"]):
        region = result[cam["y"]:cam["y"] + cam["h"], cam["x"]:cam["x"] + cam["w"]]
        covered = cam["weight"] > 0
        region[covered] = image[covered]
    return np.clip(result, 0, 255).astype(np.uint8)


def find_seams(warped: list[np.ndarray], layout: dict) -> list[np.ndarray]:
    """겹치는 영역을 "어느 카메라가 맡을지" 나누는 경계선(이음새)을 찾는다. 카메라별 담당 구역 마스크를 돌려준다.

    아이디어 (graph cut seam, Kwatra 외 SIGGRAPH 2003):
        겹치는 영역의 픽셀 하나하나를 "A 영상에서 가져올까, B 영상에서 가져올까" 정해야 한다.
        경계선이 지나가는 자리에서는 A와 B가 맞닿으므로, 그 자리에서 두 영상의 색이 다르면 티가 난다.
        → "경계선이 지나가는 자리들의 색 차이 합"이 최소가 되는 경계선을 찾는다.
        결과적으로 경계선은 두 영상이 똑같이 보이는 곳(배경처럼 잘 맞는 곳)을 골라 지나가고,
        어긋난 물체는 가로지르지 않고 피해 간다. 그 물체는 한쪽 영상에서만 통째로 가져오게 된다.
        이 최소화 문제를 "그래프의 최소 절단(min-cut)" 문제로 바꿔 푸는 것이 graph cut이다.
        (OpenCV의 cv2.detail_GraphCutSeamFinder 가 이 계산을 해 준다.)

    원본 크기로 하면 매우 느리므로 축소본에서 경계선을 찾은 뒤 마스크를 원래 크기로 키운다.
    """
    cams = layout["cameras"]
    scale = min(1.0, np.sqrt(SEAM_MEGAPIX * 1e6 / (cams[0]["w"] * cams[0]["h"])))

    small_images, small_masks, small_corners = [], [], []
    for image, cam in zip(warped, cams):
        size = (max(1, int(round(cam["w"] * scale))), max(1, int(round(cam["h"] * scale))))
        small_images.append(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        small_masks.append(cv2.resize(valid_mask(cam), size, interpolation=cv2.INTER_NEAREST))
        small_corners.append((int(round(cam["x"] * scale)), int(round(cam["y"] * scale))))

    finder = cv2.detail_GraphCutSeamFinder("COST_COLOR")   # COST_COLOR: 색 차이를 비용으로 사용
    found = finder.find(small_images, small_corners, small_masks)

    masks = []
    for mask, cam in zip(found, cams):
        mask = mask.get() if isinstance(mask, cv2.UMat) else mask
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))   # 확대하면서 구역 사이에 틈이 생기지 않게 살짝 넓힌다
        mask = cv2.resize(mask, (cam["w"], cam["h"]), interpolation=cv2.INTER_LINEAR)
        masks.append(((mask > 127) & (valid_mask(cam) > 0)).astype(np.uint8) * 255)

    # 구멍 메우기: 이음새는 축소본에서 찾았기 때문에, 원래 크기에서 보면 "이 구역을 맡은 카메라에는 영상이 없는"
    # 작은 점들이 생길 수 있다 (우리 방식에서 가려짐으로 판정된 작은 조각, 영상의 가장자리 등).
    # 그대로 두면 아무도 맡지 않은 픽셀이 검은 점으로 남는다. (실제 카메라 영상의 결과에서 확인된 문제다.)
    # → 그런 픽셀은 "그 자리에 영상이 있는 카메라 중 가중치가 가장 큰 카메라"에게 맡긴다.
    canvas_w, canvas_h = layout["canvas_size"]
    covered = np.zeros((canvas_h, canvas_w), bool)            # 이음새 결과로 누군가 맡은 픽셀
    strongest = np.zeros((canvas_h, canvas_w), np.float32)    # 그 자리에 영상이 있는 카메라들의 가중치 중 최댓값
    owner = np.full((canvas_h, canvas_w), -1, np.int8)        # 그 최댓값을 가진 카메라 번호 (없으면 -1)
    for k, (mask, cam) in enumerate(zip(masks, cams)):
        region = (slice(cam["y"], cam["y"] + cam["h"]), slice(cam["x"], cam["x"] + cam["w"]))
        covered[region] |= mask > 0
        weight = np.where(valid_mask(cam) > 0, cam["weight"], 0)
        better = weight > strongest[region]
        strongest[region][better] = weight[better]
        owner[region][better] = k
    hole = ~covered & (owner >= 0)
    if hole.any():
        for k, (mask, cam) in enumerate(zip(masks, cams)):
            region = (slice(cam["y"], cam["y"] + cam["h"]), slice(cam["x"], cam["x"] + cam["w"]))
            mask[hole[region] & (owner[region] == k)] = 255
    return masks


def valid_mask(cam: dict) -> np.ndarray:
    """이 카메라의 영상이 "확실히 있는" 영역 (255 = 있음, 0 = 없음).

    영상의 맨 가장자리 몇 픽셀은 워핑할 때 바깥의 검은색과 섞여 어두워져 있다.
    가중 평균(feather)에서는 가중치가 0에 가까워 문제가 안 되지만, 한쪽 영상만 통째로 쓰는
    seam 방식에서는 그 어두운 테두리가 선으로 보일 수 있으므로 가장자리 약 3픽셀은 제외한다.
    """
    return (cam["weight"] > 0.005).astype(np.uint8) * 255


def blend_seam(warped: list[np.ndarray], layout: dict) -> np.ndarray:
    """seam 블렌딩: 이음새로 담당 구역을 나눈 뒤, 경계를 멀티밴드 블렌딩으로 매끄럽게 한다.

    멀티밴드 블렌딩 (Burt & Adelson 1983):
        경계에서 그냥 칼같이 자르면 밝기가 조금만 달라도 선이 보인다.
        그렇다고 넓게 섞으면 세밀한 무늬가 흐려지거나 이중으로 보인다.
        해결: 영상을 "주파수 대역"별로 쪼갠다 (라플라시안 피라미드).
              - 저주파(전체적인 밝기·색 변화)는 넓은 폭으로 섞고  → 밝기 차이가 티 나지 않는다
              - 고주파(가장자리·글자 같은 세밀한 무늬)는 좁은 폭으로 섞는다 → 무늬가 흐려지지 않는다
        그런 다음 대역들을 다시 합친다.
        (OpenCV의 cv2.detail_MultiBandBlender 가 이 계산을 해 준다.)

    이음새는 영상 내용에 따라 달라진다. 동영상에서는 첫 프레임에서 찾은 이음새를 계속 쓴다
    (프레임마다 새로 찾으면 경계선이 프레임마다 움직여 화면이 울렁거리기 때문).
    """
    if layout["seam_masks"] is None:
        layout["seam_masks"] = find_seams(warped, layout)

    canvas_w, canvas_h = layout["canvas_size"]
    blender = cv2.detail_MultiBandBlender()
    blender.setNumBands(BLEND_BANDS)
    blender.prepare((0, 0, canvas_w, canvas_h))
    for image, mask, cam in zip(warped, layout["seam_masks"], layout["cameras"]):
        # 블렌더는 16비트 정수 영상을 받는다
        blender.feed(np.clip(image, 0, 255).astype(np.int16), mask, (cam["x"], cam["y"]))
    result, _ = blender.blend(None, None)
    return np.clip(result, 0, 255).astype(np.uint8)


def stitch_frame(frames: list[np.ndarray], layout: dict, blend: str = "feather") -> np.ndarray:
    """같은 순간에 찍힌 9장을 한 장으로 합친다. 영상에서는 이 함수가 프레임마다 호출된다."""
    warped = warp_all(frames, layout)
    if blend == "feather":
        return blend_feather(warped, layout)
    if blend == "seam":
        return blend_seam(warped, layout)
    if blend == "none":
        return blend_none(warped, layout)
    raise SystemExit(f"모르는 블렌딩 방식: {blend} (feather, seam, none)")


def draw_layout(panorama: np.ndarray, layout: dict) -> np.ndarray:
    """디버그 그림: 파노라마 위에 각 카메라가 차지하는 영역의 테두리와 번호를 그린다."""
    image = panorama.copy()
    scale = max(1.0, image.shape[1] / 2000)
    for k, cam in enumerate(layout["cameras"]):
        outline = cam["outline"].astype(np.int32)
        cv2.polylines(image, [outline], True, (0, 255, 255), int(2 * scale), cv2.LINE_AA)
        cx, cy = outline.mean(axis=0).astype(int)
        for color, thick in [((0, 0, 0), 8), ((0, 255, 255), 3)]:   # 검은 테두리 위에 노란 글자
            cv2.putText(image, str(k), (cx - 15, cy + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5 * scale, color, int(thick * scale))
    return image


# ───────────── [2부] 실행: 정지 영상 / 동영상 ─────────────

def load_calibration(path: str) -> dict:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} 가 없습니다. 먼저 'python stitch.py calibrate <폴더>' 를 실행하세요.")
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("version") != CALIBRATION_VERSION:
        raise SystemExit(f"{path} 는 옛 형식입니다. 'python stitch.py calibrate <폴더>' 를 다시 실행하세요.")
    return calibration


def check_frame_size(frame: np.ndarray, calibration: dict):
    """호모그래피는 픽셀 좌표 기준이라 해상도가 다르면 통째로 틀려진다. 그래서 반드시 확인한다."""
    h, w = frame.shape[:2]
    if (w, h) != tuple(calibration["image_size"]):
        raise SystemExit(f"입력 해상도 {w}x{h} 가 캘리브레이션 때의 해상도 "
                         f"{calibration['image_size'][0]}x{calibration['image_size'][1]} 와 다릅니다.")


def stitch_images(args):
    calibration = load_calibration(args.calibration)
    frames = [read_first_frame(p) for p in find_camera_files(args.folder)]
    check_frame_size(frames[0], calibration)
    layout = build_layout(calibration, args.warp, use_gain=not args.no_gain, frames=frames, verbose=True)

    start = time.time()
    panorama = stitch_frame(frames, layout, args.blend)
    elapsed = time.time() - start

    out = Path(args.output or "output/panorama.png")
    save_image(out, panorama)
    save_image(out.with_name(out.stem + "_layout.jpg"), draw_layout(panorama, layout))
    if layout["parallax"] is not None:   # 우리 방식: 시차 지도도 그림으로 남긴다 (파랑 = 벽, 빨강 = 많이 튀어나옴)
        save_image(out.with_name(out.stem + "_parallax.jpg"), ps.colorize_parallax(layout["parallax"], layout["canvas_size"]))
    print(f"[{args.warp} + {args.blend}] 캔버스 {panorama.shape[1]}x{panorama.shape[0]}, 합성 {elapsed:.1f}초 → {out}")


def stitch_video(args):
    calibration = load_calibration(args.calibration)
    paths = find_camera_files(args.folder)
    # 우리 방식의 시차 지도는 첫 프레임으로 한 번만 만든다. "배경과 물체는 가만히 있다"는 가정이다.
    # 튀어나온 물체가 영상 도중에 움직인다면 그 물체 주변은 프레임이 지날수록 어긋난다.
    # (그럴 때는 일정 프레임마다 build_layout 을 다시 불러 지도를 새로 만들어야 한다. 그만큼 느려진다.)
    first_frames = [read_first_frame(p) for p in paths]
    check_frame_size(first_frames[0], calibration)
    layout = build_layout(calibration, args.warp, use_gain=not args.no_gain, frames=first_frames, verbose=True)
    captures = [cv2.VideoCapture(str(p)) for p in paths]
    fps = captures[0].get(cv2.CAP_PROP_FPS) or 30.0

    # 동영상 코덱은 가로·세로가 짝수여야 하는 경우가 많아서 홀수면 1픽셀 잘라 낸다
    canvas_w, canvas_h = layout["canvas_size"]
    out_w, out_h = canvas_w - canvas_w % 2, canvas_h - canvas_h % 2

    out = Path(args.output or "output/panorama.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise SystemExit("출력 동영상을 열 수 없습니다. (캔버스가 너무 크면 코덱이 거부할 수 있습니다)")

    count = 0
    while True:
        # 9개 파일에서 프레임을 하나씩 읽는다.
        #
        # ※ 동기화에 대한 가정: "각 파일의 n번째 프레임은 모두 같은 순간에 찍혔다."
        #    가짜 테스트 데이터는 실제로 그렇게 만들어졌다.
        #    실제 카메라에서는 하드웨어 트리거로 동시에 찍거나, 프레임의 타임스탬프를 보고
        #    같은 시각의 프레임끼리 골라서 넘겨줘야 한다. 그 처리가 들어갈 자리가 바로 여기다.
        #    (장면이 정지해 있다면 동기화가 안 맞아도 결과에 차이가 없다.
        #     움직이는 물체가 이음새를 지날 때만 "두 개로 보이는" 문제가 생긴다.)
        frames = []
        for cap in captures:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if len(frames) < NUM_CAMS:   # 어느 한 카메라라도 영상이 끝나면 종료
            break

        writer.write(stitch_frame(frames, layout, args.blend)[:out_h, :out_w])
        count += 1
        if count % 10 == 0:
            print(f"   {count} 프레임 처리")

    for cap in captures:
        cap.release()
    writer.release()
    print(f"[{args.warp} + {args.blend}] 총 {count} 프레임, {out_w}x{out_h} → {out}")


# ═══════════════════════════════════════════════════════════════════════════
#  명령줄 처리
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="3x3 카메라 어레이 스티칭")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("calibrate", help="[1부] 9장으로 캘리브레이션 → calibration.json")
    p.add_argument("folder", help="cam_행_열.* 파일이 있는 폴더 (영상 또는 동영상)")
    p.add_argument("-o", "--output", default="calibration.json")
    p.add_argument("--feature", default="sift", choices=["sift", "orb"], help="특징점 방식")
    p.add_argument("--debug-dir", default="output/debug",
                   help="쌍별 특징점 짝 그림을 저장할 폴더 (빈 문자열이면 저장 안 함)")

    for name, help_text in [("image", "[2부] 정지 영상 9장 스티칭"), ("video", "[2부] 동영상 9개 스티칭")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("folder", help="cam_행_열.* 파일이 있는 폴더")
        p.add_argument("-o", "--output", help="출력 파일 경로")
        p.add_argument("-c", "--calibration", default="calibration.json")
        p.add_argument("--warp", default="homography", choices=["homography", "apap", "sweep"],
                       help="정렬 방식 (sweep = 우리 방식: 리그 구조를 이용한 시차 보정)")
        p.add_argument("--blend", default="feather", choices=["feather", "seam", "none"], help="블렌딩 방식")
        p.add_argument("--no-gain", action="store_true", help="밝기/색 보정 끄기 (비교용)")

    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate(args.folder, args.output, args.debug_dir or None, args.feature)
    elif args.command == "image":
        stitch_images(args)
    else:
        stitch_video(args)


if __name__ == "__main__":
    main()
