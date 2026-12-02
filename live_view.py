"""
live_view.py — 9대 카메라의 실시간 화면을 3x3으로 모아 보여 주는 도구 (초점·조리개·노출·위치 맞추기용)

═══════════════════════════════════════════════════════════════════════════
 왜 필요한가
═══════════════════════════════════════════════════════════════════════════
 렌즈의 초점 링과 조리개 링은 손으로 돌려야 한다. 돌리면서 "지금 더 선명해졌나"를 눈으로만 보면
 9대를 똑같이 맞추기 어렵다. 이 도구는 카메라마다
     - 선명도 점수 (지금 값 / 지금까지 가장 높았던 값)
     - 평균 밝기, 하얗게 날아간(포화) 픽셀 비율
 을 숫자와 막대로 띄워 준다. 초점 링을 돌리다가 막대가 가장 길어지는(초록색이 되는) 지점에서 멈추면 된다.

═══════════════════════════════════════════════════════════════════════════
 사용법
═══════════════════════════════════════════════════════════════════════════
     python live_view.py                       (노출 30ms로 시작)
     python live_view.py --exposure-us 15000   (노출 15ms로 시작)
     python live_view.py --ref-serial 00K90800451
         (조리개 맞추기: 이 카메라의 밝기를 기준으로 칸마다 "iris: CLOSE / OPEN / OK"를 띄운다.
          CLOSE = 기준보다 밝으니 조리개를 조여라(F값 크게), OPEN = 기준보다 어두우니 열어라)
     카메라별 수치는 data/live/stats.json 에 계속 덮어써서 저장된다 (--stats-file 로 바꿀 수 있다).

 화면의 칸 배치는 cameras.json 의 [행, 열]을 따른다 (없거나 빠진 카메라는 시리얼번호 순서로 빈칸에).
 cam_0_0 = 카메라들이 바라보는 장면 기준으로 왼쪽 위. 리그 뒤에 서서 카메라와 같은 방향을 보면
 화면의 칸 위치가 실제 카메라 위치와 같다 (카메라를 뒤집어 달지 않았다면).
 어느 칸이 어느 카메라인지 헷갈리면 렌즈 하나를 손으로 가려 보면 된다.

 키 (영상 창을 한 번 클릭해 둔 상태에서 누른다)
     z        : 확대 보기 켜기/끄기. 각 칸에 영상 가운데를 원래 크기(1:1)로 잘라 보여 준다. 초점 맞출 때 쓴다.
     [  ]     : 노출 시간 줄이기 / 늘리기 (9대에 똑같이 적용)
     r        : "가장 높았던 선명도" 기록 지우기 (대상이나 거리를 바꾼 뒤에 누른다)
     s        : 지금 화면 9장을 원본 크기로 data/live/시각/ 에 저장 (cam_행_열.png)
     q, ESC   : 끝내기

 주의
   - MVS 프로그램이 카메라를 잡고 있으면 열리지 않는다. MVS를 닫고 실행한다.
   - 이 도구가 바꾸는 설정(트리거 방식, 노출, 게인)은 카메라에 "저장"하지 않는다.
     카메라 전원을 껐다 켜면 카메라에 저장돼 있던 설정(UserSet)으로 돌아간다.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from capture_hikrobot import (MAPPING_FILE, close_camera, grab_all, import_sdk, list_devices,
                              open_camera)
from stitch import GRID_COLS, GRID_ROWS, save_image

SATURATED = 250          # 밝기(0~255)가 이 값 이상이면 "하얗게 날아갔다"고 본다
SAT_WARN_PERCENT = 1.0   # 포화 픽셀이 이 비율(%)을 넘으면 경고색(빨강)으로 표시
PEAK_GOOD = 0.95         # 선명도가 최고 기록의 95% 이상이면 "초점이 맞았다"(초록)로 표시
IRIS_TOLERANCE = 0.08    # 기준 카메라와 밝기 차이가 ±8% 안이면 "조리개 OK"로 본다

# 조리개 맞추기의 기준 카메라.
# 조리개를 끝까지 열어도 가장 어두운 카메라가 있으면, 그 카메라는 더 밝아질 수 없으므로
# 나머지 카메라의 조리개를 "조여서" 그 밝기에 맞춘다. (--ref-serial 로 고른다)
# 주의: 9대가 보는 장면이 서로 조금씩 달라서(밝은 벽이 많이 보이는 칸 등) 조리개가 같아도 평균 밝기가 완전히 같지는 않다.
#       흰 종이나 회색 판처럼 9대가 "같은 밝기의 대상"을 보게 하고 맞추면 가장 정확하다.


# ═══════════════════════════════════════════════════════════════════════════
#  카메라를 3x3 칸에 배치하기
# ═══════════════════════════════════════════════════════════════════════════

def arrange(devices: list[dict]) -> dict:
    """{(행, 열): 카메라 정보} 를 만든다.

    cameras.json 이 있으면 거기 적힌 자리에 놓고, 적혀 있지 않은 카메라는 남은 빈칸에 시리얼번호 순서로 채운다.
    (cameras.json 이 없어도 화면은 볼 수 있어야 하므로 오류로 멈추지 않는다)
    """
    mapping = {}
    if Path(MAPPING_FILE).exists():
        # utf-8-sig: 메모장으로 고쳐 저장하면 맨 앞에 붙는 보이지 않는 표식(BOM)까지 읽어 넘긴다
        mapping = json.loads(Path(MAPPING_FILE).read_text(encoding="utf-8-sig"))

    slots = {}
    for device in devices:
        position = mapping.get(device["serial"])
        if position is not None and tuple(position) not in slots:
            slots[tuple(position)] = device
    placed = {id(d) for d in slots.values()}
    free = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS) if (r, c) not in slots]
    for position, device in zip(free, [d for d in devices if id(d) not in placed]):
        slots[position] = device
    return slots


# ═══════════════════════════════════════════════════════════════════════════
#  선명도·밝기 재기
# ═══════════════════════════════════════════════════════════════════════════

def measure(image: np.ndarray) -> dict:
    """영상 한 장의 선명도, 평균 밝기, 포화 비율을 잰다.

    선명도 = 라플라시안(밝기가 급하게 바뀌는 정도)의 분산.
      초점이 맞으면 글자 테두리 같은 경계가 날카로워져서 값이 커지고, 흐리면 작아진다.
      값의 크기 자체는 찍는 대상(무늬가 많은지)에 따라 달라지므로, 다른 카메라와 비교하기보다는
      "같은 카메라에서 링을 돌릴 때 값이 언제 가장 큰가"를 보는 용도로 쓴다.
      가장자리는 렌즈 특성상 덜 선명하고 리그 부품이 걸릴 수도 있어서, 가운데 절반 영역만 잰다.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    center = gray[h // 4: h * 3 // 4, w // 4: w * 3 // 4]
    return {
        "sharp": float(cv2.Laplacian(center, cv2.CV_64F).var()),
        "mean": float(gray.mean()),
        "sat": float((gray >= SATURATED).mean() * 100.0),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  화면 그리기
# ═══════════════════════════════════════════════════════════════════════════

def put_text(canvas, text, xy, color=(255, 255, 255), scale=0.6):
    """글자를 검은 테두리를 두르고 쓴다 (밝은 배경에서도 읽히도록)."""
    cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def iris_advice(mean: float, ref_mean: float | None, is_ref: bool) -> tuple[str, tuple]:
    """기준 카메라의 밝기와 비교해 조리개를 어느 쪽으로 돌려야 하는지 글자와 색으로 돌려준다."""
    if ref_mean is None:
        return "", (255, 255, 255)
    if is_ref:
        return "iris: REFERENCE", (255, 255, 0)
    ratio = mean / max(ref_mean, 1e-6)
    if ratio > 1 + IRIS_TOLERANCE:
        return f"iris: CLOSE (x{ratio:.2f})", (0, 0, 255)       # 기준보다 밝다 → 조리개 조이기(F값 크게)
    if ratio < 1 - IRIS_TOLERANCE:
        return f"iris: OPEN (x{ratio:.2f})", (0, 165, 255)      # 기준보다 어둡다 → 조리개 열기(F값 작게)
    return f"iris: OK (x{ratio:.2f})", (0, 200, 0)


def make_tile(image, position, serial, stats, peak, tile_w, tile_h, zoom, advice=("", (255, 255, 255))) -> np.ndarray:
    """카메라 한 대 몫의 칸 그림을 만든다."""
    h, w = image.shape[:2]
    if zoom:
        # 가운데를 원래 크기 그대로 잘라 온다 → 줄이지 않았으므로 초점이 맞았는지 눈으로 보기 쉽다
        x0, y0 = (w - tile_w) // 2, (h - tile_h) // 2
        tile = image[y0:y0 + tile_h, x0:x0 + tile_w].copy()
    else:
        tile = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    ratio = stats["sharp"] / peak if peak > 0 else 0.0
    sat_color = (0, 0, 255) if stats["sat"] > SAT_WARN_PERCENT else (255, 255, 255)
    put_text(tile, f"[{position[0]},{position[1]}] {serial}", (8, 22), (0, 255, 255))
    put_text(tile, f"sharp {stats['sharp']:.0f} / best {peak:.0f}", (8, 46))
    put_text(tile, f"mean {stats['mean']:.0f}   sat {stats['sat']:.1f}%", (8, 70), sat_color)
    if advice[0]:
        put_text(tile, advice[0], (8, 94), advice[1])

    # 선명도 막대: 최고 기록 대비 지금 값. 95% 이상이면 초록 = "여기서 멈추면 된다"
    bar_color = (0, 200, 0) if ratio >= PEAK_GOOD else (0, 165, 255)
    cv2.rectangle(tile, (8, tile_h - 22), (tile_w - 8, tile_h - 8), (40, 40, 40), -1)
    cv2.rectangle(tile, (8, tile_h - 22), (8 + int((tile_w - 16) * min(ratio, 1.0)), tile_h - 8), bar_color, -1)
    cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (80, 80, 80), 1)   # 칸 경계선
    return tile


# ═══════════════════════════════════════════════════════════════════════════
#  메인
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="9대 카메라 실시간 3x3 화면 (초점·노출 맞추기용)")
    parser.add_argument("--exposure-us", type=float, default=30000.0, help="시작 노출 시간(마이크로초). 9대에 똑같이 적용")
    parser.add_argument("--gain-db", type=float, default=0.0, help="게인(dB). 9대에 똑같이 적용")
    parser.add_argument("--tile-width", type=int, default=560, help="화면 한 칸의 가로 픽셀 수")
    parser.add_argument("--timeout-ms", type=int, default=3000, help="영상 한 장을 기다리는 최대 시간")
    parser.add_argument("--sdk-path", help="MvImport 폴더 (자동으로 못 찾을 때)")
    parser.add_argument("--ref-serial", help="조리개 맞추기의 기준 카메라 시리얼번호 (예: 조리개를 끝까지 연 가장 어두운 카메라)")
    parser.add_argument("--stats-file", default="data/live/stats.json",
                        help="카메라별 수치를 계속 덮어써 저장할 파일 (다른 프로그램이 지금 상태를 읽어 갈 수 있게)")
    args = parser.parse_args()
    args.trigger = "software"   # 실시간 보기는 PC가 "찍어" 명령을 계속 보내는 방식으로 한다

    tile_w = args.tile_width
    tile_h = tile_w * 2 // 3     # 이 카메라의 영상 비율(3072x2048 = 3:2)에 맞춘 칸 높이

    mv = import_sdk(args.sdk_path)
    if hasattr(mv.MvCamera, "MV_CC_Initialize"):
        mv.MvCamera.MV_CC_Initialize()
    cams = []
    try:
        devices = list_devices(mv)
        if not devices:
            raise SystemExit("연결된 카메라가 없습니다.")
        slots = arrange(devices)
        positions = sorted(slots)                       # (0,0), (0,1), ... 순서
        order = [slots[p] for p in positions]
        cams = [open_camera(mv, d, args) for d in order]
        exposure = args.exposure_us

        peaks = [0.0] * len(cams)    # 카메라별 "지금까지 가장 높았던 선명도"
        zoom = False
        window = "live_view  (z: zoom  [ ]: exposure  r: reset best  s: save  q: quit)"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, tile_w * GRID_COLS, tile_h * GRID_ROWS + 40)

        while True:
            started = time.time()
            images = grab_all(mv, cams, args)
            stats = [measure(img) for img in images]
            peaks = [max(p, s["sharp"]) for p, s in zip(peaks, stats)]

            # 기준 카메라의 지금 밝기 (기준을 정하지 않았거나 그 카메라가 없으면 조리개 안내를 하지 않는다)
            serials = [d["serial"] for d in order]
            ref_mean = stats[serials.index(args.ref_serial)]["mean"] if args.ref_serial in serials else None

            canvas = np.zeros((tile_h * GRID_ROWS + 40, tile_w * GRID_COLS, 3), np.uint8)
            for k, ((r, c), device) in enumerate(zip(positions, order)):
                advice = iris_advice(stats[k]["mean"], ref_mean, device["serial"] == args.ref_serial)
                tile = make_tile(images[k], (r, c), device["serial"], stats[k], peaks[k], tile_w, tile_h, zoom, advice)
                canvas[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = tile

            # 지금 수치를 파일로도 남긴다 (창을 보지 못하는 쪽에서 상태를 확인할 수 있게). 임시 파일에 쓴 뒤 바꿔치기해서
            # 읽는 쪽이 반쯤 쓰인 파일을 읽지 않게 한다.
            if args.stats_file:
                record = {"time": datetime.now().isoformat(timespec="seconds"), "exposure_us": exposure,
                          "gain_db": args.gain_db, "ref_serial": args.ref_serial,
                          "cameras": [{"serial": d["serial"], "position": list(p), **{k2: round(v, 2) for k2, v in s.items()},
                                       "best_sharp": round(pk, 2)}
                                      for p, d, s, pk in zip(positions, order, stats, peaks)]}
                stats_path = Path(args.stats_file)
                stats_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = stats_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
                tmp.replace(stats_path)
            fps = 1.0 / max(time.time() - started, 1e-6)
            put_text(canvas, f"exposure {exposure / 1000:.1f} ms   gain {args.gain_db:.1f} dB   "
                             f"{fps:.1f} fps   zoom {'ON (center 1:1)' if zoom else 'off'}",
                     (8, tile_h * GRID_ROWS + 27), (255, 255, 255), 0.65)
            cv2.imshow(window, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:   # 창의 X 버튼으로 닫은 경우
                break
            if key == ord("z"):
                zoom = not zoom
            elif key == ord("r"):
                peaks = [0.0] * len(cams)
            elif key in (ord("["), ord("]")):
                exposure *= 0.8 if key == ord("[") else 1.25
                exposure = float(np.clip(exposure, 100.0, 1_000_000.0))
                for cam in cams:
                    cam.MV_CC_SetFloatValue("ExposureTime", exposure)
                peaks = [0.0] * len(cams)    # 밝기가 바뀌면 선명도 값의 크기도 바뀌므로 기록을 새로 시작
            elif key == ord("s"):
                out = Path("data/live") / datetime.now().strftime("%Y%m%d_%H%M%S")
                for (r, c), image in zip(positions, images):
                    save_image(out / f"cam_{r}_{c}.png", image)
                print(f"9장 저장 → {out}  (노출 {exposure:.0f}us)")
    finally:
        for cam in cams:
            close_camera(cam)
        cv2.destroyAllWindows()
        if hasattr(mv.MvCamera, "MV_CC_Finalize"):
            mv.MvCamera.MV_CC_Finalize()


if __name__ == "__main__":
    main()
