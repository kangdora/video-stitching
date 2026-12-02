"""
experiments/make_camera_profile.py — 카메라별 색 비율(BalanceRatio) 프로필을 만든다

color_check.py 의 결과(카메라별 빨강·초록·파랑 배율, 가운데 카메라 = 1)를 받아서,
9대가 같은 흰색을 같은 색·같은 밝기로 찍도록 카메라마다 넣을 색 비율을 계산한다.

    새 비율(카메라 k, 색 c) = 측정 때 비율(UserSet1: R 1686, G 1024, B 1690) × 흰색 맞춤(c) ÷ 측정 배율(k, c)

  - 측정 배율로 나누기: 밝게(또는 붉게) 찍히는 카메라는 그만큼 낮추고, 어둡게 찍히는 카메라는 올린다
  - 흰색 맞춤: 가운데 카메라에서 흰 판이 R=G=B 가 되도록 빨강·파랑에 곱할 값 (초록 기준). 9대 모두 같은 값
 카메라의 색 비율은 8비트로 바꾸기 전에 곱해지는 디지털 배율이다(1024 = 1배로 보인다: UserSet1 의 초록이 1024).
 측정할 때 들어 있던 값을 기준으로 상대적으로 바꾸므로 그 점은 결과에 영향이 없다.

 사용법:
   python experiments/color_check.py data/<세트> --json experiments/real/<세트>/color_gains.json
   python experiments/make_camera_profile.py experiments/real/<세트>/color_gains.json -o experiments/camera_profile.json
   python capture_hikrobot.py ... --profile experiments/camera_profile.json      (live_stitch.py 도 같은 옵션)
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 측정할 때 9대에 들어 있던 색 비율 = 카메라에 저장된 UserSet1 의 값 (9대 모두 같음. 자동 화이트밸런스를 끄고 읽어 확인)
BASE_RATIO = {"Red": 1686, "Green": 1024, "Blue": 1690}
RATIO_MIN, RATIO_MAX = 1, 4095


def main():
    parser = argparse.ArgumentParser(description="카메라별 색 비율 프로필 만들기")
    parser.add_argument("gains_json", help="color_check.py --json 결과")
    parser.add_argument("-o", "--output", default=str(ROOT / "experiments" / "camera_profile.json"))
    parser.add_argument("--no-white", action="store_true", help="흰색 맞춤 없이 카메라끼리만 맞춘다")
    args = parser.parse_args()

    data = json.loads(Path(args.gains_json).read_text(encoding="utf-8"))
    mapping = json.loads((ROOT / "cameras.json").read_text(encoding="utf-8-sig"))     # 시리얼 → [행, 열]
    by_position = {tuple(v): k for k, v in mapping.items()}
    b, g, r = data["center_white_bgr"]
    white = {"Red": 1.0, "Green": 1.0, "Blue": 1.0} if args.no_white else {"Red": g / r, "Green": 1.0, "Blue": g / b}

    cameras = {}
    for name, info in data["gains"].items():
        serial = by_position[tuple(info["position"])]
        measured = {"Red": info["R"], "Green": info["G"], "Blue": info["B"]}
        cameras[serial] = {c: int(round(min(RATIO_MAX, max(RATIO_MIN, BASE_RATIO[c] * white[c] / measured[c]))))
                           for c in ("Red", "Green", "Blue")}
        print(f"   {serial} [{info['position'][0]},{info['position'][1]}]: R {cameras[serial]['Red']:4d}  "
              f"G {cameras[serial]['Green']:4d}  B {cameras[serial]['Blue']:4d}")
    out = {"description": "카메라별 BalanceRatio (Red/Green/Blue). capture_hikrobot.py / live_stitch.py --profile 로 쓴다. "
                          "카메라에 저장(UserSetSave)하지 않고, 닫을 때 원래 값으로 되돌린다.",
           "made_from": str(Path(args.gains_json)), "base_ratio": BASE_RATIO, "white_balance": white,
           "time": datetime.now().isoformat(timespec="seconds"), "cameras": cameras}
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {args.output}  (흰색 맞춤 R×{white['Red']:.3f}, B×{white['Blue']:.3f})")


if __name__ == "__main__":
    main()
