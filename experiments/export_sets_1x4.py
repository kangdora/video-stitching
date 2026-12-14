"""
experiments/export_sets_1x4.py — 1x4 촬영 원본(PNG, 3072x2048)에서 한 장(shot)을 골라 4대의 절반 크기 JPEG 사본을 저장소용으로 만든다

원본은 장마다 4대 x 6~7MB 라 저장소에 넣지 않는다(드라이브). 분석 쪽에서 쌍 6개 + 4대 합치기를 돌려 볼 수 있게
절반 크기(1536x1024, 품질 95) 사본과 출처를 적은 info.json 을 experiments/depth_1x4/sets/<이름>/ 에 둔다.
절반 크기이므로 보정값(rig_*.json)의 초점거리·주점은 0.5 배 해서 써야 한다.

 실행:  python experiments/export_sets_1x4.py P0_905/shot_01 P_836/shot_01 T/shot_02:T
        (원본 위치:세트 이름. 이름을 빼면 원본 세트 이름)
        python experiments/export_sets_1x4.py F25/shot_01 --data data/fov --out experiments/fov/sets   (3x3 시야각 실험)
"""

import argparse
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "depth_1x4"
OUT = ROOT / "experiments" / "depth_1x4" / "sets"


def main():
    parser = argparse.ArgumentParser(description="1x4 원본 한 장을 절반 크기 JPEG 로")
    parser.add_argument("shots", nargs="+", help="<세트>/<shot_NN>[:<저장 이름>]")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--data", default=str(DATA), help="원본 세트들이 있는 폴더")
    parser.add_argument("--out", default=str(OUT), help="사본을 둘 폴더")
    args = parser.parse_args()
    data, out_root = Path(args.data).resolve(), Path(args.out)
    data_txt = data.relative_to(ROOT).as_posix() if data.is_relative_to(ROOT) else data.as_posix()   # 저장소 안이면 상대 경로로 적는다
    for item in args.shots:
        source, _, name = item.partition(":")
        src = data / source
        set_name = source.split("/")[0]
        dst = out_root / (name or set_name)
        dst.mkdir(parents=True, exist_ok=True)
        files = []
        for png in sorted(src.glob("cam_*.png")):
            image = cv2.imread(str(png))
            small = cv2.resize(image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            out = dst / (png.stem + ".jpg")
            cv2.imwrite(str(out), small, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            files.append({"file": out.name, "size": [small.shape[1], small.shape[0]], "source_size": [image.shape[1], image.shape[0]]})
        info = {"source": f"{data_txt}/{source}", "scale": args.scale, "jpeg_quality": args.quality, "files": files,
                "note": "보정값의 초점거리·주점(fx, fy, cx, cy)에 scale 을 곱해 쓴다"}
        for extra in ("shot.json", "source.txt"):
            if (src / extra).exists():
                info[extra] = (src / extra).read_text(encoding="utf-8").strip()
        set_json = data / set_name / "set.json"
        if set_json.exists():
            meta = json.loads(set_json.read_text(encoding="utf-8"))
            info["set_sessions"] = [{k: s.get(k) for k in ("desc", "measure", "note")} for s in meta.get("sessions", [])]
        (dst / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{source} → {dst} ({len(files)}대)")


if __name__ == "__main__":
    main()
