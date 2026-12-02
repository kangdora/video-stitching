"""
experiments/udis2/run_udis2.py — 딥러닝 스티칭 UDIS++ (Nie 외, ICCV 2023) 를 두 장에 대해 실행하고 조건을 기록한다

═══════════════════════════════════════════════════════════════════════════
 무엇을 하나
═══════════════════════════════════════════════════════════════════════════
 결과물 3의 "(c) 딥러닝" 칸에 넣을 비교 대상을 만든다. 공식 구현(github.com/nie-lang/UDIS2, Apache-2.0)을
 그대로 쓰고, 이 PC 환경(최신 PyTorch/torchvision, Windows)에서 돌리기 위해 고친 부분은
 experiments/udis2/udis2_local.patch 에 남겨 두었다 (공정하게 돌렸다는 근거).

 UDIS++ 는 두 단계다.
   1) Warp: 두 장을 맞추는 변형(호모그래피 + 격자 변형)을 신경망이 추정한다.
      학습에 쓴 데이터와 다른 장면이면, 그 한 쌍에 대해 신경망을 최대 50번 미세조정한다(iterative warp adaptation).
      → warp1.jpg, warp2.jpg, mask1.jpg, mask2.jpg
   2) Composition: 겹친 영역에서 어느 쪽 영상을 쓸지(이음새)를 신경망이 정한다. → composition.jpg
 두 장 전용이다. 9장 합성은 공식 지원이 없다.

 준비 (저장소 밖, git 에 넣지 않는 위치):
   third_party/UDIS2                       ← git clone https://github.com/nie-lang/UDIS2 + 패치 적용
   third_party/UDIS2/Warp/model/epoch100_model.pth          (구글 드라이브, 936,291,857 바이트)
   third_party/UDIS2/Composition/model/epoch050_model.pth   (구글 드라이브, 103,613,961 바이트)

 사용법:
   python experiments/udis2/run_udis2.py data/images/cam_1_1.png data/images/cam_1_2.png --out experiments/udis2/results/fake_11_12
   (--scale 0.5 로 입력을 줄여 넣을 수 있다. --max-iter 로 미세조정 횟수를 바꿀 수 있다)
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UDIS = ROOT / "third_party" / "UDIS2"

# 각 단계를 UDIS2 폴더 안에서 따로 실행하는 작은 프로그램.
# (UDIS2 코드는 "지금 폴더의 상위 폴더/model" 에서 가중치를 찾고, 두 단계에 같은 이름의 파일(network.py)이 있어서
#  한 프로세스에서 둘 다 불러올 수 없다)
STAGE_RUNNER = r"""
import sys, time, runpy, torch
sys.argv = ['test_other.py'] + sys.argv[1:]
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
t = time.time()
runpy.run_path('test_other.py', run_name='__main__')
peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
print(f'[STAGE] seconds={time.time() - t:.1f} peak_gpu_GiB={peak:.2f}')
"""


def run_stage(stage_dir: Path, args: list[str], log_path: Path) -> dict:
    """UDIS2 의 한 단계(test_other.py)를 실행하고 시간과 GPU 최대 메모리를 돌려준다."""
    proc = subprocess.run([sys.executable, "-c", STAGE_RUNNER, *args], cwd=stage_dir,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"{stage_dir.name} 단계 실패 (로그: {log_path})\n{proc.stderr[-2000:]}")
    m = re.search(r"\[STAGE\] seconds=([\d.]+) peak_gpu_GiB=([\d.]+)", proc.stdout)
    iters = re.findall(r"Iteration\[(\d+)/(\d+)\]", proc.stdout)
    return {"seconds": float(m.group(1)), "peak_gpu_GiB": float(m.group(2)),
            "iterations_run": int(iters[-1][0]) if iters else None}


def main():
    parser = argparse.ArgumentParser(description="UDIS++ 두 장 스티칭 실행")
    parser.add_argument("img1", help="기준 영상 (UDIS2 의 input1)")
    parser.add_argument("img2", help="맞춰 붙일 영상 (UDIS2 의 input2)")
    parser.add_argument("--out", required=True, help="결과 폴더")
    parser.add_argument("--scale", type=float, default=1.0, help="입력을 이 비율로 줄여서 넣는다 (GPU 메모리 절약)")
    parser.add_argument("--max-iter", type=int, default=50, help="쌍마다 미세조정 최대 횟수 (공식 기본값 50)")
    parser.add_argument("--udis-root", default=str(DEFAULT_UDIS))
    args = parser.parse_args()

    udis = Path(args.udis_root)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 입력 준비: 필요하면 줄인 뒤, 압축 손실이 없는 PNG 로 결과 폴더에 둔다
    sizes = []
    for src, name in ((args.img1, "input1.png"), (args.img2, "input2.png")):
        img = cv2.imread(src)
        if img is None:
            raise SystemExit(f"영상을 읽지 못했습니다: {src}")
        if args.scale != 1.0:
            img = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / name), img)
        sizes.append(f"{img.shape[1]}x{img.shape[0]}")

    path_arg = out.as_posix() + "/"       # UDIS2 코드는 경로 문자열 뒤에 파일 이름을 바로 붙인다
    warp = run_stage(udis / "Warp" / "Codes",
                     ["--path", path_arg, "--img1_name", "input1.png", "--img2_name", "input2.png",
                      "--max_iter", str(args.max_iter)], out / "log_warp.txt")
    comp = run_stage(udis / "Composition" / "Codes", ["--path", path_arg], out / "log_composition.txt")

    record = {
        "img1": str(Path(args.img1).resolve()), "img2": str(Path(args.img2).resolve()),
        "input_size": sizes, "scale": args.scale, "max_iter": args.max_iter,
        "warp": warp, "composition": comp,
        "udis2_commit": subprocess.run(["git", "-C", str(udis), "log", "-1", "--format=%h"],
                                       capture_output=True, text=True).stdout.strip(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "conditions.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=1))
    print(f"결과: {out / 'composition.jpg'}")


if __name__ == "__main__":
    main()
