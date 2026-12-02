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
import os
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
#
# 부하 낮추기(--throttle-ms): 미세조정 한 번(optimizer.step)이 끝날 때마다 잠깐 쉰다. 계산 결과는 바뀌지 않고 시간만 늘어난다.
# 이 노트북은 2026-12-02 에 UDIS++ 미세조정을 시작하자마자 전원이 꺼진 적이 있다(블루스크린 아님, 쉬는 상태에서도 GPU 80°C대
# → 과열 보호로 추정). 그래서 평균 발열을 줄이려고 넣었다.
#
# CPU로 돌리기(--device cpu): 이 노트북은 GPU 냉각이 약해서(45W 부하에서 18초 만에 86°C), GPU 대신 CPU로 돌릴 수 있게 했다.
# UDIS2 원본 코드에는 GPU가 없을 때를 생각하지 않은 .cuda() 호출이 섞여 있다. 원본은 고치지 않고, 여기서
#   - CUDA_VISIBLE_DEVICES="" 로 GPU를 안 보이게 하고 (torch.cuda.is_available() 이 False 가 된다)
#   - .cuda() 를 "아무것도 안 함"으로 바꾸고
#   - GPU에서 저장된 가중치를 CPU로 읽도록 torch.load 의 map_location 을 cpu 로 정한다.
# 계산 내용은 같고 실행 장치만 다르다(부동소수점 연산 순서 차이로 아주 작은 수치 차이는 있을 수 있다).
STAGE_RUNNER = r"""
import sys, time, runpy, functools, torch
throttle = float(sys.argv[1]) / 1000.0
sys.argv = ['test_other.py'] + sys.argv[2:]
if not torch.cuda.is_available():
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.load = functools.partial(torch.load, map_location='cpu')
    print(f'[STAGE] device=cpu threads={torch.get_num_threads()}', flush=True)
if throttle > 0:
    _step = torch.optim.Adam.step
    def _slow_step(self, *a, **k):
        out = _step(self, *a, **k)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        time.sleep(throttle)
        return out
    torch.optim.Adam.step = _slow_step
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
t = time.time()
runpy.run_path('test_other.py', run_name='__main__')
peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
print(f'[STAGE] seconds={time.time() - t:.1f} peak_gpu_GiB={peak:.2f}')
"""


def gpu_status() -> tuple[float, float]:
    """nvidia-smi 로 GPU 온도(°C)와 전력(W)을 읽는다. 읽지 못하면 (0, 0)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        temp, power = (float(v) for v in out.split(","))
        return temp, power
    except Exception:
        return 0.0, 0.0


def run_stage(stage_dir: Path, args: list[str], log_path: Path, temp_limit: float, throttle_ms: float,
              device: str = "cuda") -> dict:
    """UDIS2 의 한 단계(test_other.py)를 실행하고 시간, GPU 최대 메모리, 최고 온도·전력을 돌려준다.

    실행하는 동안 1초마다 GPU 온도를 보고, temp_limit 에 닿으면 그 자리에서 프로그램을 끝낸다(온도 감시).
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1")      # 진행 상황이 로그 파일에 바로 쓰이게
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""              # GPU 를 안 보이게 한다
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-c", STAGE_RUNNER, str(throttle_ms), *args], cwd=stage_dir, env=env,
                            stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    max_temp = max_power = 0.0
    stopped_hot = False
    # 온도·전력 기록: PC 가 갑자기 꺼져도 남도록 1초마다 파일에 바로 써 넣는다
    gpu_log = open(log_path.with_suffix(".gpu.csv"), "w", encoding="utf-8", buffering=1)
    gpu_log.write("seconds,temp_C,power_W\n")
    started = time.time()
    while proc.poll() is None:
        temp, power = gpu_status()
        max_temp, max_power = max(max_temp, temp), max(max_power, power)
        gpu_log.write(f"{time.time() - started:.1f},{temp:.0f},{power:.1f}\n")
        gpu_log.flush()
        if temp >= temp_limit:
            proc.kill()
            stopped_hot = True
            break
        time.sleep(1.0)
    proc.wait()
    log.close()
    gpu_log.close()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if stopped_hot:
        raise SystemExit(f"{stage_dir.parent.name} 단계 중단: GPU {max_temp:.0f}°C 가 한도 {temp_limit:.0f}°C 에 닿음 (로그: {log_path})")
    if proc.returncode != 0:
        raise SystemExit(f"{stage_dir.parent.name} 단계 실패 (로그: {log_path})\n{text[-2000:]}")
    m = re.search(r"\[STAGE\] seconds=([\d.]+) peak_gpu_GiB=([\d.]+)", text)
    iters = re.findall(r"Iteration\[(\d+)/(\d+)\]", text)
    return {"seconds": float(m.group(1)), "peak_gpu_GiB": float(m.group(2)),
            "iterations_run": int(iters[-1][0]) if iters else None,
            "max_gpu_temp_C": max_temp, "max_gpu_power_W": max_power}


def main():
    parser = argparse.ArgumentParser(description="UDIS++ 두 장 스티칭 실행")
    parser.add_argument("img1", help="기준 영상 (UDIS2 의 input1)")
    parser.add_argument("img2", help="맞춰 붙일 영상 (UDIS2 의 input2)")
    parser.add_argument("--out", required=True, help="결과 폴더")
    parser.add_argument("--scale", type=float, default=1.0, help="입력을 이 비율로 줄여서 넣는다 (GPU 메모리 절약)")
    parser.add_argument("--max-iter", type=int, default=50, help="쌍마다 미세조정 최대 횟수 (공식 기본값 50)")
    parser.add_argument("--udis-root", default=str(DEFAULT_UDIS))
    parser.add_argument("--temp-limit", type=float, default=86.0, help="GPU 온도가 이 값(°C)에 닿으면 즉시 중단")
    parser.add_argument("--throttle-ms", type=float, default=300.0, help="미세조정 한 번마다 쉬는 시간(ms). 0이면 쉬지 않음")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="cpu 로 하면 GPU 를 쓰지 않는다 (GPU 발열이 문제일 때). 대신 몇 배 느리다")
    args = parser.parse_args()
    if args.device == "cpu":
        args.throttle_ms = 0.0     # CPU 실행에서는 GPU 발열을 줄이려는 쉬기가 필요 없다

    # 시작 전 확인: GPU 가 이미 뜨거우면 시작하지 않는다.
    # CPU 로 돌릴 때도 본다: 이 노트북은 CPU 와 GPU 가 방열판을 같이 써서, CPU 부하로도 GPU 온도가 오른다.
    temp, _ = gpu_status()
    if temp >= args.temp_limit - 8:
        raise SystemExit(f"시작 전 GPU 가 이미 {temp:.0f}°C 입니다. 식힌 뒤 다시 실행하세요 (한도 {args.temp_limit:.0f}°C)")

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
                      "--max_iter", str(args.max_iter)], out / "log_warp.txt", args.temp_limit, args.throttle_ms,
                     args.device)
    comp = run_stage(udis / "Composition" / "Codes", ["--path", path_arg], out / "log_composition.txt",
                     args.temp_limit, 0.0, args.device)

    record = {
        "img1": str(Path(args.img1).resolve()), "img2": str(Path(args.img2).resolve()),
        "input_size": sizes, "scale": args.scale, "max_iter": args.max_iter,
        "device": args.device, "throttle_ms": args.throttle_ms, "temp_limit_C": args.temp_limit,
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
