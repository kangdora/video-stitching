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
import os, sys, time, runpy, functools, torch
throttle = float(sys.argv[1]) / 1000.0
sys.argv = ['test_other.py'] + sys.argv[2:]
if os.environ.get('UDIS_DEVICE') == 'cpu':
    # UDIS2 의 test_other.py 는 실행 중에 CUDA_VISIBLE_DEVICES 를 '0' 으로 다시 정한다.
    # 그래도 GPU 를 절대 안 쓰도록 "GPU 없음"으로 못 박고, .cuda() 를 아무것도 안 하게 바꾼다.
    torch.cuda.is_available = lambda: False
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.load = functools.partial(torch.load, map_location='cpu')
    torch.set_num_threads(int(os.environ.get('UDIS_THREADS', '8')))
    # 아주 작은 수(비정규 부동소수점, 1e-38 미만)를 0 으로 처리한다. 실제 사진처럼 평평한 면이 넓으면 역전파에서 이런 수가 많이 생기고,
    # CPU 는 그 계산이 수십 배 느리다(GPU 는 원래 0 으로 처리). 결과는 사실상 같다.
    if os.environ.get('UDIS_FLUSH_DENORMAL', '1') == '1':
        print(f'[STAGE] flush_denormal={torch.set_flush_denormal(True)}', flush=True)
    print(f'[STAGE] device=cpu threads={torch.get_num_threads()}', flush=True)
_step = torch.optim.Adam.step
_t0 = time.time()
def _logged_step(self, *a, **k):
    out = _step(self, *a, **k)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f'[STEP] t={time.time() - _t0:.1f}', flush=True)
    if throttle > 0:
        time.sleep(throttle)          # 미세조정 한 번마다 쉬어서 평균 발열을 낮춘다 (계산 결과는 같다)
    return out
torch.optim.Adam.step = _logged_step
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


# CPU 쪽 감시. CPU 패키지 온도는 별도 드라이버 없이는 읽을 수 없어서, Windows 가 주는 값으로 본다.
#   zone_C   : 메인보드 쪽(EC) 온도 센서 \_SB.PC00.LPCB.EC0.TZRZ (°C). 쉬는 상태 약 45°C
#   passive  : 열 때문에 Windows 가 CPU 를 묶어 두는 정도(100 = 제한 없음, 낮을수록 강하게 제한). 모든 열 영역 중 최소값
#   throttle : 열 영역의 ThrottleReasons (0 = 없음)
#   perf     : CPU 성능 비율(기본 클럭 대비 %, 터보면 100 이상). 부하 중에 크게 떨어지면 클럭 저하
#   util     : CPU 사용률(%)
CPU_SAMPLER = r"""
while ($true) {
  $z = Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation
  $p = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -Filter "Name='_Total'"
  $ec = ($z | Where-Object { $_.Name -like '*EC0*' } | Select-Object -First 1).Temperature
  if (-not $ec) { $ec = ($z | Measure-Object Temperature -Maximum).Maximum }
  $pl = ($z | Measure-Object PercentPassiveLimit -Minimum).Minimum
  $tr = ($z | Measure-Object ThrottleReasons -Maximum).Maximum
  "{0},{1},{2},{3},{4}" -f ([int]$ec - 273), $pl, $tr, $p.PercentProcessorPerformance, $p.PercentProcessorUtility
  Start-Sleep -Seconds 2
}
"""


class CpuMonitor:
    """PowerShell 을 하나 띄워 2초마다 CPU 쪽 값을 받는다. latest 에 가장 최근 값이 들어 있다."""

    def __init__(self):
        import threading
        self.latest = None
        self.proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", CPU_SAMPLER], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                zone, passive, throttle, perf, util = (float(v) for v in line.strip().split(","))
                self.latest = {"zone_C": zone, "passive": passive, "throttle": throttle, "perf": perf, "util": util}
            except ValueError:
                pass

    def close(self):
        self.proc.kill()


def run_stage(stage_dir: Path, args: list[str], log_path: Path, temp_limit: float, throttle_ms: float,
              device: str = "cuda", threads: int = 8, zone_limit: float = 85.0, min_perf: float = 50.0) -> dict:
    """UDIS2 의 한 단계(test_other.py)를 실행하고 시간, GPU 최대 메모리, 최고 온도·전력을 돌려준다.

    실행하는 동안 1초마다 GPU 온도를 보고, temp_limit 에 닿으면 그 자리에서 프로그램을 끝낸다(온도 감시).
    CPU 로 돌릴 때는 CPU 쪽도 본다: 메인보드 쪽 온도가 zone_limit 에 닿거나, Windows 가 열 때문에 CPU 를 묶기 시작하거나
    (passive < 100, throttle != 0), CPU 사용률이 높은데 성능 비율이 min_perf % 아래로 10초 넘게 떨어지면(클럭 저하) 멈춘다.
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1")      # 진행 상황이 로그 파일에 바로 쓰이게
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""              # GPU 를 안 보이게 한다
        env["UDIS_DEVICE"] = "cpu"
        env["UDIS_THREADS"] = str(threads)
        env["OMP_NUM_THREADS"] = str(threads)
    cpu = CpuMonitor() if device == "cpu" else None
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-c", STAGE_RUNNER, str(throttle_ms), *args], cwd=stage_dir, env=env,
                            stdout=log, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    max_temp = max_power = 0.0
    stopped_hot = None
    cpu_seen = []
    low_perf_since = None
    # 온도·전력 기록: PC 가 갑자기 꺼져도 남도록 1초마다 파일에 바로 써 넣는다
    gpu_log = open(log_path.with_suffix(".gpu.csv"), "w", encoding="utf-8", buffering=1)
    gpu_log.write("seconds,gpu_temp_C,gpu_power_W,zone_C,passive,throttle,cpu_perf,cpu_util\n")
    started = time.time()
    while proc.poll() is None:
        temp, power = gpu_status()
        max_temp, max_power = max(max_temp, temp), max(max_power, power)
        c = cpu.latest if cpu else None
        if c:
            cpu_seen.append(c)
        cols = (f",{c['zone_C']:.0f},{c['passive']:.0f},{c['throttle']:.0f},{c['perf']:.0f},{c['util']:.0f}"
                if c else ",,,,,")
        gpu_log.write(f"{time.time() - started:.1f},{temp:.0f},{power:.1f}{cols}\n")
        gpu_log.flush()
        if temp >= temp_limit:
            stopped_hot = f"GPU {temp:.0f}°C 가 한도 {temp_limit:.0f}°C 에 닿음"
        elif c and c["zone_C"] >= zone_limit:
            stopped_hot = f"메인보드 쪽 온도 {c['zone_C']:.0f}°C 가 한도 {zone_limit:.0f}°C 에 닿음"
        elif c and (c["passive"] < 100 or c["throttle"] != 0):
            stopped_hot = f"Windows 가 열 때문에 CPU 를 제한하기 시작함 (passive {c['passive']:.0f}, throttle {c['throttle']:.0f})"
        elif c and c["util"] > 50 and c["perf"] < min_perf:
            low_perf_since = low_perf_since or time.time()
            if time.time() - low_perf_since > 10:
                stopped_hot = f"CPU 성능 비율이 {c['perf']:.0f}% 로 10초 넘게 떨어짐 (클럭 저하, 한도 {min_perf:.0f}%)"
        else:
            low_perf_since = None
        if stopped_hot:
            proc.kill()
            break
        time.sleep(1.0)
    proc.wait()
    log.close()
    gpu_log.close()
    if cpu:
        cpu.close()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    iters = re.findall(r"Iteration\[(\d+)/(\d+)\]", text)
    if not stopped_hot and proc.returncode != 0:
        raise SystemExit(f"{stage_dir.parent.name} 단계 실패 (로그: {log_path})\n{text[-2000:]}")
    m = re.search(r"\[STAGE\] seconds=([\d.]+) peak_gpu_GiB=([\d.]+)", text)
    steps = [float(s) for s in re.findall(r"\[STEP\] t=([\d.]+)", text)]
    # 열 한도로 멈춘 경우에도 그때까지의 조건을 그대로 돌려준다 (stopped 에 이유)
    result = {"stopped": stopped_hot,
              "seconds": float(m.group(1)) if m else round(time.time() - started, 1),
              "peak_gpu_GiB": float(m.group(2)) if m else 0.0,
              "iterations_run": int(iters[-1][0]) if iters else None,
              "seconds_per_iteration": round((steps[-1] - steps[0]) / (len(steps) - 1), 2) if len(steps) > 1 else None,
              "max_gpu_temp_C": max_temp, "max_gpu_power_W": max_power}
    if cpu_seen:
        result.update({"zone_temp_C_range": [min(c["zone_C"] for c in cpu_seen), max(c["zone_C"] for c in cpu_seen)],
                       "cpu_perf_percent_range": [min(c["perf"] for c in cpu_seen), max(c["perf"] for c in cpu_seen)],
                       "cpu_util_percent_max": max(c["util"] for c in cpu_seen),
                       "passive_limit_min": min(c["passive"] for c in cpu_seen)})
    return result


def plot_loss(out: Path):
    """loss.csv(미세조정 회차, 손실) 를 loss.png 그래프로 그린다."""
    path = out / "loss.csv"
    if not path.exists():
        return
    rows = [line.split(",") for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = [int(r[0]) for r in rows], [float(r[1]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=120)
    ax.plot(x, y, marker="o", markersize=3, color="#2a6fdb")
    ax.set_xlabel("fine-tuning iteration")
    ax.set_ylabel("warp loss (cal_lp_loss2)")
    ax.set_title(f"UDIS++ iterative warp adaptation: {y[0]:.4f} -> {y[-1]:.4f} ({len(y)} iters)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "loss.png")
    plt.close(fig)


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
    parser.add_argument("--threads", type=int, default=8, help="CPU 로 돌릴 때 쓸 스레드 수 (적을수록 느리지만 덜 뜨겁다)")
    parser.add_argument("--zone-limit", type=float, default=85.0, help="CPU 로 돌릴 때 메인보드 쪽 온도 한도(°C)")
    parser.add_argument("--min-perf", type=float, default=50.0, help="CPU 성능 비율이 이 % 아래로 10초 넘게 떨어지면 멈춘다")
    parser.add_argument("--save-every", type=int, default=5,
                        help="미세조정 이 횟수마다 중간 결과(progress-NNN.jpg, warp1/2, mask1/2)를 저장한다. 손실은 매번 loss.csv 에")
    parser.add_argument("--composition-only", action="store_true",
                        help="Warp 는 건너뛰고, 결과 폴더에 있는 (마지막으로 저장된) warp1/2·mask1/2 로 Composition 만 돌린다")
    args = parser.parse_args()
    if args.device == "cpu" and "--throttle-ms" not in sys.argv:
        args.throttle_ms = 1000.0  # CPU: 미세조정 한 번마다 1초 쉰다 (노트북 열)

    # 시작 전 확인: GPU 가 이미 뜨거우면 시작하지 않는다.
    # CPU 로 돌릴 때도 본다: 이 노트북은 CPU 와 GPU 가 방열판을 같이 써서, CPU 부하로도 GPU 온도가 오른다.
    temp, _ = gpu_status()
    if temp >= args.temp_limit - (4 if args.device == "cpu" else 8):
        raise SystemExit(f"시작 전 GPU 가 이미 {temp:.0f}°C 입니다. 식힌 뒤 다시 실행하세요 (한도 {args.temp_limit:.0f}°C)")

    udis = Path(args.udis_root)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    path_arg = out.as_posix() + "/"       # UDIS2 코드는 경로 문자열 뒤에 파일 이름을 바로 붙인다
    previous = json.loads((out / "conditions.json").read_text(encoding="utf-8")) if (out / "conditions.json").exists() else {}
    if args.composition_only:
        if not (out / "warp1.jpg").exists():
            raise SystemExit(f"{out} 에 warp1.jpg 가 없습니다 (Warp 를 먼저 돌려야 합니다)")
        sizes, warp = previous.get("input_size"), previous.get("warp")
    else:
        # 지난 실행의 중간 결과를 지운다 (섞이지 않게)
        for pattern in ("loss.csv", "progress-*.jpg", "iter-*.jpg", "warp1.jpg", "warp2.jpg", "mask1.jpg", "mask2.jpg",
                        "warp_iteration.txt", "composition*.jpg", "learn_mask*.jpg", "loss.png"):
            for f in out.glob(pattern):
                f.unlink()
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
        warp = run_stage(udis / "Warp" / "Codes",
                         ["--path", path_arg, "--img1_name", "input1.png", "--img2_name", "input2.png",
                          "--max_iter", str(args.max_iter), "--save_every", str(args.save_every)],
                         out / "log_warp.txt", args.temp_limit, args.throttle_ms,
                         args.device, args.threads, args.zone_limit, args.min_perf)
        if not warp["stopped"]:
            (out / "warp_iteration.txt").write_text(str(warp["iterations_run"]), encoding="utf-8")
        plot_loss(out)
    comp = None
    if warp and warp.get("stopped") and not args.composition_only:
        print(f"Warp 단계 중단: {warp['stopped']}. 미세조정 {warp['iterations_run']}회까지. "
              f"마지막 중간 결과는 warp_iteration.txt 의 횟수 → --composition-only 로 이어서 합성할 수 있다")
    else:
        comp = run_stage(udis / "Composition" / "Codes", ["--path", path_arg], out / "log_composition.txt",
                         args.temp_limit, 0.0, args.device, args.threads, args.zone_limit, args.min_perf)

    record = {
        "img1": str(Path(args.img1).resolve()), "img2": str(Path(args.img2).resolve()),
        "input_size": sizes, "scale": args.scale, "max_iter": args.max_iter,
        "device": args.device, "threads": args.threads if args.device == "cpu" else None,
        "throttle_ms": args.throttle_ms, "temp_limit_C": args.temp_limit,
        "zone_limit_C": args.zone_limit if args.device == "cpu" else None,
        "save_every": args.save_every,
        "warp": warp, "composition": comp,
        "composition_used_warp_iteration": ((out / "warp_iteration.txt").read_text().strip()
                                            if comp and (out / "warp_iteration.txt").exists() else None),
        "udis2_commit": subprocess.run(["git", "-C", str(udis), "log", "-1", "--format=%h"],
                                       capture_output=True, text=True).stdout.strip(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "conditions.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=1))
    print(f"결과: {out / 'composition.jpg'}")


if __name__ == "__main__":
    main()
