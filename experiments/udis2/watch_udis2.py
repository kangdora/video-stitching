"""
experiments/udis2/watch_udis2.py — 돌고 있는 UDIS++ 실행을 실시간으로 본다 (한 줄 = 미세조정 한 번)

run_udis2.py 가 쓰는 결과 폴더의 파일을 따라 읽는다.
  log_warp.txt / log_composition.txt : UDIS2 가 찍는 진행 상황 (미세조정 회차, 손실)
  log_warp.gpu.csv                    : 1초마다의 온도 기록 (GPU, 메인보드 쪽, CPU 성능 비율)
  progress-NNN.jpg                    : 5회마다 저장되는 중간 결과

 사용법:  python experiments/udis2/watch_udis2.py experiments/udis2/results/<결과 폴더>
          (Ctrl+C 로 끝낸다. 실행이 끝나도 자동으로 멈추지 않는다)
"""

import re
import sys
import time
from pathlib import Path

out = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
ITER = re.compile(r"Iteration\[(\d+)/(\d+)\] Total Loss: ([\d.]+)")


def last_temps():
    """온도 기록의 마지막 줄 → 'GPU 77°C  보드 45°C  CPU성능 98%  사용률 30%'"""
    for name in ("log_composition.gpu.csv", "log_warp.gpu.csv"):
        path = out / name
        if path.exists():
            lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            if len(lines) > 1:
                v = lines[-1].split(",")
                text = f"GPU {v[1]}°C"
                if len(v) >= 8 and v[3]:
                    text += f"  보드 {v[3]}°C  CPU성능 {v[6]}%  사용률 {v[7]}%"
                    if v[4] != "100" or v[5] != "0":
                        text += f"  ※열 제한 passive {v[4]} throttle {v[5]}"
                return text
    return ""


def follow(path: Path):
    """파일에 새로 붙는 줄을 하나씩 돌려준다 (파일이 아직 없으면 생길 때까지 기다린다)."""
    while not path.exists():
        time.sleep(0.5)
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            line = f.readline()
            if line:
                yield line.rstrip()
            else:
                yield None


print(f"보는 중: {out}  (Ctrl+C 로 끝)")
seen_progress = set()
first_loss = None
last_t = start = time.time()
stage = "warp"
lines = follow(out / "log_warp.txt")
while True:
    line = next(lines)
    if line is None:
        run_txt = out.parent / (out.name + ".run.txt")       # run_udis2.py 의 마지막 안내(중단 이유, 결과 위치)
        if run_txt.exists():
            for msg in run_txt.read_text(encoding="utf-8", errors="replace").splitlines():
                if ("중단" in msg or msg.startswith("결과:")) and msg not in seen_progress:
                    seen_progress.add(msg)
                    print(f"── {msg}")
        for p in sorted(out.glob("progress-*.jpg")):
            if p.name not in seen_progress:
                seen_progress.add(p.name)
                print(f"   └ 중간 결과 저장: {p.name}")
        if stage == "warp" and (out / "log_composition.txt").exists():
            stage = "composition"
            print("── Warp 끝 → Composition(이음새 정하기) 시작 ──")
            lines = follow(out / "log_composition.txt")
        time.sleep(0.5)
        continue
    m = ITER.search(line)
    now = time.time()
    if m:
        i, n, loss = int(m.group(1)), int(m.group(2)), float(m.group(3))
        first_loss = first_loss or loss
        print(f"[{time.strftime('%H:%M:%S')}] 미세조정 {i:2d}/{n}  손실 {loss:.4f} (처음 대비 {100 * (loss / first_loss - 1):+5.1f}%)  "
              f"이번 {now - last_t:4.1f}초  {last_temps()}", flush=True)
        last_t = now
    elif "load model" in line or "start iteration" in line or "end iteration" in line or line.startswith("[STAGE]"):
        print(f"[{time.strftime('%H:%M:%S')}] {line}  {last_temps()}", flush=True)
    elif "Error" in line or "Traceback" in line or "단계" in line:
        print(line, flush=True)
