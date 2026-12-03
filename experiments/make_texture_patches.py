"""
experiments/make_texture_patches.py — 정렬(캘리브레이션)을 돕는 무늬 종이 3장(PDF)을 만든다

 왜 필요한가
    스티칭 정렬은 이웃 카메라가 함께 보는 곳에서 "같은 점"(특징점)을 찾아 맞춘다. 2026-12-03 다시 조립한 리그에서
    가운데 줄과 아랫줄이 함께 보는 띠가 판의 "우수상" 큰 글씨 높이였다. 큰 글씨는 매끈하고 "우수"가 판에 두 번 나와
    짝을 찾지 못했다(가운데-아랫줄 3쌍 실패). 그 띠에 무늬 종이를 붙이면 짝이 많이 생긴다.

 무늬
    - 반복이 없어야 한다(같은 무늬가 여러 곳에 있으면 엉뚱한 짝이 생긴다). 그래서 무작위로 만들고, 세 장의 무늬도 모두 다르게 한다.
    - 크기가 여러 가지여야 한다. 정렬 프로그램은 영상을 줄여서도 찾으므로 2~15mm 크기의 검은 얼룩과 무작위 글자를 섞는다.
      (1.1m 거리에서 원본 영상 1픽셀 ≈ 0.1mm, 1/3 로 줄이면 ≈ 0.3mm)
    - 검정/흰색만 쓴다(대비가 커야 흐려도 잡힌다).

 실행:  python experiments/make_texture_patches.py   → experiments/targets/texture_patches_3.pdf (A4 가로 3쪽)
 인쇄:  배율은 아무래도 된다(크기를 재지 않는다). 세 장을 판의 "우수상" 높이에 왼쪽·가운데·오른쪽으로 평평하게 붙인다.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DPI = 300
PAGE_MM = (297.0, 210.0)            # A4 가로
PATCH_MM = (240.0, 160.0)           # 무늬를 채울 영역
PX_PER_MM = DPI / 25.4


def texture(seed: int, width: int, height: int) -> np.ndarray:
    """무작위 얼룩 + 무작위 글자. 0 = 검정, 255 = 흰색."""
    rng = np.random.default_rng(seed)
    field = np.zeros((height, width), np.float32)
    for sigma_mm, weight in ((1.2, 0.6), (3.0, 1.0), (7.0, 1.0)):       # 크기가 다른 세 단계의 얼룩
        noise = rng.standard_normal((height, width)).astype(np.float32)
        blur = cv2.GaussianBlur(noise, (0, 0), sigma_mm * PX_PER_MM)
        field += weight * blur / (blur.std() + 1e-6)
    image = np.where(field > 0, 255, 0).astype(np.uint8)
    # 무작위 글자와 숫자 (크기 4~16mm, 굵기 여러 가지). 흰 바탕 위 검은 글자가 되도록 흰 상자를 먼저 깐다
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    for _ in range(60):
        size_mm = rng.uniform(4, 16)
        text = "".join(rng.choice(list(alphabet), size=rng.integers(2, 5)))
        scale = size_mm * PX_PER_MM / 22.0
        thick = max(2, int(scale * rng.uniform(1.5, 3.0)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x, y = int(rng.uniform(0, width - tw)), int(rng.uniform(th, height))
        pad = int(1.5 * PX_PER_MM)
        cv2.rectangle(image, (x - pad, y - th - pad), (x + tw + pad, y + pad), 255, -1)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, thick, cv2.LINE_AA)
    return image


def page(seed: int, label: str) -> Image.Image:
    pw, ph = (int(round(v * PX_PER_MM)) for v in PAGE_MM)
    tw, th = (int(round(v * PX_PER_MM)) for v in PATCH_MM)
    canvas = np.full((ph, pw), 255, np.uint8)
    x0, y0 = (pw - tw) // 2, (ph - th) // 2
    canvas[y0:y0 + th, x0:x0 + tw] = texture(seed, tw, th)
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + tw + 2, y0 + th + 2), 0, 3)
    cv2.putText(canvas, f"texture patch {label}  (for calibration: tape flat on the board, any print scale)",
                (x0, y0 - int(6 * PX_PER_MM)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3, cv2.LINE_AA)
    return Image.fromarray(canvas)


def main():
    parser = argparse.ArgumentParser(description="정렬을 돕는 무늬 종이 3장 (PDF)")
    parser.add_argument("--out", default="experiments/targets/texture_patches_3.pdf")
    args = parser.parse_args()
    pages = [page(seed, label) for seed, label in ((101, "A (left)"), (202, "B (center)"), (303, "C (right)"))]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(args.out, save_all=True, append_images=pages[1:], resolution=DPI)
    for p, label in zip(pages, "ABC"):
        p.resize((p.width // 4, p.height // 4)).save(Path(args.out).with_name(f"texture_patch_{label}_preview.png"))
    print(f"저장 → {args.out} (A4 가로 3쪽, 무늬 {PATCH_MM[0]:g}x{PATCH_MM[1]:g}mm)")


if __name__ == "__main__":
    main()
