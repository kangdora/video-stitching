"""
make_checkerboard.py — 카메라 보정용 "작은" 체커보드를 A4 한 장짜리 PDF 로 만든다 (1x4 리그용)

 왜 작은 체커보드가 필요한가
    1x4 리그(카메라 간격 약 60mm, 판까지 약 0.92m, 25mm 렌즈)에서는 카메라 한 대가 약 264 x 176mm 만 본다.
    양 끝의 두 카메라(간격 180mm)가 "함께" 보는 폭은 약 85mm 뿐이다.
    지난번에 쓴 체커보드(칸 14.4mm, 전체 144 x 101mm)는 이 폭에 들어가지 않아서 양 끝 쌍을 보정할 수 없다.
    칸 8mm 짜리(전체 80 x 56mm)는 세로로 세우면 폭이 56mm 라 네 대가 함께 보는 자리에 들어가고, 기울일 여유도 있다.

    작으면 좋은 점이 하나 더 있다. 이 렌즈는 조리개 F4 에서 초점이 맞는 깊이가 약 ±26mm 뿐인데(흐림 2픽셀 기준),
    144mm 짜리 판을 35도 기울이면 양 끝이 ±41mm 나 벗어나 흐려진다. 80mm 짜리는 ±23mm 라 초점 안에 든다.
    (칸 8mm 는 0.92m 거리에서 영상의 약 93픽셀이다. 모서리를 찾기에 충분히 크다.)

 무늬
    안쪽 모서리 9 x 6 개 = 칸 10 x 7 개 (depth_calibrate.py 의 기본값 --pattern 9x6 그대로).
    가로 칸 수와 세로 칸 수의 짝·홀이 달라서 판을 180도 돌려도 무늬가 달라 보인다(모서리 순서가 뒤집히지 않는다).

 실행
    python experiments/make_checkerboard.py                         # → experiments/targets/checkerboard_9x6_8mm.pdf
    python experiments/make_checkerboard.py --square 10 --out ...   # 칸 크기를 바꿀 때
    python experiments/make_checkerboard.py --print-scale 0.96      # 프린터가 96% 로 뽑는 것을 알 때: 그만큼 키워 그려서 실제 8mm 가 나오게

 인쇄와 사용
    "실제 크기(100%)"로 인쇄한다. 인쇄 후 칸 10개(가로 한 줄 전체)의 길이를 자로 재서 10으로 나눈 값을
    depth_calibrate.py 의 --square 에 넣는다 (설계값이 아니라 잰 값을 쓴다. 지난번에는 100% 로 뽑았는데 96% 가 나왔다).
    딱딱한 판(아크릴, 두꺼운 표지, 클립보드)에 평평하게 붙인다. 종이만 들고 찍으면 휘어서 오차가 생긴다.
"""

import argparse
from pathlib import Path

from make_square_targets import PAGE_H, PAGE_W, Page, write_pdf      # 같은 폴더의 작은 PDF 작성기를 그대로 쓴다


def main():
    parser = argparse.ArgumentParser(description="보정용 작은 체커보드 PDF (안쪽 모서리 9x6)")
    parser.add_argument("--out", default="experiments/targets/checkerboard_9x6_8mm.pdf")
    parser.add_argument("--square", type=float, default=8.0, help="칸 한 변 mm")
    parser.add_argument("--inner", default="9x6", help="안쪽 모서리 수 '가로x세로' (칸 수는 각각 +1)")
    parser.add_argument("--print-scale", type=float, default=1.0,
                        help="프린터가 실제로 뽑는 배율 (예: 0.96). 그만큼 미리 키워 그려서 인쇄물의 치수가 맞게 한다")
    args = parser.parse_args()

    inner_x, inner_y = (int(v) for v in args.inner.split("x"))
    cols, rows = inner_x + 1, inner_y + 1                 # 칸 수 = 안쪽 모서리 수 + 1
    k = 1.0 / args.print_scale                            # 그릴 때 곱하는 배율 (프린터가 줄이는 만큼 키운다)
    square = args.square * k
    width, height = cols * square, rows * square
    if width > PAGE_W - 40 or height > PAGE_H - 70:
        raise SystemExit(f"체커보드 {width:.0f} x {height:.0f}mm 가 A4 가로에 들어가지 않습니다. --square 를 줄이세요.")
    left, top = (PAGE_W - width) / 2, (PAGE_H - height) / 2 - 6

    page = Page()
    page.text(15, 14, f"Checkerboard {inner_x}x{inner_y} inner corners, square {args.square:g} mm "
                      f"(board {cols * args.square:g} x {rows * args.square:g} mm)", 12)
    page.text(15, 20, "Print at 100% (actual size). Glue on a rigid flat plate. Measure 10 squares with a ruler and use that value.", 9)
    if args.print_scale != 1.0:
        page.text(15, 26, f"Drawn {k:.4f}x larger to compensate a printer that prints at {args.print_scale * 100:g}%.", 9)

    # 무늬: (행 + 열)이 짝수인 칸을 검게. 칸 사이에 실금이 생기지 않게 칸을 하나씩 따로 그린다
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                page.rect(left + c * square, top + r * square, square, square, 0.0)

    # 가위선: 무늬 둘레에 칸 1.5개만큼의 흰 여백을 둔 점선 (흰 여백이 있어야 모서리를 잘 찾는다)
    m = 1.5 * square
    corners = ((left - m, top - m), (left + width + m, top - m), (left + width + m, top + height + m), (left - m, top + height + m))
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
        page.line(x0, y0, x1, y1, 0.15, 0.6, dash=True)

    # 치수선: 가로 한 줄 전체(칸 10개). 이 길이를 자로 재서 칸 수로 나눈 값을 쓴다
    y = top + height + m + 8
    page.line(left, y, left + width, y, 0.2)
    for x in (left, left + width):
        page.line(x, y - 1.5, x, y + 1.5, 0.2)
    page.text(left, y + 5, f"{cols} squares = {cols * args.square:g} mm  (measure this, divide by {cols})", 8)

    # 인쇄 배율 확인용 눈금: 정확히 100mm (보정 배율을 줬으면 인쇄물에서 100mm 가 되도록 키워 그린다)
    x0, y0 = 15.0, PAGE_H - 16.0
    page.line(x0, y0, x0 + 100 * k, y0, 0.25)
    for n in range(11):
        page.line(x0 + 10 * k * n, y0 - (3 if n % 5 == 0 else 1.8), x0 + 10 * k * n, y0, 0.25)
    page.text(x0, y0 + 5, "Scale check: this line must measure exactly 100 mm on the printout.", 9)

    write_pdf(Path(args.out), [page])
    print(f"저장 → {args.out}  (A4 가로 1쪽, 안쪽 모서리 {inner_x}x{inner_y}, 칸 {args.square:g}mm, 전체 {cols * args.square:g} x {rows * args.square:g}mm"
          f"{'' if args.print_scale == 1.0 else f', 인쇄 배율 {args.print_scale:g} 보정'})")


if __name__ == "__main__":
    main()
