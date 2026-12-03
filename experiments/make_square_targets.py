"""
make_square_targets.py — 1x4 카메라 실험용 인쇄 표적: 한 변 4cm 정사각형 4개를 A4 한 장에 놓은 PDF 를 만든다

 왜 직접 만드는가
    인쇄한 표적은 "크기가 정확해야" 쓸모가 있다(크기를 아는 물체로 거리와 축척을 확인하므로).
    그림 파일(PNG)은 인쇄 프로그램이 제멋대로 늘리거나 줄이기 쉽다. PDF 에 mm 단위로 직접 사각형을 그리면
    "실제 크기(100%)"로 인쇄했을 때 치수가 그대로 나온다. (그래도 프린터에 따라 몇 % 달라질 수 있어서 확인용 눈금을 함께 넣는다.
    지난번 체커보드는 100% 로 인쇄했는데 96% 로 나왔다.)

 1쪽: ArUco 표식 4개 (ID 0~3, 사전 DICT_4X4_50, 한 변 40mm)
    ArUco 표식은 검은 테두리 안에 흑백 칸 무늬가 있는 정사각형이다. 무늬가 번호(ID)를 나타내서
    영상에서 자동으로 찾을 수 있고(cv2.aruco.ArucoDetector), 네 꼭짓점의 위치가 정확히 나온다.
    크기(40mm)를 알고 있으므로 꼭짓점 네 개만으로 "카메라에서 표식까지의 거리와 방향"을 계산할 수 있다(cv2.solvePnP).
    안쪽에 무늬가 있어서 두 카메라 영상을 비교해 깊이를 구하는 데에도 유리하다(무늬 없는 면은 깊이를 구할 수 없다).
 2쪽: 속이 꽉 찬 검은 정사각형 4개 (같은 자리, 같은 크기)
    단순한 사각형이 필요할 때 쓴다. 안쪽에 무늬가 없으므로 깊이는 테두리에서만 구해진다.

 배치: A4 가로, 정사각형 4개를 한 줄로. 정사각형 사이 간격 20mm (중심 간격 60mm). 잘라서 따로 놓아도 된다(가위선 표시).

 실행
    python experiments/make_square_targets.py                      # → experiments/targets/squares_4cm_x4.pdf
    python experiments/make_square_targets.py --size 40 --gap 20   # 한 변과 간격(mm)을 바꿀 때
 인쇄: 반드시 "실제 크기" 또는 "100%" (용지에 맞춤 금지). 인쇄 후 아래쪽 눈금(100mm)과 정사각형 한 변을 자로 재서 확인한다.
"""

import argparse
import zlib
from pathlib import Path

import cv2

MM = 72.0 / 25.4                 # PDF 의 길이 단위는 포인트(1/72 인치). 1mm = 2.8346 포인트
PAGE_W, PAGE_H = 297.0, 210.0    # A4 가로 (mm)


class Page:
    """PDF 한 쪽에 그릴 내용을 모은다. 좌표는 mm, 원점은 왼쪽 위 (PDF 원래 좌표는 왼쪽 아래가 원점이라 안에서 뒤집는다)."""

    def __init__(self):
        self.ops = []

    def rect(self, x, y, w, h, gray=0.0):
        """속이 찬 사각형. gray: 0 = 검정, 1 = 흰색"""
        self.ops.append(f"{gray:.3f} g {x * MM:.3f} {(PAGE_H - y - h) * MM:.3f} {w * MM:.3f} {h * MM:.3f} re f")

    def line(self, x0, y0, x1, y1, width=0.2, gray=0.0, dash=False):
        """선. width = 굵기(mm), dash = 점선 여부"""
        pattern = "[3 3] 0 d" if dash else "[] 0 d"
        self.ops.append(f"{gray:.3f} G {width * MM:.3f} w {pattern} {x0 * MM:.3f} {(PAGE_H - y0) * MM:.3f} m "
                        f"{x1 * MM:.3f} {(PAGE_H - y1) * MM:.3f} l S")

    def text(self, x, y, string, size=9):
        """글자(영문·숫자만. PDF 기본 글꼴 Helvetica 에는 한글이 없다). (x, y) = 글자 밑줄의 왼쪽 끝, size = 포인트"""
        safe = string.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.ops.append(f"0 g BT /F1 {size} Tf {x * MM:.3f} {(PAGE_H - y) * MM:.3f} Td ({safe}) Tj ET")


def write_pdf(path: Path, pages: list[Page]):
    """아주 작은 PDF 작성기: 사각형·선·글자만 있는 쪽들을 파일로 쓴다.

    PDF 는 번호가 붙은 "객체"들의 목록이다: 1 = 문서, 2 = 쪽 목록, 3 = 글꼴, 그 뒤로 쪽마다 (쪽 객체, 내용 객체) 두 개씩.
    파일 끝의 xref 표에 각 객체가 파일의 몇 번째 바이트에서 시작하는지를 적어야 PDF 프로그램이 읽을 수 있다.
    """
    objects = []
    kids = " ".join(f"{4 + 2 * n} 0 R" for n in range(len(pages)))
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for n, page in enumerate(pages):
        stream = zlib.compress("\n".join(page.ops).encode("ascii"))
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W * MM:.3f} {PAGE_H * MM:.3f}] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * n} 0 R >>")
        objects.append((f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode("ascii"), stream, b"\nendstream"))

    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n".encode("ascii")
        if isinstance(obj, tuple):
            for part in obj:
                data += part
        else:
            data += obj.encode("ascii")
        data += b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    for offset in offsets:
        data += f"{offset:010d} 00000 n \n".encode("ascii")
    data += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(data))


def frame(page: Page, title: str, size: float, gap: float, positions: list[float], top: float):
    """두 쪽에 공통인 것: 제목, 가위선, 치수 표시, 인쇄 배율 확인용 눈금."""
    page.text(15, 14, title, 12)
    page.text(15, 20, "Print at 100% (actual size). Do NOT use 'fit to page'. Then check the sizes below with a ruler.", 9)
    for k, x in enumerate(positions):
        # 가위선: 정사각형 둘레에 8mm 여백을 둔 점선 사각형 (ArUco 는 둘레에 흰 여백이 있어야 잘 찾는다)
        m = 8.0
        for x0, y0, x1, y1 in ((x - m, top - m, x + size + m, top - m), (x + size + m, top - m, x + size + m, top + size + m),
                               (x + size + m, top + size + m, x - m, top + size + m), (x - m, top + size + m, x - m, top - m)):
            page.line(x0, y0, x1, y1, 0.15, 0.6, dash=True)
        page.text(x, top + size + 14, f"No. {k}   {size:g} x {size:g} mm", 9)
    # 치수선: 첫 정사각형의 한 변, 그리고 이웃한 정사각형의 중심 간격
    y = top - 14
    page.line(positions[0], y, positions[0] + size, y, 0.2)
    for x in (positions[0], positions[0] + size):
        page.line(x, y - 1.5, x, y + 1.5, 0.2)
    page.text(positions[0] + size / 2 - 5, y - 2, f"{size:g} mm", 8)
    if len(positions) > 1:
        a, b = positions[0] + size / 2, positions[1] + size / 2
        y2 = top + size + 22
        page.line(a, y2, b, y2, 0.2)
        for x in (a, b):
            page.line(x, y2 - 1.5, x, y2 + 1.5, 0.2)
        page.text((a + b) / 2 - 16, y2 + 5, f"center to center {size + gap:g} mm", 8)
    # 인쇄 배율 확인용 눈금: 정확히 100mm 인 선에 10mm 마다 눈금
    x0, y0 = 15.0, PAGE_H - 22.0
    page.line(x0, y0, x0 + 100, y0, 0.25)
    for k in range(11):
        page.line(x0 + 10 * k, y0 - (3 if k % 5 == 0 else 1.8), x0 + 10 * k, y0, 0.25)
    page.text(x0, y0 + 5, "Scale check: this line must measure exactly 100 mm (ticks every 10 mm).", 9)


def main():
    parser = argparse.ArgumentParser(description="인쇄용 표적: 한 변 4cm 정사각형 4개 (ArUco / 검은 사각형)")
    parser.add_argument("--out", default="experiments/targets/squares_4cm_x4.pdf")
    parser.add_argument("--size", type=float, default=40.0, help="정사각형 한 변 mm")
    parser.add_argument("--gap", type=float, default=20.0, help="정사각형 사이 간격 mm")
    parser.add_argument("--count", type=int, default=4, help="정사각형 개수")
    parser.add_argument("--print-scale", type=float, default=1.0,
                        help="이 프린터가 실제로 찍는 배율 (예: 0.96). 쪽 전체를 1/배율 만큼 미리 키워서, 인쇄하면 적힌 치수대로 나오게 한다")
    args = parser.parse_args()

    total = args.count * args.size + (args.count - 1) * args.gap
    if total > PAGE_W - 30:
        raise SystemExit(f"한 줄의 길이 {total:g}mm 가 A4 가로(여백 제외 {PAGE_W - 30:g}mm)를 넘습니다. --size 나 --gap 을 줄이세요.")
    left = (PAGE_W - total) / 2
    positions = [left + k * (args.size + args.gap) for k in range(args.count)]
    top = (PAGE_H - args.size) / 2 - 5

    # 1쪽: ArUco 표식. 표식 그림을 "칸 수 x 칸 수" 픽셀로 받아서(6x6 = 테두리 1칸 + 무늬 4칸 + 테두리 1칸) 검은 칸마다 사각형을 그린다
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cells = 6
    first = Page()
    frame(first, f"ArUco markers (DICT_4X4_50, ID 0-{args.count - 1}), side {args.size:g} mm", args.size, args.gap, positions, top)
    for k, x in enumerate(positions):
        bits = cv2.aruco.generateImageMarker(dictionary, k, cells)     # [6, 6] 배열, 0 = 검정, 255 = 흰색
        cell = args.size / cells
        first.rect(x, top, args.size, args.size, 0.0)                   # 전체를 검게 칠하고
        for r in range(cells):
            for c in range(cells):
                if bits[r, c] > 127:                                    # 흰 칸만 흰색으로 덮는다 (칸 사이에 실금이 생기지 않게)
                    first.rect(x + c * cell, top + r * cell, cell, cell, 1.0)
    # 2쪽: 속이 찬 검은 정사각형
    second = Page()
    frame(second, f"Solid squares, side {args.size:g} mm", args.size, args.gap, positions, top)
    for x in positions:
        second.rect(x, top, args.size, args.size, 0.0)

    if args.print_scale != 1.0:
        # 쪽 가운데를 중심으로 전체를 s 배 키운다 (PDF 변환 행렬 cm). 글자·선·사각형이 모두 같이 커진다.
        # 2026-12-03: 이 PC → PDF → 연구실 프린터 경로로 체커보드를 "100%" 인쇄했더니 96%(150mm → 144mm)로 나왔다.
        s = 1.0 / args.print_scale
        cx, cy = PAGE_W * MM / 2, PAGE_H * MM / 2
        for page in (first, second):
            page.text(15, 26, f"Pre-enlarged x{s:.4f} for a printer that prints at {args.print_scale * 100:g}%. "
                              "Print exactly as before; sizes then come out as labeled.", 8)
            page.ops = [f"q {s:.6f} 0 0 {s:.6f} {(1 - s) * cx:.3f} {(1 - s) * cy:.3f} cm"] + page.ops + ["Q"]

    write_pdf(Path(args.out), [first, second])
    print(f"저장 → {args.out}  (A4 가로 2쪽: 1쪽 ArUco 표식 {args.count}개, 2쪽 검은 정사각형 {args.count}개, 한 변 {args.size:g}mm, 중심 간격 {args.size + args.gap:g}mm)")


if __name__ == "__main__":
    main()
