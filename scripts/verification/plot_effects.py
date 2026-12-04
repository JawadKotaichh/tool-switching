"""Render the manuscript figure from the regenerated archived-results CSV."""
import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

LINES = {
    ("frozen_e11", "C0@4", "C3@1"): "E11  |  C0(4) vs. C3(1)",
    ("frozen_e11", "C0@1", "C3@1"): "E11  |  C0(1) vs. C3(1)",
    ("all_170", "C0@1", "C3@1"): "All 170  |  C0(1) vs. C3(1)",
    ("frozen_e11_repeat_median", "C0@4", "C3@1"): "E11 repeats  |  C0(4) vs. C3(1)",
    ("frozen_e11_repeat_median", "C0@1", "C3@1"): "E11 repeats  |  C0(1) vs. C3(1)",
}


def render(data, destination):
    rows = {(r["comparison"], r["reference"], r["proposed"]): r for r in data}
    destination.parent.mkdir(parents=True, exist_ok=True)
    page = canvas.Canvas(str(destination), pagesize=(440, 178), invariant=1)
    ink, primary, repeated = map(HexColor, ("#202832", "#156A78", "#8A501C"))
    page.setFillColor(ink)
    page.setFont("Helvetica", 9)
    page.drawString(9, 159, "Comparison")
    page.drawString(200, 159, "Reduction in charged runtime (%)")
    left, right = 167, 419

    def pos(value):
        return left + (float(value) + 30) * (right - left) / 75

    for tick in range(-30, 41, 10):
        x = pos(tick)
        page.setStrokeColor(HexColor("#7A838A") if tick == 0 else HexColor("#E0E5E7"))
        page.line(x, 34, x, 147)
        page.drawCentredString(x, 18, str(tick))
    for i, (key, label) in enumerate(LINES.items()):
        y = 137 - i * 22
        row = rows[key]
        lo, hi, mid = (pos(row[k]) for k in ("ci_low", "ci_high", "reduction_pct"))
        color = primary if i < 3 else repeated
        page.setFillColor(ink)
        page.drawString(9, y - 3, label)
        page.setStrokeColor(color)
        page.setFillColor(color)
        page.setLineWidth(1.5)
        page.line(lo, y, hi, y)
        page.line(lo, y - 3, lo, y + 3)
        page.line(hi, y - 3, hi, y + 3)
        page.circle(mid, y, 2.8, fill=1, stroke=0)
    page.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with args.table.open(newline="", encoding="utf-8") as stream:
        render(list(csv.DictReader(stream)), args.figure)


if __name__ == "__main__":
    main()
