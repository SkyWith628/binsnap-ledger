"""Draw the two README figures as static SVG, straight from results.json.

    python -m eval.make_figures
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results" / "results.json").read_text())
FIG = HERE / "figures"
INK, SUB, GRID, BASE = "#191919", "#666666", "#e4e4e4", "#a6adb3"
BLUE, ORANGE, GREEN = "#2a78d6", "#e86a2c", "#1f9d78"   # validated with the dataviz palette checker
FONT = 'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif"'


def svg(w, h, body, title, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" {FONT}>'
            f'<title>{title}</title><desc>{desc}</desc><rect width="{w}" height="{h}" fill="#ffffff"/>{body}</svg>')


def text(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def accuracy():
    w, h, left, top, bottom = 720, 400, 56, 110, 338
    ymax = 70
    y = lambda v: bottom - (bottom - top) * v / ymax
    out = [text(left - 40, 28, "Photo-to-weight error on Nutrition5k dishes held out from training", 16, weight=600),
           text(left - 40, 48, "Mean absolute error as % of the mean dish weight. Whiskers: 95% bootstrap CI.", 12.5, SUB)]
    for v in range(0, ymax + 1, 10):
        out.append(f'<line x1="{left}" x2="{w - 20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        out.append(text(left - 8, y(v) + 4, f"{v}%", 12, SUB, "end"))
    groups = [("Kitchen seen in training", "same_kitchen_test"), ("Kitchen never seen", "unseen_kitchen")]
    bw, gap = 92, 2
    for gi, (label, key) in enumerate(groups):
        cx = left + 170 + gi * 310
        d = R[key]
        for bi, (name, color) in enumerate((("baseline", BASE), ("photo", BLUE))):
            m = d[name]
            x = cx - bw - gap / 2 + bi * (bw + gap)
            v, (lo, hi) = m["mae_pct_of_mean"], m["mae_pct_of_mean_ci"]
            out.append(f'<path d="M{x:.1f},{bottom} V{y(v) + 4:.1f} q0,-4 4,-4 H{x + bw - 4:.1f} q4,0 4,4 V{bottom} Z" fill="{color}"/>')
            mx = x + bw / 2
            out.append(f'<path d="M{mx:.1f},{y(lo):.1f} V{y(hi):.1f} M{mx - 6:.1f},{y(lo):.1f} h12 M{mx - 6:.1f},{y(hi):.1f} h12" stroke="{INK}" stroke-width="1.5" fill="none"/>')
            out.append(text(mx, y(hi) - 8, f"{v:.1f}%", 14, INK, "middle", 600))
        out.append(text(cx, bottom + 22, label, 13.5, INK, "middle"))
        out.append(text(cx, bottom + 40, f"n = {d['photo']['n']} dishes", 12, SUB, "middle"))
    lx = left - 40
    out.append(f'<rect x="{lx}" y="62" width="12" height="12" rx="2" fill="{BASE}"/>' + text(lx + 18, 72.5, "Always guess the usual weight", 12.5, SUB))
    out.append(f'<rect x="{lx + 220}" y="62" width="12" height="12" rx="2" fill="{BLUE}"/>' + text(lx + 238, 72.5, "BinSnap, from one photo", 12.5, SUB))
    desc = "; ".join(f"{l}: baseline {R[k]['baseline']['mae_pct_of_mean']:.1f}%, BinSnap {R[k]['photo']['mae_pct_of_mean']:.1f}%" for l, k in groups)
    (FIG / "accuracy.svg").write_text(svg(w, h + 2, "".join(out), "Photo-to-weight error", desc))


def calibration():
    w, h, left, right, top, bottom = 720, 400, 56, 520, 76, 330
    series = [("Trained kitchen, phone 30% closer", R["closer_phone_shift"]["same_kitchen_test"]["calibration"], ORANGE),
              ("Unseen kitchen, phone 30% closer", R["closer_phone_shift"]["unseen_kitchen"]["calibration"], GREEN),
              ("Unseen kitchen, as photographed", R["calibration_unseen_kitchen"], BLUE)]
    ks = [r["k"] for r in series[0][1]]
    x = lambda i: left + (right - left) * i / (len(ks) - 1)
    ymin, ymax = 20, 60
    y = lambda v: bottom - (bottom - top) * (v - ymin) / (ymax - ymin)
    out = [text(left - 40, 28, "Error after the kitchen has weighed k of its own dishes", 16, weight=600),
           text(left - 40, 48, "Mean absolute error as % of mean dish weight on the remaining dishes (mean of 200 random draws).", 12.5, SUB)]
    for v in range(ymin, ymax + 1, 10):
        out.append(f'<line x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        out.append(text(left - 8, y(v) + 4, f"{v}%", 12, SUB, "end"))
    for i, k in enumerate(ks):
        out.append(text(x(i), bottom + 20, str(k), 12, SUB, "middle"))
    out.append(text((left + right) / 2, bottom + 42, "scale readings so far (k)", 12.5, SUB, "middle"))
    ends = []
    for name, rows, color in series:
        pts = [(x(i), y(r["mae_pct_of_mean"])) for i, r in enumerate(rows)]
        out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{color}" stroke="#fff" stroke-width="2"/>' for a, b in pts]
        out.append(text(pts[0][0] + 8, pts[0][1] - 8 if rows[0]["mae_pct_of_mean"] > 35 else pts[0][1] + 18, f'{rows[0]["mae_pct_of_mean"]:.1f}%', 12.5, INK, weight=600))
        ends.append([pts[-1][1], name, color, rows[-1]["mae_pct_of_mean"]])
    # legend doubles as the end labels; the three lines converge, so list them beside the plot
    ly = top + 4
    for _, name, color, last in sorted(ends, key=lambda e: -e[3]):
        out.append(f'<line x1="{right + 18}" x2="{right + 38}" y1="{ly}" y2="{ly}" stroke="{color}" stroke-width="2"/><circle cx="{right + 28}" cy="{ly}" r="4" fill="{color}" stroke="#fff" stroke-width="2"/>')
        a, b = name.split(", ")
        out.append(text(right + 44, ly + 4, a + ",", 12, INK) + text(right + 44, ly + 19, b, 12, INK) + text(right + 44, ly + 35, f"{last:.1f}% at k = 100", 12, SUB))
        ly += 62
    desc = "; ".join(f"{n}: " + ", ".join(f"k={r['k']} {r['mae_pct_of_mean']:.1f}%" for r in rows) for n, rows, _ in series)
    (FIG / "calibration.svg").write_text(svg(w, h, "".join(out), "Calibration curve", desc))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    accuracy()
    calibration()
    print("wrote", sorted(p.name for p in FIG.glob("*.svg")))
