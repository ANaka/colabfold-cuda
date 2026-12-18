#!/usr/bin/env python3
"""Update ~/af3_geomean_vs_time.svg from ~/af3_7len_history.json (4 lines: 8-bit/16-bit x default/--approx)."""
import json
import math
import os
import subprocess
from datetime import datetime, timezone

REPO = "/home/shadeform/colabfold-cuda"
HIST_PATH = os.path.expanduser("~/af3_7len_history.json")
OUT_SVG = os.path.expanduser("~/af3_geomean_vs_time.svg")
SIZES = [200, 400, 600, 800, 1000, 1200, 1400]


def geomean_ratio(base_ms, cur_ms):
    return math.exp(sum(math.log(base_ms[str(L)] / cur_ms[str(L)]) for L in SIZES) / len(SIZES))


def build_svg(hist):
    entries = hist["entries"]
    base_entry = entries["main"]
    base_ms = base_entry["ms_16b"]

    pts = []
    for tag, e in entries.items():
        if not all(str(L) in e.get("ms_8b", {}) and str(L) in e.get("ms_16b", {}) for L in SIZES):
            continue
        g8 = 1.0 if tag == "main" else geomean_ratio(base_ms, e["ms_8b"])
        g16 = 1.0 if tag == "main" else geomean_ratio(base_ms, e["ms_16b"])
        has_ap = all(str(L) in e.get("ms_8b_approx", {}) and str(L) in e.get("ms_16b_approx", {}) for L in SIZES)
        g8a = geomean_ratio(base_ms, e["ms_8b_approx"]) if has_ap else None
        g16a = geomean_ratio(base_ms, e["ms_16b_approx"]) if has_ap else None
        pts.append((tag, e["ts"], e["iso"], g8, g16, g8a, g16a, e))
    pts.sort(key=lambda x: x[1])

    head_sha = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    latest = pts[-1]

    W, H = 1120, 770
    svg = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'style="background:#0d1117;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
    )
    svg.append(
        "<defs>"
        '<linearGradient id="g8" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8" stop-opacity="0.20"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/></linearGradient>'
        '<linearGradient id="g16" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f59e0b" stop-opacity="0.18"/><stop offset="100%" stop-color="#f59e0b" stop-opacity="0.02"/></linearGradient>'
        "</defs>"
    )

    svg.append(
        f'<text x="72" y="34" fill="#f0f6fc" font-size="19" font-weight="700">'
        f'AlphaFold 3 Full-Range Geometric Mean Speedup Ratio vs. main (H100 PCIe @ {head_sha})</text>'
    )
    svg.append(
        '<text x="72" y="54" fill="#8b949e" font-size="12.5">'
        '7-size geometric mean over 200, 400, 600, 800, 1000, 1200, 1400 tokens (warm --serve, 11 trunk passes, 5 diffusion samples, vs main 1063c963)</text>'
    )

    # Panel A: Full-Range 7-Length Geomean Ratio vs Commit Time
    pA_x0, pA_x1, pA_y0, pA_y1 = 76, 1080, 88, 444
    non_main = [p for p in pts if p[0] != "main"]
    if non_main:
        t_first_opt = non_main[0][1]
        plot_pts = []
        for tag, ts, iso, g8, g16, g8a, g16a, e in pts:
            pts_ts = (t_first_opt - 21600) if (tag == "main" and (t_first_opt - ts) > 36000) else ts
            plot_pts.append((tag, pts_ts, iso, g8, g16, g8a, g16a, e))
    else:
        plot_pts = pts

    t_min = min(p[1] for p in plot_pts) - 3600
    t_max = max(p[1] for p in plot_pts) + 7200
    max_g = max(max(p[3], p[5] or 0.0) for p in plot_pts)
    y_min = 0.95
    y_max = max(2.15, math.ceil((max_g + 0.14) * 10) / 10.0)

    def xA(ts): return pA_x0 + (ts - t_min) / max(1, (t_max - t_min)) * (pA_x1 - pA_x0)
    def yA(v):  return pA_y1 - (v - y_min) / (y_max - y_min) * (pA_y1 - pA_y0)

    svg.append(f'<rect x="{pA_x0}" y="{pA_y0}" width="{pA_x1-pA_x0}" height="{pA_y1-pA_y0}" fill="#161b22" stroke="#30363d" rx="6"/>')
    svg.append(
        f'<text x="{pA_x0+12}" y="{pA_y0+20}" fill="#e6edf3" font-size="13.5" font-weight="600">'
        f'A. 7-Length (200–1,400 tok) Geometric Mean Speedup Ratio vs. Commit Time ({len(plot_pts)} measured checkpoints)</text>'
    )

    v = 1.0
    while v <= y_max + 1e-6:
        yy = yA(v)
        is_key = abs(v - 1.0) < 1e-6 or abs(v - 2.0) < 1e-6
        col = "#484f58" if is_key else "#30363d"
        dash = 'stroke-dasharray="6,3"' if is_key else 'stroke-dasharray="4,4"'
        svg.append(f'<line x1="{pA_x0}" y1="{yy:.1f}" x2="{pA_x1}" y2="{yy:.1f}" stroke="{col}" {dash} stroke-width="1"/>')
        svg.append(f'<text x="{pA_x0-10}" y="{yy+4:.1f}" fill="#8b949e" font-size="11.5" text-anchor="end">{v:.1f}x</text>')
        v = round(v + 0.2, 2)

    span_h = (t_max - t_min) / 3600.0
    step_s = 43200 if span_h > 36 else (21600 if span_h > 18 else 7200)
    t_tick = ((t_min // step_s) + 1) * step_s
    while t_tick <= t_max:
        dt = datetime.fromtimestamp(t_tick, tz=timezone.utc)
        xx = xA(t_tick)
        svg.append(f'<line x1="{xx:.1f}" y1="{pA_y0}" x2="{xx:.1f}" y2="{pA_y1}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{pA_y1+18}" fill="#8b949e" font-size="11" text-anchor="middle">{dt.strftime("%b %d %H:%M")}</text>')
        t_tick += step_s

    pts8_str = " ".join(f"{xA(ts):.1f},{yA(g8):.1f}" for _, ts, _, g8, _, _, _, _ in plot_pts)
    pts16_str = " ".join(f"{xA(ts):.1f},{yA(g16):.1f}" for _, ts, _, _, g16, _, _, _ in plot_pts)
    area8 = f"{xA(plot_pts[0][1]):.1f},{pA_y1} " + pts8_str + f" {xA(plot_pts[-1][1]):.1f},{pA_y1}"
    area16 = f"{xA(plot_pts[0][1]):.1f},{pA_y1} " + pts16_str + f" {xA(plot_pts[-1][1]):.1f},{pA_y1}"
    svg.append(f'<polygon points="{area8}" fill="url(#g8)"/>')
    svg.append(f'<polygon points="{area16}" fill="url(#g16)"/>')
    svg.append(f'<polyline points="{pts8_str}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>')
    svg.append(f'<polyline points="{pts16_str}" fill="none" stroke="#f59e0b" stroke-width="2.5"/>')

    # --approx dashed series (branch off from the first checkpoint with --approx data)
    ap_pts = [p for p in plot_pts if p[5] is not None and p[6] is not None]
    if len(ap_pts) >= 2:
        pts8a_str = " ".join(f"{xA(ts):.1f},{yA(g8a):.1f}" for _, ts, _, _, _, g8a, _, _ in ap_pts)
        pts16a_str = " ".join(f"{xA(ts):.1f},{yA(g16a):.1f}" for _, ts, _, _, _, _, g16a, _ in ap_pts)
        svg.append(f'<polyline points="{pts8a_str}" fill="none" stroke="#a5f3fc" stroke-width="2.4" stroke-dasharray="2.5,3.5" stroke-linecap="round"/>')
        svg.append(f'<polyline points="{pts16a_str}" fill="none" stroke="#fde68a" stroke-width="2.4" stroke-dasharray="2.5,3.5" stroke-linecap="round"/>')

    for i, (tag, ts, _, g8, g16, g8a, g16a, _) in enumerate(plot_pts):
        xx, y8, y16 = xA(ts), yA(g8), yA(g16)
        is_end = (i == 0 or i == len(plot_pts) - 1)
        r = 4.5 if is_end else 3.0
        svg.append(f'<circle cx="{xx:.1f}" cy="{y8:.1f}" r="{r}" fill="#38bdf8" stroke="#0d1117" stroke-width="1.2"/>')
        svg.append(f'<circle cx="{xx:.1f}" cy="{y16:.1f}" r="{r}" fill="#f59e0b" stroke="#0d1117" stroke-width="1.2"/>')
        if g8a is not None and g16a is not None:
            y8a, y16a = yA(g8a), yA(g16a)
            ra = 4.2 if is_end else 3.0
            svg.append(f'<rect x="{xx-ra:.1f}" y="{y8a-ra:.1f}" width="{2*ra:.1f}" height="{2*ra:.1f}" fill="#a5f3fc" stroke="#0d1117" stroke-width="1.1"/>')
            svg.append(f'<rect x="{xx-ra:.1f}" y="{y16a-ra:.1f}" width="{2*ra:.1f}" height="{2*ra:.1f}" fill="#fde68a" stroke="#0d1117" stroke-width="1.1"/>')
        if i == 0 and tag == "main":
            svg.append(f'<text x="{xx+6:.1f}" y="{y8-10:.1f}" fill="#c9d1d9" font-size="11.5" font-weight="600" text-anchor="start">main 1.00x</text>')
        elif i == len(plot_pts) - 1:
            if g8a is not None:
                svg.append(f'<text x="{xx-8:.1f}" y="{yA(g8a)-10:.1f}" fill="#a5f3fc" font-size="11.5" font-weight="700" text-anchor="end">{tag} --approx: {g8a:.2f}x</text>')
                svg.append(f'<text x="{xx-8:.1f}" y="{y8+16:.1f}" fill="#38bdf8" font-size="11.5" font-weight="700" text-anchor="end">{tag}: {g8:.2f}x</text>')
                svg.append(f'<text x="{xx-8:.1f}" y="{yA(g16a)-9:.1f}" fill="#fde68a" font-size="11.5" font-weight="700" text-anchor="end">{tag} --approx: {g16a:.2f}x</text>')
                svg.append(f'<text x="{xx-8:.1f}" y="{y16+16:.1f}" fill="#f59e0b" font-size="11.5" font-weight="700" text-anchor="end">{tag}: {g16:.2f}x</text>')
            else:
                svg.append(f'<text x="{xx-6:.1f}" y="{y8-11:.1f}" fill="#7dd3fc" font-size="12" font-weight="700" text-anchor="end">{tag}: {g8:.2f}x</text>')
                svg.append(f'<text x="{xx-6:.1f}" y="{y16+18:.1f}" fill="#fcd34d" font-size="12" font-weight="700" text-anchor="end">{tag}: {g16:.2f}x</text>')

    lx, ly = pA_x0 + 18, pA_y0 + 34
    has_latest_ap = (latest[5] is not None and latest[6] is not None)
    lh = 84 if has_latest_ap else 48
    svg.append(f'<rect x="{lx}" y="{ly}" width="390" height="{lh}" fill="#0d1117" fill-opacity="0.88" stroke="#30363d" rx="4"/>')
    svg.append(f'<line x1="{lx+10}" y1="{ly+15}" x2="{lx+34}" y2="{ly+15}" stroke="#38bdf8" stroke-width="2.5"/><circle cx="{lx+22}" cy="{ly+15}" r="3.5" fill="#38bdf8"/>')
    svg.append(f'<text x="{lx+42}" y="{ly+19}" fill="#e6edf3" font-size="11.5">8-bit (default): 1.00x → {latest[3]:.3f}x geomean</text>')
    if has_latest_ap:
        svg.append(f'<line x1="{lx+10}" y1="{ly+34}" x2="{lx+34}" y2="{ly+34}" stroke="#a5f3fc" stroke-width="2.4" stroke-dasharray="2.5,3.5" stroke-linecap="round"/><rect x="{lx+18.5}" y="{ly+30.5}" width="7" height="7" fill="#a5f3fc"/>')
        svg.append(f'<text x="{lx+42}" y="{ly+38}" fill="#a5f3fc" font-size="11.5">8-bit (--approx): 1.00x → {latest[5]:.3f}x geomean</text>')
        svg.append(f'<line x1="{lx+10}" y1="{ly+53}" x2="{lx+34}" y2="{ly+53}" stroke="#f59e0b" stroke-width="2.5"/><circle cx="{lx+22}" cy="{ly+53}" r="3.5" fill="#f59e0b"/>')
        svg.append(f'<text x="{lx+42}" y="{ly+57}" fill="#e6edf3" font-size="11.5">16-bit (--no-fp8): 1.00x → {latest[4]:.3f}x geomean</text>')
        svg.append(f'<line x1="{lx+10}" y1="{ly+72}" x2="{lx+34}" y2="{ly+72}" stroke="#fde68a" stroke-width="2.4" stroke-dasharray="2.5,3.5" stroke-linecap="round"/><rect x="{lx+18.5}" y="{ly+68.5}" width="7" height="7" fill="#fde68a"/>')
        svg.append(f'<text x="{lx+42}" y="{ly+76}" fill="#fde68a" font-size="11.5">16-bit (--no-fp8 --approx): 1.00x → {latest[6]:.3f}x geomean</text>')
    else:
        svg.append(f'<line x1="{lx+10}" y1="{ly+34}" x2="{lx+34}" y2="{ly+34}" stroke="#f59e0b" stroke-width="2.5"/><circle cx="{lx+22}" cy="{ly+34}" r="3.5" fill="#f59e0b"/>')
        svg.append(f'<text x="{lx+42}" y="{ly+38}" fill="#e6edf3" font-size="11.5">16-bit (--no-fp8): 1.00x → {latest[4]:.3f}x geomean</text>')

    # Panel B: Per-Length Speedup Ratio Across Token Length (200..1400) for latest HEAD
    pB_x0, pB_x1, pB_y0, pB_y1 = 76, 1080, 494, 720
    le = latest[7]
    r8s = [base_ms[str(L)] / le["ms_8b"][str(L)] for L in SIZES]
    r16s = [base_ms[str(L)] / le["ms_16b"][str(L)] for L in SIZES]
    r8as = [base_ms[str(L)] / le["ms_8b_approx"][str(L)] for L in SIZES] if has_latest_ap else None
    r16as = [base_ms[str(L)] / le["ms_16b_approx"][str(L)] for L in SIZES] if has_latest_ap else None

    by_min = 1.0
    max_r = max(max(r8s), max(r8as) if r8as else 0.0)
    by_max = max(2.2, math.ceil((max_r + 0.16) * 10) / 10.0)

    def xB(L): return pB_x0 + 42 + (L - 200) / 1200.0 * (pB_x1 - pB_x0 - 84)
    def yB(v): return pB_y1 - (v - by_min) / (by_max - by_min) * (pB_y1 - pB_y0)

    svg.append(f'<rect x="{pB_x0}" y="{pB_y0}" width="{pB_x1-pB_x0}" height="{pB_y1-pB_y0}" fill="#161b22" stroke="#30363d" rx="6"/>')
    ap_hdr = f" | --approx {latest[5]:.3f}x / {latest[6]:.3f}x" if has_latest_ap else ""
    svg.append(
        f'<text x="{pB_x0+12}" y="{pB_y0+20}" fill="#e6edf3" font-size="13.5" font-weight="600">'
        f'B. Per-Length Speedup Ratio vs. main at {latest[0]} (default {latest[3]:.3f}x / {latest[4]:.3f}x{ap_hdr})</text>'
    )

    v = 1.0
    while v <= by_max + 1e-6:
        yy = yB(v)
        col = "#484f58" if abs(v - 2.0) < 1e-6 else "#30363d"
        svg.append(f'<line x1="{pB_x0}" y1="{yy:.1f}" x2="{pB_x1}" y2="{yy:.1f}" stroke="{col}" stroke-dasharray="4,4" stroke-width="1"/>')
        svg.append(f'<text x="{pB_x0-10}" y="{yy+4:.1f}" fill="#8b949e" font-size="11.5" text-anchor="end">{v:.1f}x</text>')
        v = round(v + 0.2, 2)

    for L in SIZES:
        xx = xB(L)
        svg.append(f'<line x1="{xx:.1f}" y1="{pB_y0}" x2="{xx:.1f}" y2="{pB_y1}" stroke="#21262d" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{pB_y1+18}" fill="#8b949e" font-size="11.5" text-anchor="middle">{L}</text>')

    svg.append(f'<polyline points="{" ".join(f"{xB(L):.1f},{yB(r):.1f}" for L, r in zip(SIZES, r8s))}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>')
    svg.append(f'<polyline points="{" ".join(f"{xB(L):.1f},{yB(r):.1f}" for L, r in zip(SIZES, r16s))}" fill="none" stroke="#f59e0b" stroke-width="2.5"/>')
    if has_latest_ap:
        svg.append(f'<polyline points="{" ".join(f"{xB(L):.1f},{yB(r):.1f}" for L, r in zip(SIZES, r8as))}" fill="none" stroke="#a5f3fc" stroke-width="2.4" stroke-dasharray="2.5,3.5" stroke-linecap="round"/>')
        svg.append(f'<polyline points="{" ".join(f"{xB(L):.1f},{yB(r):.1f}" for L, r in zip(SIZES, r16as))}" fill="none" stroke="#fde68a" stroke-width="2.4" stroke-dasharray="2.5,3.5" stroke-linecap="round"/>')

    for idx, L in enumerate(SIZES):
        xx = xB(L)
        r8, r16 = r8s[idx], r16s[idx]
        svg.append(f'<circle cx="{xx:.1f}" cy="{yB(r8):.1f}" r="4.0" fill="#38bdf8" stroke="#0d1117" stroke-width="1.1"/>')
        svg.append(f'<circle cx="{xx:.1f}" cy="{yB(r16):.1f}" r="4.0" fill="#f59e0b" stroke="#0d1117" stroke-width="1.1"/>')
        if has_latest_ap:
            r8a, r16a = r8as[idx], r16as[idx]
            svg.append(f'<rect x="{xx-3.5:.1f}" y="{yB(r8a)-3.5:.1f}" width="7" height="7" fill="#a5f3fc" stroke="#0d1117" stroke-width="1.0"/>')
            svg.append(f'<rect x="{xx-3.5:.1f}" y="{yB(r16a)-3.5:.1f}" width="7" height="7" fill="#fde68a" stroke="#0d1117" stroke-width="1.0"/>')
            if idx == len(SIZES) - 1:
                svg.append(f'<text x="{xx-8:.1f}" y="{yB(r8a)-9:.1f}" fill="#a5f3fc" font-size="10.8" font-weight="700" text-anchor="end">{r8a:.2f}x</text>')
                svg.append(f'<text x="{xx-8:.1f}" y="{yB(r8)+14:.1f}" fill="#38bdf8" font-size="10.8" font-weight="700" text-anchor="end">{r8:.2f}x</text>')
                svg.append(f'<text x="{xx-8:.1f}" y="{yB(r16a)-8:.1f}" fill="#fde68a" font-size="10.8" font-weight="700" text-anchor="end">{r16a:.2f}x</text>')
                svg.append(f'<text x="{xx-8:.1f}" y="{yB(r16)+15:.1f}" fill="#f59e0b" font-size="10.8" font-weight="700" text-anchor="end">{r16:.2f}x</text>')
        else:
            svg.append(f'<text x="{xx:.1f}" y="{yB(r8)-10:.1f}" fill="#7dd3fc" font-size="11" font-weight="600" text-anchor="middle">{r8:.2f}x</text>')
            svg.append(f'<text x="{xx:.1f}" y="{yB(r16)+16:.1f}" fill="#fcd34d" font-size="11" font-weight="600" text-anchor="middle">{r16:.2f}x</text>')

    svg.append(f'<text x="{W/2:.0f}" y="{H-10}" fill="#8b949e" font-size="12" text-anchor="middle">Sequence Length (tokens)</text>')
    svg.append("</svg>\n")
    return "\n".join(svg), latest


def main():
    hist = json.load(open(HIST_PATH))
    svg, latest = build_svg(hist)
    with open(OUT_SVG, "w") as f:
        f.write(svg)
    ap = f" | --approx {latest[5]:.3f}x / {latest[6]:.3f}x" if latest[5] is not None else ""
    print(f"Updated {OUT_SVG}: {latest[0]} = {latest[3]:.3f}x 8b / {latest[4]:.3f}x 16b{ap} ({len(hist['entries'])} checkpoints)")


if __name__ == "__main__":
    main()
