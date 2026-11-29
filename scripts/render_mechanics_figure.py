"""Render Figure 3: LLR Mechanics & Scaling (3-Panel Publication Chart).
  Panel A: Blackwell SM120 LIFO Fork-Stack Shared Memory Union (Proposition 1 universal 16-node bound)
  Panel B: Long-Context Tree Verification Scaling on NVIDIA L4 (Qwen3-8B BF16, B=48, L=512..8192)
  Panel C: Full Stochastic Temperature Sweep on NVIDIA L4 (Qwen3-8B BF16, N=12 mixed, T=0.0..1.0)
"""
from __future__ import annotations

import pathlib
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        ("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        ("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if pathlib.Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_panel_a_smem(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 255), outline=(218, 224, 234), width=2)
    f_t = load_font(18, bold=True)
    f_s = load_font(12)
    f_l = load_font(12)
    f_v = load_font(12, bold=True)
    f_b = load_font(12, bold=True)

    title = "A. SM120 LIFO Shared-Memory Union (Prop. 1)"
    sub = "Heavy-Last DFS bounds D_fork <= floor(log2 L) <= 3 for ALL 16-node trees"
    draw.text(((x0 + x1 - draw.textbbox((0, 0), title, font=f_t)[2]) // 2, y0 + 12), title, fill=(18, 26, 42), font=f_t)
    draw.text(((x0 + x1 - draw.textbbox((0, 0), sub, font=f_s)[2]) // 2, y0 + 36), sub, fill=(92, 104, 122), font=f_s)

    px0, py0, px1, py1 = x0 + 64, y0 + 74, x1 - 20, y1 - 82
    draw.line([(px0, py0), (px0, py1)], fill=(65, 76, 94), width=2)
    draw.line([(px0, py1), (px1, py1)], fill=(65, 76, 94), width=2)

    ymax = 130.0  # KB (naive 276 KB shown clipped at 112 KB with break marker)
    for kb in (0, 25, 50, 75, 100, 125):
        yy = int(py1 - (py1 - py0) * (kb / ymax))
        if kb > 0:
            draw.line([(px0 + 1, yy), (px1, yy)], fill=(232, 236, 244), width=1)
        t = f"{kb}"
        tb = draw.textbbox((0, 0), t, font=f_l)
        draw.text((px0 - 8 - (tb[2] - tb[0]), yy - 7), t, fill=(90, 102, 120), font=f_l)
    draw.text((x0 + 6, (py0 + py1) // 2 - 10), "KiB", fill=(75, 86, 104), font=f_l)

    # SM120 99 KiB (101,376 B) opt-in ceiling line
    y_ceil = int(py1 - (py1 - py0) * (99.0 / ymax))
    for xx in range(px0 + 4, px1 - 4, 14):
        draw.line([(xx, y_ceil), (min(xx + 8, px1 - 4), y_ceil)], fill=(185, 28, 28), width=2)
    ct = "SM120 Opt-In Limit: 99 KiB (101,376 B)"
    draw.text((px0 + 10, y_ceil - 17), ct, fill=(185, 28, 28), font=f_b)

    bars = [
        ("Basalt\nLinear", 19.625, 20.0, 0.0, (100, 116, 139), "39.6 KiB\n(ref)"),
        ("Fused T=16\n1-Sl (D=1)", 22.125, 20.0, 0.0, (16, 185, 129), "42.1 KiB\n(2 blk/SM)"),
        ("Worst 16N\nFused (D=3)", 22.125, 0.0, 48.0, (37, 99, 235), "70.1 KiB\n(ALL 16N!)"),
        ("Fused T=32\n2-Sl (D=2)", 43.0, 0.0, 32.0, (220, 38, 38), "75.0 KiB\n(<99 KiB!)"),
        ("Naive\n16-Node", 22.125, 0.0, 90.0, (148, 163, 184), "278 KiB\nSPILLS HBM!"),
    ]
    gw = (px1 - px0) / len(bars)
    bw = gw * 0.54
    for i, (lab, core_kb, wab_kb, ckpt_kb, col, tag) in enumerate(bars):
        cx = px0 + gw * (i + 0.5)
        bx0, bx1 = int(cx - bw / 2), int(cx + bw / 2)
        h_core = int((core_kb / ymax) * (py1 - py0))
        y_core = py1 - h_core
        draw.rectangle([bx0, y_core, bx1, py1 - 1], fill=(71, 85, 105))

        top_kb = core_kb + wab_kb + ckpt_kb
        h_top = int((min(top_kb, ymax) / ymax) * (py1 - py0))
        y_top = py1 - h_top
        draw.rectangle([bx0, y_top, bx1, y_core - 1], fill=col)

        if i == 4:
            # Diagonal break indicator showing clipped bar (> 276 KB)
            draw.line([(bx0 - 4, y_top + 20), (bx1 + 4, y_top + 12)], fill=(252, 253, 255), width=4)
            draw.line([(bx0 - 4, y_top + 28), (bx1 + 4, y_top + 20)], fill=(252, 253, 255), width=4)

        base_y = max(py0 - 4, y_top - 32)
        for li, tline in enumerate(tag.split("\n")):
            tb = draw.textbbox((0, 0), tline, font=f_v)
            tcol = (185, 28, 28) if i in (3, 4) else ((5, 150, 105) if i == 1 else (30, 41, 59))
            draw.text((int(cx - (tb[2] - tb[0]) / 2), base_y + li * 14), tline, fill=tcol, font=f_v)

        for li, line in enumerate(lab.split("\n")):
            lb = draw.textbbox((0, 0), line, font=f_l)
            draw.text((int(cx - (lb[2] - lb[0]) / 2), py1 + 8 + li * 15), line, fill=(40, 50, 68), font=f_l)

    # Bottom legend
    leg = [("Core Header (19.6-43.0 KiB)", (71, 85, 105)), ("Union(wab, LIFO Ckpt)", (16, 185, 129)), ("T=32 2-Sl (75.0 KiB)", (220, 38, 38))]
    lx = x0 + 26
    ly = y1 - 28
    for txt, col in leg:
        draw.rectangle([lx, ly + 2, lx + 12, ly + 13], fill=col)
        draw.text((lx + 16, ly), txt, fill=(40, 50, 68), font=f_s)
        lx += 16 + draw.textbbox((0, 0), txt, font=f_s)[2] + 18


def draw_panel_b_longctx(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 255), outline=(218, 224, 234), width=2)
    f_t = load_font(18, bold=True)
    f_s = load_font(12)
    f_l = load_font(12)
    f_v = load_font(12, bold=True)
    f_b = load_font(12, bold=True)

    title = "B. Long-Context Scaling on L4 (B=48, 512 -> 8K)"
    sub = "Qwen3-8B BF16 tree pass latency (ms): 4.2x flatter slope than HF Dynamic SDPA"
    draw.text(((x0 + x1 - draw.textbbox((0, 0), title, font=f_t)[2]) // 2, y0 + 12), title, fill=(18, 26, 42), font=f_t)
    draw.text(((x0 + x1 - draw.textbbox((0, 0), sub, font=f_s)[2]) // 2, y0 + 36), sub, fill=(92, 104, 122), font=f_s)

    px0, py0, px1, py1 = x0 + 68, y0 + 74, x1 - 28, y1 - 82
    draw.line([(px0, py0), (px0, py1)], fill=(65, 76, 94), width=2)
    draw.line([(px0, py1), (px1, py1)], fill=(65, 76, 94), width=2)

    ymin, ymax = 60.0, 150.0
    for ms in (60, 80, 100, 120, 140):
        yy = int(py1 - (py1 - py0) * ((ms - ymin) / (ymax - ymin)))
        if ms > 60:
            draw.line([(px0 + 1, yy), (px1, yy)], fill=(232, 236, 244), width=1)
        t = f"{ms}"
        tb = draw.textbbox((0, 0), t, font=f_l)
        draw.text((px0 - 8 - (tb[2] - tb[0]), yy - 7), t, fill=(90, 102, 120), font=f_l)
    draw.text((x0 + 8, (py0 + py1) // 2 - 10), "ms", fill=(75, 86, 104), font=f_l)

    xs_lbl = ["512", "1024", "2048", "4096", "8192"]
    xs_pos = [int(px0 + (px1 - px0) * (0.08 + 0.84 * i / 4.0)) for i in range(5)]
    for xp, xl in zip(xs_pos, xs_lbl):
        draw.line([(xp, py1), (xp, py1 + 5)], fill=(65, 76, 94), width=2)
        lb = draw.textbbox((0, 0), xl, font=f_l)
        draw.text((xp - (lb[2] - lb[0]) // 2, py1 + 8), xl, fill=(40, 50, 68), font=f_l)
    xl_cap = "KV Prefix Length (tokens)"
    draw.text(((px0 + px1 - draw.textbbox((0, 0), xl_cap, font=f_s)[2]) // 2, py1 + 26), xl_cap, fill=(75, 86, 104), font=f_s)

    series = [
        ("HF SDPA Static-KV CG", (148, 163, 184), [121.78, 121.86, 122.02, 122.43, 123.38]),
        ("HF SDPA Dynamic Eager", (37, 99, 235), [83.20, 87.26, 92.37, 107.70, 137.87]),
        ("LLR Triton Dyn-KV (Ours)", (220, 38, 38), [77.35, 78.24, 79.88, 83.45, 90.45]),
    ]

    for sname, col, vals in series:
        pts = [(xp, int(py1 - (py1 - py0) * ((v - ymin) / (ymax - ymin)))) for xp, v in zip(xs_pos, vals)]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            draw.line([p0, p1], fill=col, width=4)
        for idx, (px, py) in enumerate(pts):
            r = 5
            draw.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=(255, 255, 255), width=1)
            if idx in (0, 3, 4) or (sname.startswith("LLR") and idx == 2):
                vt = f"{vals[idx]:.1f}"
                vb = draw.textbbox((0, 0), vt, font=f_v)
                dx = -20 if ("Dynamic" in sname and idx == 3) else 0
                dy = 10 if sname.startswith("LLR") else (-19 if not (sname.endswith("CG") and idx == 4) else 9)
                draw.text((px - (vb[2] - vb[0]) // 2 + dx, py + dy), vt, fill=col, font=f_v)

    # Speedup callout annotations
    draw.text((xs_pos[0] - 8, int(py1 - (py1 - py0) * ((100.0 - ymin) / (ymax - ymin)))), "1.57x vs\nStatic CG", fill=(15, 118, 110), font=f_b)
    draw.text((xs_pos[4] - 78, int(py1 - (py1 - py0) * ((108.0 - ymin) / (ymax - ymin)))), "1.52x vs Dyn\n1.36x vs Stat", fill=(185, 28, 28), font=f_b)

    lx = x0 + 26
    ly = y1 - 28
    for sname, col, _ in series:
        draw.rectangle([lx, ly + 2, lx + 12, ly + 13], fill=col)
        draw.text((lx + 16, ly), sname, fill=(40, 50, 68), font=f_s)
        lx += 16 + draw.textbbox((0, 0), sname, font=f_s)[2] + 18


def draw_panel_c_temp(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 255), outline=(218, 224, 234), width=2)
    f_t = load_font(18, bold=True)
    f_s = load_font(12)
    f_l = load_font(12)
    f_v = load_font(12, bold=True)
    f_b = load_font(12, bold=True)

    title = "C. Clean Post-CE4 Temperature Sweep (N=12 Mixed)"
    sub = "Qwen3-8B BF16 on L4 (top_p=0.9, Baseline gr=0): +22.0% to +24.6% vs Tree"
    draw.text(((x0 + x1 - draw.textbbox((0, 0), title, font=f_t)[2]) // 2, y0 + 12), title, fill=(18, 26, 42), font=f_t)
    draw.text(((x0 + x1 - draw.textbbox((0, 0), sub, font=f_s)[2]) // 2, y0 + 36), sub, fill=(92, 104, 122), font=f_s)

    px0, py0, px1, py1 = x0 + 62, y0 + 74, x1 - 20, y1 - 82
    draw.line([(px0, py0), (px0, py1)], fill=(65, 76, 94), width=2)
    draw.line([(px0, py1), (px1, py1)], fill=(65, 76, 94), width=2)

    ymax = 64.0
    for v in (0, 16, 32, 48, 64):
        yy = int(py1 - (py1 - py0) * (v / ymax))
        if v > 0:
            draw.line([(px0 + 1, yy), (px1, yy)], fill=(232, 236, 244), width=1)
        t = f"{v}"
        tb = draw.textbbox((0, 0), t, font=f_l)
        draw.text((px0 - 8 - (tb[2] - tb[0]), yy - 7), t, fill=(90, 102, 120), font=f_l)
    draw.text((x0 + 6, (py0 + py1) // 2 - 10), "tok/s", fill=(75, 86, 104), font=f_l)

    groups = ["T = 0.0\n(Greedy)", "T = 0.6\n(top_p=0.9)", "T = 0.8\n(top_p=0.9)", "T = 1.0\n(top_p=0.9)"]
    series = [
        ("AR Baseline", (148, 163, 184), [15.78, 15.78, 15.78, 15.78]),
        ("Vanilla E3 (gr=0)", (37, 99, 235), [41.65, 37.86, 36.75, 37.69]),
        ("LLR Full (Exact)", (220, 38, 38), [54.57, 46.17, 45.81, 46.96]),
    ]
    badges = ["+31.0% (3.46x)", "+22.0% (2.93x)", "+24.6% (2.90x)", "+24.6% (2.98x)"]

    gw = (px1 - px0) / len(groups)
    bar_area = gw * 0.74
    bw = bar_area / len(series)
    for gi, gname in enumerate(groups):
        gx = px0 + gw * (gi + 0.5)
        sx = gx - bar_area / 2
        top_y = py1
        for si, (_, col, vals) in enumerate(series):
            val = vals[gi]
            bh = max(2, int((val / ymax) * (py1 - py0)))
            bx0 = int(sx + si * bw) + 2
            bx1 = int(sx + (si + 1) * bw) - 2
            by0 = py1 - bh
            top_y = min(top_y, by0)
            draw.rectangle([bx0, by0, bx1, py1 - 1], fill=col)
            vt = f"{val:.1f}"
            vb = draw.textbbox((0, 0), vt, font=f_v)
            draw.text(((bx0 + bx1 - (vb[2] - vb[0])) // 2, by0 - 15), vt, fill=(28, 36, 50), font=f_v)

        bt = badges[gi]
        bb = draw.textbbox((0, 0), bt, font=f_b)
        draw.text((int(gx - (bb[2] - bb[0]) / 2), max(py0 + 2, top_y - 34)), bt, fill=(185, 28, 28), font=f_b)
        for li, line in enumerate(gname.split("\n")):
            lb = draw.textbbox((0, 0), line, font=f_l)
            draw.text((int(gx - (lb[2] - lb[0]) / 2), py1 + 8 + li * 15), line, fill=(40, 50, 68), font=f_l)

    lx = x0 + 68
    ly = y1 - 28
    for sname, col, _ in series:
        draw.rectangle([lx, ly + 2, lx + 12, ly + 13], fill=col)
        draw.text((lx + 16, ly), sname, fill=(40, 50, 68), font=f_s)
        lx += 16 + draw.textbbox((0, 0), sname, font=f_s)[2] + 24


def main() -> None:
    W, H = 2240, 680
    img = Image.new("RGB", (W, H), (247, 249, 252))
    draw = ImageDraw.Draw(img)

    f_main = load_font(26, bold=True)
    main_title = "LLR Hardware-Algorithmic Mechanics: SM120 On-Chip Memory Bound, Long-Context Scaling & Temperature Robustness"
    draw.text(((W - draw.textbbox((0, 0), main_title, font=f_main)[2]) // 2, 16), main_title, fill=(15, 23, 42), font=f_main)

    pad = 22
    pw = (W - 4 * pad) // 3
    draw_panel_a_smem(draw, (pad, 62, pad + pw, H - 20))
    draw_panel_b_longctx(draw, (2 * pad + pw, 62, 2 * pad + 2 * pw, H - 20))
    draw_panel_c_temp(draw, (3 * pad + 2 * pw, 62, W - pad, H - 20))

    root = pathlib.Path(__file__).resolve().parent.parent
    p_assets = root / "assets" / "llr_mechanics_scaling.png"
    p_paper = root / "paper" / "llr_mechanics_scaling.png"
    img.save(p_assets)
    img.save(p_paper)
    print(f"Saved Figure 3 -> {p_assets} & {p_paper} ({p_assets.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
