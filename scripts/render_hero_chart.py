"""Render LLR (Lossless Logit Regrafting) NVIDIA L4 hero benchmark chart using Pillow."""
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


def draw_grouped_bar_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    ylabel: str,
    groups: list[str],
    series: list[tuple[str, tuple[int, int, int], list[float]]],
    ymax: float,
    badges: list[str] | None = None,
    badge_color: tuple[int, int, int] = (180, 28, 28),
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(252, 253, 255), outline=(224, 229, 236), width=2)

    f_title = load_font(20, bold=True)
    f_lbl = load_font(14)
    f_val = load_font(13, bold=True)
    f_badge = load_font(14, bold=True)
    f_leg = load_font(14)

    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((x0 + x1 - tw) // 2, y0 + 16), title, fill=(24, 32, 46), font=f_title)

    px0, py0, px1, py1 = x0 + 62, y0 + 62, x1 - 24, y1 - 92
    draw.line([(px0, py0), (px0, py1)], fill=(60, 70, 86), width=2)
    draw.line([(px0, py1), (px1, py1)], fill=(60, 70, 86), width=2)

    # Horizontal grid + y ticks
    for i in range(6):
        v = ymax * i / 5
        yy = int(py1 - (py1 - py0) * (v / ymax))
        if i > 0:
            draw.line([(px0 + 1, yy), (px1, yy)], fill=(232, 236, 242), width=1)
        t = f"{int(v)}"
        tb = draw.textbbox((0, 0), t, font=f_lbl)
        draw.text((px0 - 10 - (tb[2] - tb[0]), yy - 8), t, fill=(90, 100, 118), font=f_lbl)

    draw.text((x0 + 12, (py0 + py1) // 2 - 10), ylabel, fill=(80, 90, 106), font=f_lbl)

    n_groups = len(groups)
    n_series = len(series)
    gw = (px1 - px0) / n_groups
    bar_area = gw * 0.72
    bw = bar_area / n_series

    for gi, gname in enumerate(groups):
        gx_center = px0 + gw * (gi + 0.5)
        start_x = gx_center - bar_area / 2
        top_y_group = py1
        for si, (_, color, vals) in enumerate(series):
            val = vals[gi]
            bh = int((val / ymax) * (py1 - py0))
            bx0 = int(start_x + si * bw) + 2
            bx1 = int(start_x + (si + 1) * bw) - 2
            by0 = py1 - bh
            top_y_group = min(top_y_group, by0)
            draw.rectangle([bx0, by0, bx1, py1 - 1], fill=color)
            if not (si == 0 and n_series == 3 and val < ymax * 0.25):
                vt = f"{val:.1f}"
                vb = draw.textbbox((0, 0), vt, font=f_val)
                vw = vb[2] - vb[0]
                draw.text(((bx0 + bx1 - vw) // 2, by0 - 18), vt, fill=(30, 38, 52), font=f_val)

        if badges and badges[gi]:
            bt = badges[gi]
            bb = draw.textbbox((0, 0), bt, font=f_badge)
            bw_txt = bb[2] - bb[0]
            draw.text((int(gx_center - bw_txt / 2), top_y_group - 42), bt, fill=badge_color, font=f_badge)

        lines = gname.split("\n")
        for li, line in enumerate(lines):
            lb = draw.textbbox((0, 0), line, font=f_lbl)
            lw = lb[2] - lb[0]
            draw.text((int(gx_center - lw / 2), py1 + 10 + li * 17), line, fill=(45, 55, 72), font=f_lbl)

    # Legend
    lx = x0 + 26
    ly = y1 - 36
    for sname, color, _ in series:
        draw.rectangle([lx, ly + 2, lx + 14, ly + 16], fill=color)
        draw.text((lx + 20, ly), sname, fill=(45, 55, 72), font=f_leg)
        lx += draw.textbbox((0, 0), sname, font=f_leg)[2] + 34


def main() -> None:
    W, H = 2040, 700
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_main = load_font(28, bold=True)
    main_title = "LLR (Lossless Logit Regrafting) — NVIDIA L4 Benchmarks (100% Mathematically Lossless)"
    mw = draw.textbbox((0, 0), main_title, font=f_main)[2]
    draw.text(((W - mw) // 2, 16), main_title, fill=(18, 24, 38), font=f_main)

    # Panel 1: Qwen3-8B BF16 Peak Throughput
    draw_grouped_bar_panel(
        draw,
        (20, 64, 830, 680),
        "Qwen3-8B BF16 Peak Throughput on L4 (AR vs Vanilla E3 Tree vs LLR)",
        "tok/s",
        ["Code-Edit\nTurn-2", "HumanEval\n(T=0)", "SpecBench\n(T=0)", "GSM8K\n(T=0)", "SpecBench\n(T=0.7)"],
        [
            ("AR-HF", (150, 160, 174), [15.2, 15.2, 15.3, 15.3, 15.0]),
            ("Vanilla E3 Tree (Triton)", (32, 102, 232), [49.9, 48.3, 42.1, 47.0, 34.5]),
            ("LLR (Ours)", (220, 38, 38), [79.7, 72.2, 51.3, 50.1, 37.8]),
        ],
        ymax=90,
        badges=["5.24x (+60%)", "4.74x (+49%)", "3.35x (+22%)", "3.29x (+7%)", "2.52x (+10%)"],
    )

    # Panel 2: Target Tree Latency
    draw_grouped_bar_panel(
        draw,
        (850, 64, 1430, 680),
        "Target Tree Latency: HF-SDPA vs LLR Triton GQA (L4)",
        "ms/pass",
        ["Q=1\n(AR)", "B=16\n(Fast Path)", "B=32\n(Compact)", "B=48\n(Full Tree)"],
        [
            ("HF Default SDPA", (112, 126, 145), [64.8, 73.8, 80.7, 82.6]),
            ("LLR Triton Dynamic-KV GQA", (14, 159, 110), [63.4, 68.6, 75.1, 77.3]),
        ],
        ymax=95,
        badges=["-1.4ms", "-5.2ms", "-5.6ms", "-5.3ms"],
        badge_color=(165, 25, 25),
    )

    # Panel 3: Cross-Model Proof Qwen2.5-7B + 0.5B
    draw_grouped_bar_panel(
        draw,
        (1450, 64, 2020, 680),
        "Cross-Model Proof: Qwen2.5-7B + 0.5B (Odd G=7, 0 Code)",
        "tok/s",
        ["Qwen2.5-7B\nSpecBench (T=0)", "Qwen2.5-7B\nHumanEval (T=0)"],
        [
            ("AR-HF", (150, 160, 174), [16.8, 16.8]),
            ("std_sd (g=5, Triton)", (32, 102, 232), [19.8, 24.1]),
            ("LLR (Triton)", (220, 38, 38), [25.8, 36.2]),
        ],
        ymax=45,
        badges=["1.53x (+31% vs SD)", "2.15x (+50% vs SD)"],
    )

    out_path = pathlib.Path(__file__).resolve().parent.parent / "assets" / "llr_l4_hero.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Saved hero chart -> {out_path}")


if __name__ == "__main__":
    main()
