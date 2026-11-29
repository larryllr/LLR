"""Render LLR (Lossless Logit Regrafting) publication-grade 4-panel hero benchmark chart."""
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
    subtitle: str,
    ylabel: str,
    groups: list[str],
    series: list[tuple[str, tuple[int, int, int], list[float]]],
    ymax: float,
    badges: list[str] | None = None,
    badge_color: tuple[int, int, int] = (185, 28, 28),
    val_fmt: str = "{:.1f}",
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 255), outline=(218, 224, 234), width=2)

    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_lbl = load_font(13)
    f_val = load_font(12, bold=True)
    f_badge = load_font(13, bold=True)
    f_leg = load_font(13, bold=True)

    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((x0 + x1 - tw) // 2, y0 + 12), title, fill=(18, 26, 42), font=f_title)
    sw = draw.textbbox((0, 0), subtitle, font=f_sub)[2]
    draw.text(((x0 + x1 - sw) // 2, y0 + 38), subtitle, fill=(92, 104, 122), font=f_sub)

    px0, py0, px1, py1 = x0 + 70, y0 + 74, x1 - 24, y1 - 86
    draw.line([(px0, py0), (px0, py1)], fill=(65, 76, 94), width=2)
    draw.line([(px0, py1), (px1, py1)], fill=(65, 76, 94), width=2)

    for i in range(6):
        v = ymax * i / 5
        yy = int(py1 - (py1 - py0) * (v / ymax))
        if i > 0:
            draw.line([(px0 + 1, yy), (px1, yy)], fill=(232, 236, 244), width=1)
        t = f"{int(round(v))}"
        tb = draw.textbbox((0, 0), t, font=f_lbl)
        draw.text((px0 - 10 - (tb[2] - tb[0]), yy - 8), t, fill=(90, 102, 120), font=f_lbl)

    draw.text((x0 + 10, (py0 + py1) // 2 - 10), ylabel, fill=(75, 86, 104), font=f_lbl)

    n_groups = len(groups)
    n_series = len(series)
    gw = (px1 - px0) / n_groups
    bar_area = gw * 0.76
    bw = bar_area / n_series

    for gi, gname in enumerate(groups):
        gx_center = px0 + gw * (gi + 0.5)
        start_x = gx_center - bar_area / 2
        top_y_group = py1
        for si, (_, color, vals) in enumerate(series):
            val = vals[gi]
            bh = max(2, int((val / ymax) * (py1 - py0)))
            bx0 = int(start_x + si * bw) + 2
            bx1 = int(start_x + (si + 1) * bw) - 2
            by0 = py1 - bh
            top_y_group = min(top_y_group, by0)
            draw.rectangle([bx0, by0, bx1, py1 - 1], fill=color)
            if True:
                vt = val_fmt.format(val)
                vb = draw.textbbox((0, 0), vt, font=f_val)
                vw = vb[2] - vb[0]
                draw.text(((bx0 + bx1 - vw) // 2, by0 - 16), vt, fill=(28, 36, 50), font=f_val)

        if badges and badges[gi]:
            bt = badges[gi]
            bb = draw.textbbox((0, 0), bt, font=f_badge)
            bw_txt = bb[2] - bb[0]
            by_b = max(py0 - 18, top_y_group - 36)
            draw.text((int(gx_center - bw_txt / 2), by_b), bt, fill=badge_color, font=f_badge)

        lines = gname.split("\n")
        for li, line in enumerate(lines):
            lb = draw.textbbox((0, 0), line, font=f_lbl)
            lw = lb[2] - lb[0]
            draw.text((int(gx_center - lw / 2), py1 + 8 + li * 16), line, fill=(40, 50, 68), font=f_lbl)

    total_lw = 0
    for sname, _, _ in series:
        total_lw += 22 + draw.textbbox((0, 0), sname, font=f_leg)[2] + 24
    lx = max(x0 + 20, (x0 + x1 - total_lw) // 2)
    ly = y1 - 30
    for sname, color, _ in series:
        draw.rectangle([lx, ly + 2, lx + 14, ly + 15], fill=color)
        draw.text((lx + 20, ly), sname, fill=(40, 50, 68), font=f_leg)
        lx += 20 + draw.textbbox((0, 0), sname, font=f_leg)[2] + 24


def draw_single_bar_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    subtitle: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    colors: list[tuple[int, int, int]],
    ymax: float,
    badges: list[str] | None = None,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 255), outline=(218, 224, 234), width=2)
    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_lbl = load_font(13)
    f_val = load_font(13, bold=True)
    f_badge = load_font(13, bold=True)

    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((x0 + x1 - tw) // 2, y0 + 12), title, fill=(18, 26, 42), font=f_title)
    sw = draw.textbbox((0, 0), subtitle, font=f_sub)[2]
    draw.text(((x0 + x1 - sw) // 2, y0 + 38), subtitle, fill=(92, 104, 122), font=f_sub)

    px0, py0, px1, py1 = x0 + 70, y0 + 74, x1 - 24, y1 - 74
    draw.line([(px0, py0), (px0, py1)], fill=(65, 76, 94), width=2)
    draw.line([(px0, py1), (px1, py1)], fill=(65, 76, 94), width=2)

    for i in range(6):
        v = ymax * i / 5
        yy = int(py1 - (py1 - py0) * (v / ymax))
        if i > 0:
            draw.line([(px0 + 1, yy), (px1, yy)], fill=(232, 236, 244), width=1)
        t = f"{int(round(v))}"
        tb = draw.textbbox((0, 0), t, font=f_lbl)
        draw.text((px0 - 10 - (tb[2] - tb[0]), yy - 8), t, fill=(90, 102, 120), font=f_lbl)

    draw.text((x0 + 10, (py0 + py1) // 2 - 10), ylabel, fill=(75, 86, 104), font=f_lbl)

    n = len(labels)
    gw = (px1 - px0) / n
    bw = gw * 0.56
    for i, (lab, val, col) in enumerate(zip(labels, values, colors)):
        cx = px0 + gw * (i + 0.5)
        bx0, bx1 = int(cx - bw / 2), int(cx + bw / 2)
        bh = max(2, int((val / ymax) * (py1 - py0)))
        by0 = py1 - bh
        draw.rectangle([bx0, by0, bx1, py1 - 1], fill=col)
        vt = f"{val:.1f}"
        vb = draw.textbbox((0, 0), vt, font=f_val)
        draw.text((int(cx - (vb[2] - vb[0]) / 2), by0 - 18), vt, fill=(28, 36, 50), font=f_val)
        if badges and badges[i]:
            bt = badges[i]
            bb = draw.textbbox((0, 0), bt, font=f_badge)
            draw.text((int(cx - (bb[2] - bb[0]) / 2), max(py0 - 16, by0 - 38)), bt, fill=col, font=f_badge)
        for li, line in enumerate(lab.split("\n")):
            lb = draw.textbbox((0, 0), line, font=f_lbl)
            draw.text((int(cx - (lb[2] - lb[0]) / 2), py1 + 8 + li * 16), line, fill=(40, 50, 68), font=f_lbl)


def main() -> None:
    W, H = 2240, 1260
    img = Image.new("RGB", (W, H), (247, 249, 252))
    draw = ImageDraw.Draw(img)

    f_main = load_font(29, bold=True)
    f_sub = load_font(15)
    main_title = "LLR: Lossless Logit Regrafting — Real-GPU Benchmark Suite (7B to 32B Transformers & 27B Dense Hybrid)"
    sub_title = "NVIDIA L4 24GB (7B/8B BF16, Rowwise FP8, Fused W4A16 v2)  |  Blackwell G4 96GB (Qwen3-32B + Basalt 27B SM120 Tree)"
    mw = draw.textbbox((0, 0), main_title, font=f_main)[2]
    draw.text(((W - mw) // 2, 16), main_title, fill=(15, 23, 42), font=f_main)
    sw = draw.textbbox((0, 0), sub_title, font=f_sub)[2]
    draw.text(((W - sw) // 2, 54), sub_title, fill=(71, 85, 105), font=f_sub)

    # Panel A (Top-Left): Cross-Family BF16 Lossless Speedup on NVIDIA L4
    draw_grouped_bar_panel(
        draw,
        (24, 88, 1108, 656),
        "A. Cross-Family BF16 Throughput on NVIDIA L4 (N=16-24, 256 tok)",
        "Same LLR Triton Dynamic-KV GQA kernel for both Vanilla Spec & LLR (Zero model code edits)",
        "tok/s",
        [
            "Qwen3-8B\nCode-Edit",
            "Qwen3-8B\nHumanEval",
            "Llama-3.1-8B\nCode-Edit",
            "Llama-3.1-8B\nHumanEval",
            "Qwen2.5-7B\nCode-Edit (G=7)",
            "Qwen2.5-7B\nGSM8K (G=7)",
        ],
        [
            ("AR (HF SDPA)", (148, 163, 184), [14.4, 14.4, 14.9, 15.0, 16.2, 16.2]),
            ("Vanilla Spec (Triton)", (37, 99, 235), [41.9, 43.8, 51.8, 51.7, 28.8, 28.2]),
            ("LLR Full (Ours)", (220, 38, 38), [60.2, 57.7, 61.3, 54.2, 43.0, 34.5]),
        ],
        ymax=75,
        badges=["4.18x (+44%)", "4.00x (+32%)", "4.10x (+19%)", "3.62x (+5%)", "2.66x (+50%)", "2.13x (+22%)"],
    )

    # Panel B (Top-Right): Roofline Fusion + Zero-Dep Quantization across 8B (L4) AND 32B (Blackwell G4)!
    draw_grouped_bar_panel(
        draw,
        (1132, 88, 2216, 656),
        "B. Roofline Fusion + Zero-Dep Quantization + 32B Scale (0/96 >0.5 Gap)",
        "L4 8B (5.73 GiB -> 112.3 tok/s, 7.80x)  |  Blackwell G4 Qwen3-32B (BF16 111.0; W4A16 20.1 GiB -> 128.0, 6.34x)",
        "tok/s",
        [
            "8B FP8\nL4 (8.9G)",
            "8B Fused+W4\nCE L4 (5.7G)",
            "8B Fused+W4\nHE L4 (5.7G)",
            "32B BF16\nCE G4 (63.8G)",
            "32B Fused+W4\nCE G4 (20.1G)",
            "32B Fused+W4\nHE G4 (20.1G)",
        ],
        [
            ("Target AR", (148, 163, 184), [23.0, 45.8, 47.1, 20.2, 59.4, 60.3]),
            ("Zero-Draft LLR (0G)", (16, 185, 129), [72.1, 97.4, 61.2, 63.4, 84.1, 52.3]),
            ("Vanilla E3 Tree", (37, 99, 235), [63.1, 77.1, 74.2, 84.7, 104.8, 94.9]),
            ("LLR Ultra (Ours)", (220, 38, 38), [95.6, 112.3, 95.0, 111.0, 128.0, 107.2]),
        ],
        ymax=145,
        badges=["6.64x (+51%)", "7.80x (+46%)", "6.59x (+28%)", "5.50x (+31%)", "6.34x (+22%)", "5.28x (+13%)"],
    )

    # Panel C (Bottom-Left): Complete 6-Step Incremental Ablation (including A3!) + Tier-2 Corpus Proof
    draw_single_bar_panel(
        draw,
        (24, 678, 1108, 1236),
        "C. Full 6-Step Incremental Ablation (N=32) & External Tier-2 Corpus",
        "Qwen3-8B BF16 on L4 (256 tok): all 6 steps shown transparently (including A3 standalone -2.3%)",
        "tok/s",
        [
            "AR\nSDPA",
            "A0: E3\nChain",
            "A1: E3\nTree",
            "A2: +Trit\nGQA",
            "A3: +3-Way\nRegraft",
            "A4: +SfxFP\n& Bank",
            "A5: Full\n+EMA",
            "Tier-1\nOnly",
            "+Tier-2\nCorpus",
        ],
        [14.4, 30.6, 37.0, 41.1, 40.1, 49.0, 49.9, 39.5, 42.0],
        [
            (148, 163, 184),
            (100, 116, 139),
            (71, 85, 105),
            (37, 99, 235),
            (180, 83, 9),
            (234, 88, 12),
            (220, 38, 38),
            (13, 148, 136),
            (5, 150, 105),
        ],
        ymax=60,
        badges=["1.00x", "2.12x", "2.56x", "+11.1%", "-2.3%", "+19.3%", "+21.5%", "49/57", "+6.5%"],
    )

    # Panel D (Bottom-Right): Blackwell G4 96GB End-to-End SM120 Multi-Branch Tree Verifier inside Basalt (11/11 Bit-Exact!)
    draw_grouped_bar_panel(
        draw,
        (1132, 678, 2216, 1236),
        "D. Blackwell G4 Hybrid GDN+GQA (Basalt 27B SM120 Tree — 11/11 Bit-Exact!)",
        "Qwen3.8-27B NVFP4 (AR=84.9) | GDN T16: 37.0 us (2 blk/SM) & GQA Tail MMA: 0.000e+00 -> 11/11 Exact All Modes",
        "tok/s",
        [
            "Code-Edit\nPeak (CE-3)",
            "Code-Edit\nCategory",
            "GSM8K\nMath",
            "Structured\nJSON",
            "HumanEval\nCode",
            "Overall\nMean (11p)",
        ],
        [
            ("Basalt 1D Chain16 (11/11)", (59, 130, 246), [574.8, 564.9, 458.7, 397.7, 364.4, 437.8]),
            ("SM120 Tree T<=32 (11/11)", (234, 88, 12), [673.9, 573.7, 442.8, 403.6, 369.5, 438.3]),
            ("SM120 Tree T<=16 (11/11)", (220, 38, 38), [620.2, 580.0, 457.2, 414.4, 374.8, 447.6]),
        ],
        ymax=780,
        badges=["+17.2% (T32)", "+2.7%", "-0.3%", "+4.2%", "+2.9%", "5.27x (+2.2%)"],
        badge_color=(15, 118, 110),
    )

    out_path = pathlib.Path(__file__).resolve().parent.parent / "assets" / "llr_l4_hero.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    paper_path = pathlib.Path(__file__).resolve().parent.parent / "paper" / "llr_l4_hero.png"
    img.save(paper_path)
    print(f"Saved 4-panel publication chart -> {out_path} & {paper_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
