#!/usr/bin/env python3
"""Render Figure 4: Production vLLM V1 Continuous Batching & Cross-Platform RTX 4080 Evaluation.

Pure Pillow (zero matplotlib dependency), matching the card aesthetic of `llr_l4_hero.png`
and `llr_mechanics_scaling.png`, reading every value directly from archived JSON artifacts:
  - Panel A: Stock vLLM 0.34.0 Continuous Batching (B=1,4,8,16) on NVIDIA L4 (Qwen3-8B BF16)
  - Panel B: Stock vLLM 0.34.0 Continuous Batching (B=1,4,8,16) on RTX 4080 Laptop (Qwen3-1.7B BF16)
  - Panel C: Same-Machine RTX 4080 12 GiB Cross-Stack Comparison (Windows FP8 vs WSL2 Triton INT4 vs vLLM)
"""
from __future__ import annotations

import json
import pathlib
from PIL import Image, ImageDraw, ImageFont

REPO = pathlib.Path(__file__).resolve().parents[1]


def _load(p: pathlib.Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8-sig"))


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


def _text_center(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, fill) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    w = bb[2] - bb[0]
    draw.text((cx - w / 2.0, y), text, font=font, fill=fill)


def _text_right(draw: ImageDraw.ImageDraw, rx: float, y: float, text: str, font, fill) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    w = bb[2] - bb[0]
    draw.text((rx - w, y), text, font=font, fill=fill)


def draw_vllm_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    data: dict,
    title: str,
    subtitle: str,
    y_max: float,
    y_ticks: list[int],
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(252, 253, 255), outline=(215, 222, 234), width=2)

    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_axis = load_font(13)
    f_lbl = load_font(14, bold=True)
    f_val = load_font(12, bold=True)
    f_leg = load_font(13)

    draw.text((x0 + 22, y0 + 16), title, font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), subtitle, font=f_sub, fill=(71, 85, 105))

    # Legend row
    c_ar = (148, 163, 184)
    c_ng = (245, 158, 11)
    c_sf = (59, 130, 246)
    c_llr = (5, 150, 105)
    leg_items = [("vLLM AR", c_ar), ("vLLM ngram", c_ng), ("vLLM suffix", c_sf), ("LLR plugin (Ours)", c_llr)]
    lx = x0 + 22
    ly = y0 + 72
    for name, col in leg_items:
        draw.rounded_rectangle([lx, ly + 2, lx + 14, ly + 16], radius=3, fill=col)
        draw.text((lx + 20, ly), name, font=f_leg, fill=(30, 41, 59))
        bb = draw.textbbox((0, 0), name, font=f_leg)
        lx += (bb[2] - bb[0]) + 38

    # Plot area
    px0, py0, px1, py1 = x0 + 74, y0 + 112, x1 - 24, y1 - 66
    pw = px1 - px0
    ph = py1 - py0

    # Gridlines & Y labels
    for yt in y_ticks:
        yy = py1 - (yt / y_max) * ph
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240), width=1)
        _text_right(draw, px0 - 10, yy - 8, f"{yt}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)

    batches = ["1", "4", "8", "16"]
    methods = [("ar", c_ar), ("ngram", c_ng), ("suffix", c_sf), ("llr", c_llr)]
    n_grp = len(batches)
    grp_w = pw / n_grp
    bar_w = grp_w * 0.175
    gap = bar_w * 0.15

    for gi, b in enumerate(batches):
        cx = px0 + (gi + 0.5) * grp_w
        total_w = 4 * bar_w + 3 * gap
        start_x = cx - total_w / 2.0
        for mi, (m, col) in enumerate(methods):
            val = data["comparisons"][b][m]["agg_tps"]
            bx0 = start_x + mi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)

            if m == "llr":
                r_sf = data["comparisons"][b]["llr"]["speedup_vs_suffix"]["ratio"]
                pct_sf = (r_sf - 1.0) * 100.0
                r_ar = data["comparisons"][b]["llr"]["speedup_vs_ar"]["ratio"]
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 34, f"+{pct_sf:.1f}%", f_val, (6, 95, 70))
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 19, f"({r_ar:.2f}x)", f_val, (15, 118, 110))
            elif m == "ngram" and b == "16":
                r_ar = data["comparisons"][b]["ngram"]["speedup_vs_ar"]["ratio"]
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 18, f"{r_ar:.2f}x", f_val, (180, 83, 9))

        # X-axis label & P95 delta footer
        _text_center(draw, cx, py1 + 10, f"B = {b}", f_lbl, (15, 23, 42))
        p95_sf = data["comparisons"][b]["suffix"]["e2e_p95_ms"]
        p95_ll = data["comparisons"][b]["llr"]["e2e_p95_ms"]
        p95_pct = (p95_ll / max(p95_sf, 1e-6) - 1.0) * 100.0
        _text_center(draw, cx, py1 + 31, f"P95 {p95_pct:+.1f}%", f_axis, (6, 95, 70))

    draw.text((x0 + 16, y0 + 92), "tok/s", font=f_axis, fill=(100, 116, 139))


def draw_rtx_cross_stack_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    win_8b: dict,
    wsl_8b: dict,
    win_17: dict,
    rtx_vllm: dict,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(252, 253, 255), outline=(215, 222, 234), width=2)

    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_axis = load_font(13)
    f_lbl = load_font(13, bold=True)
    f_lbl2 = load_font(12)
    f_val = load_font(12, bold=True)
    f_leg = load_font(12)

    draw.text((x0 + 22, y0 + 16), "(C) Same-Machine RTX 4080 12 GiB Cross-Stack", font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), "Native Windows vs. WSL2 Triton W4A16 INT4 vs. Stock vLLM (B=1)", font=f_sub, fill=(71, 85, 105))

    c_ar = (148, 163, 184)
    c_v1 = (99, 102, 241)
    c_zd = (14, 165, 233)
    c_llr = (5, 150, 105)
    leg_items = [("AR", c_ar), ("E3 / vLLM suffix", c_v1), ("Zero-Draft LLR", c_zd), ("Full / vLLM LLR", c_llr)]
    lx = x0 + 22
    ly = y0 + 72
    for name, col in leg_items:
        draw.rounded_rectangle([lx, ly + 2, lx + 13, ly + 15], radius=3, fill=col)
        draw.text((lx + 18, ly), name, font=f_leg, fill=(30, 41, 59))
        bb = draw.textbbox((0, 0), name, font=f_leg)
        lx += (bb[2] - bb[0]) + 28

    px0, py0, px1, py1 = x0 + 68, y0 + 112, x1 - 24, y1 - 66
    pw = px1 - px0
    ph = py1 - py0
    y_max = 240.0
    for yt in [0, 50, 100, 150, 200]:
        yy = py1 - (yt / y_max) * ph
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240), width=1)
        _text_right(draw, px0 - 10, yy - 8, f"{yt}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)

    groups = [
        (
            "8B Win FP8",
            "9.4G (no Trit.)",
            [
                (win_8b["short_all"]["llr_vs_ar"]["base_tps"], c_ar, False),
                (win_8b["short_all"]["v1_vs_ar"]["cand_tps"], c_v1, False),
                (win_8b["short_all"]["zd_vs_ar"]["cand_tps"], c_zd, False),
                (win_8b["short_all"]["llr_vs_ar"]["cand_tps"], c_llr, True),
            ],
            f"{win_8b['short_all']['llr_vs_ar']['speedup_x']:.2f}x",
        ),
        (
            "8B WSL2 INT4",
            "6.2G (Triton)",
            [
                (wsl_8b["short_all"]["llr_vs_ar"]["base_tps"], c_ar, False),
                (wsl_8b["short_all"]["v1_vs_ar"]["cand_tps"], c_v1, False),
                (wsl_8b["short_all"]["zd_vs_ar"]["cand_tps"], c_zd, False),
                (wsl_8b["short_all"]["llr_vs_ar"]["cand_tps"], c_llr, True),
            ],
            f"{wsl_8b['short_all']['llr_vs_ar']['speedup_x']:.2f}x",
        ),
        (
            "1.7B Win BF16",
            "3.8G (PyTorch)",
            [
                (win_17["short_all_zd_vs_ar"]["base_tps"], c_ar, False),
                (win_17["short_all_zd_vs_ar"]["cand_tps"], c_zd, True),
            ],
            f"{win_17['short_all_zd_vs_ar']['speedup_x']:.2f}x",
        ),
        (
            "1.7B vLLM B=1",
            "WSL2 CUDA Gr.",
            [
                (rtx_vllm["comparisons"]["1"]["ar"]["agg_tps"], c_ar, False),
                (rtx_vllm["comparisons"]["1"]["suffix"]["agg_tps"], c_v1, False),
                (rtx_vllm["comparisons"]["1"]["llr"]["agg_tps"], c_llr, True),
            ],
            f"{rtx_vllm['comparisons']['1']['llr']['speedup_vs_ar']['ratio']:.2f}x",
        ),
    ]

    grp_w = pw / len(groups)
    bar_w = grp_w * 0.19
    gap = bar_w * 0.16

    for gi, (g1, g2, bars_spec, peak_mult) in enumerate(groups):
        cx = px0 + (gi + 0.5) * grp_w
        nb = len(bars_spec)
        total_w = nb * bar_w + (nb - 1) * gap
        start_x = cx - total_w / 2.0
        for bi, (val, col, is_peak) in enumerate(bars_spec):
            bx0 = start_x + bi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)
            if is_peak:
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 33, f"{val:.1f}", f_val, (6, 95, 70))
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 18, f"({peak_mult})", f_val, (15, 118, 110))
            elif bi == 0:
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 17, f"{val:.0f}", f_lbl2, (71, 85, 105))

        _text_center(draw, cx, py1 + 10, g1, f_lbl, (15, 23, 42))
        _text_center(draw, cx, py1 + 29, g2, f_lbl2, (100, 116, 139))

    draw.text((x0 + 16, y0 + 92), "tok/s", font=f_axis, fill=(100, 116, 139))


def main() -> int:
    l4_vllm = _load(REPO / "outputs_l4_paper/l4_rev5_vllm_qwen3_8b_concurrent.json")
    rtx_vllm = _load(REPO / "outputs_local_4080/local_4080_vllm_concurrent.json")
    wsl_8b = _load(REPO / "outputs_local_4080/local_4080_wsl_int4.json")["suite_c_8b_int4_wsl2_triton"]
    rtx_win = _load(REPO / "outputs_local_4080/local_4080_win_rev5.json")
    win_8b = rtx_win["suite_b_8b_fp8_eagle3"]
    win_17 = rtx_win["suite_a_1_7b_bf16"]

    W, H = 2280, 620
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad = 20
    gap = 18
    pw = (W - 2 * pad - 2 * gap) // 3
    box_a = (pad, pad, pad + pw, H - pad)
    box_b = (pad + pw + gap, pad, pad + 2 * pw + gap, H - pad)
    box_c = (pad + 2 * (pw + gap), pad, W - pad, H - pad)

    draw_vllm_panel(
        draw, box_a, l4_vllm,
        "(A) Stock vLLM 0.34.0: Qwen3-8B (L4 24 GiB)",
        "Cold-corpus continuous batching (K=8); green: LLR vs. suffix & AR",
        y_max=265.0, y_ticks=[0, 50, 100, 150, 200, 250],
    )
    draw_vllm_panel(
        draw, box_b, rtx_vllm,
        "(B) Stock vLLM 0.34.0: Qwen3-1.7B (RTX 4080)",
        "Same physical 12 GiB laptop GPU via WSL2 (K=8, 0 patches)",
        y_max=1650.0, y_ticks=[0, 300, 600, 900, 1200, 1500],
    )
    draw_rtx_cross_stack_panel(draw, box_c, win_8b, wsl_8b, win_17, rtx_vllm)

    for dst in [REPO / "paper/llr_vllm_local.png", REPO / "assets/llr_vllm_local.png"]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, format="PNG", optimize=True)
        print(f"Saved {dst} ({dst.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
