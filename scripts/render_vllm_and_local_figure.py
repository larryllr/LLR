#!/usr/bin/env python3
"""Render Figure 4: Production vLLM V1 Continuous Batching (LLR v2 & LLR-EAGLE3 v2) & RTX 4080 Cross-Stack.

Pure Pillow (zero matplotlib dependency), matching the card aesthetic of `llr_l4_hero.png`
and `llr_mechanics_scaling.png`, reading every value directly from archived JSON artifacts:
  - Panel A: Stock vLLM 0.34.0 Zero-Extra-VRAM Continuous Batching (B=1,4,8,16) on NVIDIA L4 (Qwen3-8B BF16)
  - Panel B: Stock vLLM 0.34.0 Neural EAGLE-3 vs One-Click LLR-EAGLE3 v2 (Qwen3-8B + EAGLE-3 on L4)
  - Panel C: Stock vLLM 0.34.0 Zero-Extra-VRAM Continuous Batching (B=1,4,8,16) on RTX 4080 (Qwen3-1.7B BF16)
  - Panel D: Same-Machine RTX 4080 12 GiB Cross-Stack Comparison (Windows FP8 vs WSL2 Triton INT4 vs vLLM)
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
        ("/mnt/c/Windows/Fonts/segoeuib.ttf" if bold else "/mnt/c/Windows/Fonts/segoeui.ttf"),
        ("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        ("/mnt/c/Windows/Fonts/arialbd.ttf" if bold else "/mnt/c/Windows/Fonts/arial.ttf"),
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
    comp_map: dict,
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

    c_ar = (148, 163, 184)
    c_ng = (245, 158, 11)
    c_sf = (59, 130, 246)
    c_llr = (5, 150, 105)
    leg_items = [("vLLM AR", c_ar), ("vLLM ngram", c_ng), ("vLLM suffix", c_sf), ("LLR v2 plugin (Ours)", c_llr)]
    lx = x0 + 22
    ly = y0 + 72
    for name, col in leg_items:
        draw.rounded_rectangle([lx, ly + 2, lx + 14, ly + 16], radius=3, fill=col)
        draw.text((lx + 20, ly), name, font=f_leg, fill=(30, 41, 59))
        bb = draw.textbbox((0, 0), name, font=f_leg)
        lx += (bb[2] - bb[0]) + 34

    px0, py0, px1, py1 = x0 + 74, y0 + 114, x1 - 24, y1 - 66
    pw = px1 - px0
    ph = py1 - py0

    for yt in y_ticks:
        yy = py1 - (yt / y_max) * ph
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240), width=1)
        _text_right(draw, px0 - 10, yy - 8, f"{yt}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)

    batches = ["1", "4", "8", "16"]
    methods = [("ar", c_ar), ("ngram", c_ng), ("suffix", c_sf), ("llr", c_llr)]
    grp_w = pw / len(batches)
    bar_w = grp_w * 0.175
    gap = bar_w * 0.15

    for gi, b in enumerate(batches):
        cx = px0 + (gi + 0.5) * grp_w
        total_w = 4 * bar_w + 3 * gap
        start_x = cx - total_w / 2.0
        for mi, (m, col) in enumerate(methods):
            val = comp_map[b][m]["agg_tps"]
            bx0 = start_x + mi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)

            if m == "llr":
                r_sf = comp_map[b]["llr"]["agg_tps"] / comp_map[b]["suffix"]["agg_tps"]
                pct_sf = (r_sf - 1.0) * 100.0
                r_ar = comp_map[b]["llr"]["agg_tps"] / comp_map[b]["ar"]["agg_tps"]
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 34, f"+{pct_sf:.1f}%", f_val, (6, 95, 70))
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 19, f"({r_ar:.2f}x)", f_val, (15, 118, 110))
            elif m == "ngram" and b == "16":
                r_ar = comp_map[b]["ngram"]["agg_tps"] / comp_map[b]["ar"]["agg_tps"]
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 18, f"{r_ar:.2f}x", f_val, (180, 83, 9))

        _text_center(draw, cx, py1 + 10, f"B = {b}", f_lbl, (15, 23, 42))
        p95_sf = comp_map[b]["suffix"]["e2e_p95_ms"]
        p95_ll = comp_map[b]["llr"]["e2e_p95_ms"]
        p95_pct = (p95_ll / max(p95_sf, 1e-6) - 1.0) * 100.0
        _text_center(draw, cx, py1 + 31, f"P95 {p95_pct:+.1f}%", f_axis, (6, 95, 70))

    draw.text((x0 + 16, y0 + 94), "tok/s", font=f_axis, fill=(100, 116, 139))


def draw_eagle3_v2_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    e3_data: dict,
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

    draw.text((x0 + 22, y0 + 16), "(B) Stock vLLM 0.34.0 Neural EAGLE-3 vs. LLR-EAGLE3 v3 (L4)", font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), "Qwen3-8B BF16 + SM89 FP8 Draft (B=1 per-domain; 32/32 exact; wins 4/4 domains)", font=f_sub, fill=(71, 85, 105))

    c_e5 = (148, 163, 184)
    c_e8 = (99, 102, 241)
    c_l8 = (16, 185, 129)
    c_l16 = (4, 120, 87)
    leg_items = [
        ("vLLM eagle3 (K=5)", c_e5),
        ("vLLM eagle3 (K=8)", c_e8),
        ("LLR-E3 v3 FP8 (K=8)", c_l8),
        ("LLR-E3 v3 FP8 (K=16)", c_l16),
    ]
    lx = x0 + 22
    ly = y0 + 72
    for name, col in leg_items:
        draw.rounded_rectangle([lx, ly + 2, lx + 13, ly + 15], radius=3, fill=col)
        draw.text((lx + 18, ly), name, font=f_leg, fill=(30, 41, 59))
        bb = draw.textbbox((0, 0), name, font=f_leg)
        lx += (bb[2] - bb[0]) + 34

    px0, py0, px1, py1 = x0 + 68, y0 + 114, x1 - 24, y1 - 66
    pw = px1 - px0
    ph = py1 - py0
    y_max = 115.0
    for yt in [0, 20, 40, 60, 80, 100]:
        yy = py1 - (yt / y_max) * ph
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240), width=1)
        _text_right(draw, px0 - 10, yy - 8, f"{yt}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)

    res = e3_data["results"]
    def _d(mode: str, dom: str | None) -> float:
        b1 = res[mode]["by_batch"]["1"]
        return b1["agg_tps"] if dom is None else b1["domain_breakdown_b1"][dom]["tps"]

    b8_gain = (e3_data["comparisons"]["8"]["llr_eagle3_k8"]["speedup_vs_eagle3_k8"]["ratio"] - 1.0) * 100.0
    groups = [
        ("All (32p)", f"B=8: +{b8_gain:.1f}%", None),
        ("Code-Edit", "8 prompts", "code_edit"),
        ("Struct JSON", "8 prompts", "structured_json"),
        ("CodeGen", "8 prompts", "codegen"),
        ("GSM8K", "8 prompts", "gsm8k"),
    ]
    grp_w = pw / len(groups)
    bar_w = grp_w * 0.175
    gap = bar_w * 0.14

    for gi, (g1, g2, dom) in enumerate(groups):
        cx = px0 + (gi + 0.5) * grp_w
        total_w = 4 * bar_w + 3 * gap
        start_x = cx - total_w / 2.0
        vals = [
            (_d("eagle3_k5", dom), c_e5, "e5"),
            (_d("eagle3_k8", dom), c_e8, "e8"),
            (_d("llr_eagle3_k8", dom), c_l8, "l8"),
            (_d("llr_eagle3_k16", dom), c_l16, "l16"),
        ]
        v_e8 = vals[1][0]
        for mi, (val, col, tag) in enumerate(vals):
            bx0 = start_x + mi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)

            if tag == "l8" and dom in (None, "codegen", "gsm8k"):
                pct = (val / v_e8 - 1.0) * 100.0
                col_t = (6, 95, 70) if pct >= 0 else (100, 116, 139)
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 31, f"{pct:+.1f}%", f_val, col_t)
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 16, f"{val:.1f}", f_lbl2, col_t)
            elif tag == "l16" and dom in ("code_edit", "structured_json"):
                pct = (val / v_e8 - 1.0) * 100.0
                lbl_top = f"{val / v_e8:.2f}x" if dom == "structured_json" else f"+{pct:.0f}%"
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 31, lbl_top, f_val, (6, 95, 70))
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 16, f"{val:.1f}", f_lbl2, (6, 95, 70))

        _text_center(draw, cx, py1 + 10, g1, f_lbl, (15, 23, 42))
        _text_center(draw, cx, py1 + 30, g2, f_lbl2, (6, 95, 70) if dom is None else (100, 116, 139))

    draw.text((x0 + 16, y0 + 94), "tok/s", font=f_axis, fill=(100, 116, 139))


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

    draw.text((x0 + 22, y0 + 16), "(D) Same-Machine RTX 4080 12 GiB Cross-Stack (B=1)", font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), "Native Windows FP8 vs. WSL2 Triton W4A16 INT4 vs. Stock vLLM 0.34.0", font=f_sub, fill=(71, 85, 105))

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

    px0, py0, px1, py1 = x0 + 68, y0 + 114, x1 - 24, y1 - 66
    pw = px1 - px0
    ph = py1 - py0
    y_max = 250.0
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

    draw.text((x0 + 16, y0 + 94), "tok/s", font=f_axis, fill=(100, 116, 139))


def main() -> int:
    l4_base = _load(REPO / "outputs_l4_paper/l4_rev5_vllm_qwen3_8b_concurrent.json")
    l4_v2 = _load(REPO / "outputs_l4_paper/l4_vllm_llr_v2.json")
    l4_e3 = _load(REPO / "outputs_l4_paper/l4_vllm_eagle3_v3.json")
    rtx_vllm = _load(REPO / "outputs_local_4080/local_4080_vllm_concurrent.json")
    wsl_8b = _load(REPO / "outputs_local_4080/local_4080_wsl_int4.json")["suite_c_8b_int4_wsl2_triton"]
    rtx_win = _load(REPO / "outputs_local_4080/local_4080_win_rev5.json")
    win_8b = rtx_win["suite_b_8b_fp8_eagle3"]
    win_17 = rtx_win["suite_a_1_7b_bf16"]

    # Merge AR/ngram from l4_base with fresh LLR v2 / suffix from l4_v2
    l4_comp = {}
    for b in ["1", "4", "8", "16"]:
        l4_comp[b] = {
            "ar": l4_base["comparisons"][b]["ar"],
            "ngram": l4_base["comparisons"][b]["ngram"],
            "suffix": l4_v2["comparisons"][b]["suffix"],
            "llr": l4_v2["comparisons"][b]["llr"],
        }

    W, H = 1920, 1120
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad = 20
    gap = 18
    pw = (W - 2 * pad - gap) // 2
    ph = (H - 2 * pad - gap) // 2
    box_a = (pad, pad, pad + pw, pad + ph)
    box_b = (pad + pw + gap, pad, W - pad, pad + ph)
    box_c = (pad, pad + ph + gap, pad + pw, H - pad)
    box_d = (pad + pw + gap, pad + ph + gap, W - pad, H - pad)

    draw_vllm_panel(
        draw, box_a, l4_comp,
        "(A) Stock vLLM 0.34.0 No-Draft-Model LLR v2: Qwen3-8B (L4)",
        "Offline wave cold-corpus (K=8, ~4 MiB state); green: LLR v2 vs. suffix & AR",
        y_max=275.0, y_ticks=[0, 50, 100, 150, 200, 250],
    )
    draw_eagle3_v2_panel(draw, box_b, l4_e3)
    draw_vllm_panel(
        draw, box_c, rtx_vllm["comparisons"],
        "(C) Stock vLLM 0.34.0 No-Draft-Model LLR v2: Qwen3-1.7B (RTX 4080)",
        "Same physical 12 GiB laptop GPU via WSL2 (K=8, 32/32 exact vs. suffix)",
        y_max=1750.0, y_ticks=[0, 300, 600, 900, 1200, 1500],
    )
    draw_rtx_cross_stack_panel(draw, box_d, win_8b, wsl_8b, win_17, rtx_vllm)

    for dst in [REPO / "paper/llr_vllm_local.png", REPO / "assets/llr_vllm_local.png"]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, format="PNG", optimize=True)
        print(f"Saved {dst} ({dst.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
