#!/usr/bin/env python3
"""Render Figure 5: One-Click SGLang 2D-Tree LLR & Workspace Repo-Corpus Acceleration on NVIDIA L4.

Pure Pillow (zero matplotlib dependency), matching the exact card visual language of
`llr_l4_hero.png`, `llr_mechanics_scaling.png`, and `llr_vllm_local.png`, reading every
value directly from archived clean-commit JSON artifacts:
  - Panel (A): One-Click Zero-Patch SGLang 2D-Tree LLR (`llr-sglang-serve`, sglang==0.5.23
    EAGLEWorkerV2, D=32) vs Stock SGLang AR & Stock 2D EAGLE-3 (Overlap ON/OFF) on L4 Cold-Corpus.
  - Panel (B): Real Workspace Repo-Corpus Acceleration (`llr/` Python repo indexed in ~0.6s) across
    B in {1, 4, 8} comparing Stock vLLM `eagle3`, One-Click vLLM `llr_eagle3` v3 (K=16),
    Stock SGLang 2D `eagle3` (Overlap), and One-Click SGLang 2D-Tree LLR (D=32).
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


def draw_sglang_cold_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    sg_cold: dict,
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

    draw.text((x0 + 22, y0 + 16), "(A) One-Click SGLang 2D-Tree LLR: Cold-Corpus (L4, D=32)", font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), "Stock SGLang 0.5.23 EAGLEWorkerV2 (Qwen3-8B BF16 + EAGLE-3, B=1 domains & B=8)", font=f_sub, fill=(71, 85, 105))

    c_ar = (148, 163, 184)
    c_ov = (99, 102, 241)
    c_e3 = (59, 130, 246)
    c_llr = (5, 150, 105)
    leg_items = [
        ("SGLang AR", c_ar),
        ("SGLang 2D E3 (Overlap)", c_ov),
        ("SGLang 2D E3", c_e3),
        ("One-Click SGLang + LLR 2D (Ours)", c_llr),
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

    res = sg_cold["results"]
    def _d(mode: str, dom: str | None) -> float:
        b1 = res[mode]["by_batch"]["1"]
        return b1["agg_tps"] if dom is None else b1["domain_breakdown_b1"][dom]["tps"]

    b8_gain = (sg_cold["comparisons"]["8"]["sglang_llr_2d"]["speedup_vs_sglang_eagle3_overlap"]["ratio"] - 1.0) * 100.0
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
            (_d("sglang_ar", dom), c_ar, "ar"),
            (_d("sglang_eagle3_overlap", dom), c_ov, "ov"),
            (_d("sglang_eagle3", dom), c_e3, "e3"),
            (_d("sglang_llr_2d", dom), c_llr, "llr"),
        ]
        v_e3 = vals[2][0]
        v_ar = vals[0][0]
        for mi, (val, col, tag) in enumerate(vals):
            bx0 = start_x + mi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)

            if tag == "llr":
                pct = (val / v_e3 - 1.0) * 100.0
                col_t = (6, 95, 70) if pct >= 0 else (100, 116, 139)
                if dom is None:
                    top_lbl = f"+{pct:.1f}%"
                    sub_lbl = f"({val / v_ar:.2f}x AR)"
                elif dom == "structured_json":
                    top_lbl = f"{val / v_e3:.2f}x"
                    sub_lbl = f"{val:.1f}"
                else:
                    top_lbl = f"{pct:+.1f}%"
                    sub_lbl = f"{val:.1f}"
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 32, top_lbl, f_val, col_t)
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 16, sub_lbl, f_lbl2, col_t)

        _text_center(draw, cx, py1 + 10, g1, f_lbl, (15, 23, 42))
        _text_center(draw, cx, py1 + 30, g2, f_lbl2, (6, 95, 70) if dom is None else (100, 116, 139))

    draw.text((x0 + 16, y0 + 94), "tok/s", font=f_axis, fill=(100, 116, 139))


def draw_workspace_repo_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    vllm_repo: dict,
    sg_repo: dict,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(252, 253, 255), outline=(215, 222, 234), width=2)

    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_axis = load_font(13)
    f_lbl = load_font(14, bold=True)
    f_lbl2 = load_font(12)
    f_val = load_font(12, bold=True)
    f_leg = load_font(12)

    draw.text((x0 + 22, y0 + 16), "(B) One-Click Workspace Repo-Corpus Acceleration (L4, B=1,4,8)", font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), "Real llr/ codebase (127K-143K tok indexed in ~0.6s, 16 refactor/edit prompts, 16/16 exact parity)", font=f_sub, fill=(71, 85, 105))

    c_ve = (148, 163, 184)
    c_vl = (14, 165, 233)
    c_se = (99, 102, 241)
    c_sl = (5, 150, 105)
    leg_items = [
        ("vLLM eagle3 (K=8)", c_ve),
        ("vLLM LLR-E3 v3 (K=16)", c_vl),
        ("SGLang 2D E3 (Overlap)", c_se),
        ("SGLang + LLR 2D (D=32)", c_sl),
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
    y_max = 420.0
    for yt in [0, 80, 160, 240, 320, 400]:
        yy = py1 - (yt / y_max) * ph
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240), width=1)
        _text_right(draw, px0 - 10, yy - 8, f"{yt}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)

    batches = ["1", "4", "8"]
    grp_w = pw / len(batches)
    bar_w = grp_w * 0.175
    gap = bar_w * 0.16

    for gi, b in enumerate(batches):
        cx = px0 + (gi + 0.5) * grp_w
        total_w = 4 * bar_w + 3 * gap
        start_x = cx - total_w / 2.0

        ve = vllm_repo["comparisons"][b]["eagle3_k8"]["agg_tps"]
        vl = vllm_repo["comparisons"][b]["llr_eagle3_k16"]["agg_tps"]
        vr = vllm_repo["comparisons"][b]["llr_eagle3_k16"]["speedup_vs_eagle3_k8"]["ratio"]
        se = sg_repo["comparisons"][b]["sglang_eagle3_overlap"]["agg_tps"]
        sl = sg_repo["comparisons"][b]["sglang_llr_2d"]["agg_tps"]
        sr = sg_repo["comparisons"][b]["sglang_llr_2d"]["speedup_vs_sglang_eagle3_overlap"]["ratio"]

        bars = [
            (ve, c_ve, None, None),
            (vl, c_vl, f"{vr:.2f}x", (3, 105, 161)),
            (se, c_se, None, None),
            (sl, c_sl, f"{sr:.2f}x", (6, 95, 70)),
        ]
        for mi, (val, col, mult, tcol) in enumerate(bars):
            bx0 = start_x + mi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)
            if mult is not None and tcol is not None:
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 32, mult, f_val, tcol)
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 16, f"{val:.1f}", f_lbl2, tcol)
            else:
                _text_center(draw, (bx0 + bx1) / 2.0, by0 - 16, f"{val:.1f}", f_lbl2, (71, 85, 105))

        p95_se = sg_repo["comparisons"][b]["sglang_eagle3_overlap"]["e2e_p95_ms"]
        p95_sl = sg_repo["comparisons"][b]["sglang_llr_2d"]["e2e_p95_ms"]
        p95_drop = (p95_sl / max(p95_se, 1e-6) - 1.0) * 100.0
        _text_center(draw, cx, py1 + 10, f"B = {b}", f_lbl, (15, 23, 42))
        _text_center(draw, cx, py1 + 31, f"SGLang P95 {p95_drop:.1f}%", f_lbl2, (6, 95, 70))

    draw.text((x0 + 16, y0 + 94), "tok/s", font=f_axis, fill=(100, 116, 139))


def main() -> int:
    sg_cold = _load(REPO / "outputs_l4_paper/l4_sglang_2d_tree_bench.json")
    sg_repo = _load(REPO / "outputs_l4_paper/l4_sglang_2d_repo_corpus.json")
    vllm_repo = _load(REPO / "outputs_l4_paper/l4_vllm_repo_corpus.json")

    W, H = 1920, 590
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad = 20
    gap = 18
    pw = (W - 2 * pad - gap) // 2
    box_a = (pad, pad, pad + pw, H - pad)
    box_b = (pad + pw + gap, pad, W - pad, H - pad)

    draw_sglang_cold_panel(draw, box_a, sg_cold)
    draw_workspace_repo_panel(draw, box_b, vllm_repo, sg_repo)

    for dst in [REPO / "paper/llr_sglang_repo.png", REPO / "assets/llr_sglang_repo.png"]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, format="PNG", optimize=True)
        print(f"Saved {dst} ({dst.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
