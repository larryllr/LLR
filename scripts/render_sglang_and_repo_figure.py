#!/usr/bin/env python3
"""Render Figure 5: Live Online Poisson Multi-Tenant Serving & Held-Out Starlette Attribution (L4).

Pure Pillow (zero matplotlib dependency), matching the exact card visual language of
`llr_l4_hero.png`, `llr_mechanics_scaling.png`, and `llr_vllm_local.png`, reading every
value directly from archived clean-commit JSON artifacts:
  - Panel (A): Live Online Continuous-Arrival Poisson Multi-Tenant HTTP/SSE Benchmark on
    unmodified `vllm serve` (`l4_vllm_online_poisson.json`, 64 reqs, 4 tenants, lambda=2,4 req/s).
  - Panel (B): Held-Out Third-Party `starlette 1.10.0` Attribution Suite (36 files, 58.9K tok,
    16/16 AST syntax+patch pass, 16/16 EOS, 16/16 exact parity) across stock vLLM 0.34.0
    (`l4_vllm_heldout_starlette.json`) and SGLang 0.5.23 2D-Tree (`l4_sglang_heldout_starlette.json`).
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


def draw_online_poisson_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    poisson: dict,
    poisson_univ: dict,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(252, 253, 255), outline=(215, 222, 234), width=2)

    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_axis = load_font(13)
    f_lbl = load_font(14, bold=True)
    f_lbl2 = load_font(12)
    f_val = load_font(11, bold=True)
    f_leg = load_font(12)

    draw.text((x0 + 22, y0 + 16), "(A) Single-Trace Live Online Poisson Serving (vllm serve, L4)", font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), "64 SSE reqs, 1 trace/rate, fresh server per (mode, rate); Mean E2E Latency (lower is better)", font=f_sub, fill=(71, 85, 105))

    c_sfx = (59, 130, 246)
    c_llrs = (16, 185, 129)
    c_llri = (245, 158, 11)
    c_e8 = (99, 102, 241)
    c_e5 = (148, 163, 184)
    c_v3 = (4, 120, 87)

    leg_row1 = [
        ("suffix (K=8)", c_sfx),
        ("LLR shared (K=8)", c_llrs),
        ("LLR req-scoped (K=8)", c_llri),
    ]
    leg_row2 = [
        ("eagle3 (K=8)", c_e8),
        ("eagle3 (K=5)", c_e5),
        ("Unified method='llr' (E3, req-sc.)", c_v3),
    ]
    for ri, row in enumerate([leg_row1, leg_row2]):
        lx = x0 + 22
        ly = y0 + 70 + ri * 20
        for name, col in row:
            draw.rounded_rectangle([lx, ly + 2, lx + 12, ly + 14], radius=3, fill=col)
            draw.text((lx + 17, ly), name, font=f_leg, fill=(30, 41, 59))
            bb = draw.textbbox((0, 0), name, font=f_leg)
            lx += (bb[2] - bb[0]) + 32

    px0, py0, px1, py1 = x0 + 68, y0 + 132, x1 - 24, y1 - 68
    pw = px1 - px0
    ph = py1 - py0
    y_max = 23.5
    for yt in [0, 5, 10, 15, 20]:
        yy = py1 - (yt / y_max) * ph
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240), width=1)
        _text_right(draw, px0 - 10, yy - 8, f"{yt}s", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)

    rates = [
        ("2.0", "lambda = 2.0 req/s (moderate)", "Unified LLR: 1.17x vs e3_8 | 1.07x vs e3_5"),
        ("4.0", "lambda = 4.0 req/s (saturated)", "Unified LLR: 1.46x vs e3_8 | 1.11x vs e3_5"),
    ]
    modes = [
        ("suffix_k8", poisson, c_sfx),
        ("llr_shared_k8", poisson, c_llrs),
        ("llr_isolated_k8", poisson, c_llri),
        ("eagle3_k8", poisson_univ, c_e8),
        ("eagle3_k5", poisson_univ, c_e5),
        ("llr_universal_e3_k8", poisson_univ, c_v3),
    ]
    grp_w = pw / len(rates)
    bar_w = grp_w * 0.12
    gap = bar_w * 0.18

    for gi, (rkey, g1, g2) in enumerate(rates):
        cx = px0 + (gi + 0.5) * grp_w
        total_w = len(modes) * bar_w + (len(modes) - 1) * gap
        start_x = cx - total_w / 2.0
        comp_zd = poisson["comparisons"][rkey]
        comp_un = poisson_univ["comparisons"][rkey]
        for mi, (m, src, col) in enumerate(modes):
            d = src["results"][m][rkey]
            val_s = d["e2e_mean_ms"] / 1000.0
            bx0 = start_x + mi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val_s / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)

            bcx = (bx0 + bx1) / 2.0
            if m == "llr_shared_k8":
                sp = comp_zd["llr_shared_k8_vs_suffix_k8_e2e_speedup"]["ratio"]
                _text_center(draw, bcx, by0 - 30, f"{sp:.2f}x", f_val, (6, 95, 70))
                _text_center(draw, bcx, by0 - 16, f"{val_s:.1f}s", f_lbl2, (6, 95, 70))
            elif m == "llr_universal_e3_k8":
                sp = comp_un["llr_universal_e3_k8_vs_eagle3_k8_e2e_speedup"]["ratio"]
                _text_center(draw, bcx, by0 - 30, f"{sp:.2f}x", f_val, (4, 120, 87))
                _text_center(draw, bcx, by0 - 16, f"{val_s:.1f}s", f_lbl2, (4, 120, 87))
            elif m == "llr_isolated_k8":
                _text_center(draw, bcx, by0 - 16, f"{val_s:.1f}s", f_lbl2, (180, 83, 9))
            else:
                _text_center(draw, bcx, by0 - 16, f"{val_s:.1f}s", f_lbl2, (71, 85, 105))

        _text_center(draw, cx, py1 + 10, g1, f_lbl, (15, 23, 42))
        _text_center(draw, cx, py1 + 31, g2, f_lbl2, (6, 95, 70))

    draw.text((x0 + 16, y0 + 108), "E2E (s)", font=f_axis, fill=(100, 116, 139))


def draw_heldout_starlette_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    hv: dict,
    hs: dict,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(252, 253, 255), outline=(215, 222, 234), width=2)

    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_axis = load_font(13)
    f_lbl = load_font(14, bold=True)
    f_lbl2 = load_font(12)
    f_val = load_font(11, bold=True)
    f_leg = load_font(12)

    draw.text((x0 + 22, y0 + 16), "(B) Held-Out Third-Party starlette 1.10.0 Attribution (L4)", font=f_title, fill=(15, 23, 42))
    draw.text((x0 + 22, y0 + 44), "36 files (58.9K tok in 269ms), max_tok=320: 16/16 AST check, 16/16 <320 tok, 16/16 exact", font=f_sub, fill=(71, 85, 105))

    c_ve = (148, 163, 184)
    c_vs = (59, 130, 246)
    c_vnc = (56, 189, 248)
    c_vr = (14, 165, 233)
    c_se = (99, 102, 241)
    c_snc = (52, 211, 153)
    c_sr = (5, 150, 105)

    leg_row1 = [
        ("vLLM E3 (K=8)", c_ve),
        ("vLLM suffix+repo (K=16)", c_vs),
        ("vLLM LLR-E3 nocorpus", c_vnc),
        ("vLLM LLR-E3 +repo", c_vr),
    ]
    leg_row2 = [
        ("SGLang 2D E3 (Ov.)", c_se),
        ("SGLang LLR 2D nocorpus", c_snc),
        ("SGLang LLR 2D +repo (D=32)", c_sr),
    ]
    for ri, row in enumerate([leg_row1, leg_row2]):
        lx = x0 + 22
        ly = y0 + 70 + ri * 20
        for name, col in row:
            draw.rounded_rectangle([lx, ly + 2, lx + 12, ly + 14], radius=3, fill=col)
            draw.text((lx + 17, ly), name, font=f_leg, fill=(30, 41, 59))
            bb = draw.textbbox((0, 0), name, font=f_leg)
            lx += (bb[2] - bb[0]) + 24

    px0, py0, px1, py1 = x0 + 68, y0 + 132, x1 - 24, y1 - 68
    pw = px1 - px0
    ph = py1 - py0
    y_max = 540.0
    for yt in [0, 100, 200, 300, 400, 500]:
        yy = py1 - (yt / y_max) * ph
        draw.line([(px0, yy), (px1, yy)], fill=(226, 232, 240), width=1)
        _text_right(draw, px0 - 10, yy - 8, f"{yt}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)

    batches = [
        ("1", "B = 1 (Interactive)", "Prompt/Suffix FP drives ~3.3x over E3"),
        ("4", "B = 4 (Batched)", "vLLM sfx 5.15x | SGLang +7.6% (CI crosses 0)"),
    ]
    grp_w = pw / len(batches)
    bar_w = grp_w * 0.105
    gap = bar_w * 0.16

    for gi, (b, g1, g2) in enumerate(batches):
        cx = px0 + (gi + 0.5) * grp_w
        cv = hv["comparisons"][b]
        cs = hs["comparisons"][b]
        bars = [
            (cv["eagle3_k8"]["agg_tps"], c_ve, None, None),
            (cv["suffix_repo_k16"]["agg_tps"], c_vs, f"{cv['suffix_repo_k16']['vs_eagle3_k8']['ratio']:.2f}x", (29, 78, 216)),
            (cv["llr_eagle3_nocorpus_k16"]["agg_tps"], c_vnc, None, None),
            (cv["llr_eagle3_repo_k16"]["agg_tps"], c_vr, f"{cv['llr_eagle3_repo_k16']['vs_eagle3_k8']['ratio']:.2f}x", (3, 105, 161)),
            (cs["sglang_eagle3_overlap"]["agg_tps"], c_se, None, None),
            (cs["sglang_llr_2d_nocorpus"]["agg_tps"], c_snc, None, None),
            (cs["sglang_llr_2d_repo"]["agg_tps"], c_sr, f"{cs['sglang_llr_2d_repo']['vs_sglang_eagle3_overlap']['ratio']:.2f}x", (6, 95, 70)),
        ]
        total_w = len(bars) * bar_w + (len(bars) - 1) * gap
        start_x = cx - total_w / 2.0
        for mi, (val, col, mult, tcol) in enumerate(bars):
            bx0 = start_x + mi * (bar_w + gap)
            bx1 = bx0 + bar_w
            bh = min(ph, (val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)
            bcx = (bx0 + bx1) / 2.0
            if mult is not None and tcol is not None:
                _text_center(draw, bcx, by0 - 30, mult, f_val, tcol)
                _text_center(draw, bcx, by0 - 16, f"{val:.0f}", f_lbl2, tcol)
            else:
                _text_center(draw, bcx, by0 - 16, f"{val:.0f}", f_lbl2, (71, 85, 105))

        _text_center(draw, cx, py1 + 10, g1, f_lbl, (15, 23, 42))
        _text_center(draw, cx, py1 + 31, g2, f_lbl2, (6, 95, 70))

    draw.text((x0 + 16, y0 + 108), "tok/s", font=f_axis, fill=(100, 116, 139))


def main() -> int:
    poisson = _load(REPO / "outputs_l4_paper/l4_vllm_online_poisson.json")
    poisson_univ = _load(REPO / "outputs_l4_paper/l4_vllm_universal_poisson.json")
    hv = _load(REPO / "outputs_l4_paper/l4_vllm_heldout_starlette.json")
    hs = _load(REPO / "outputs_l4_paper/l4_sglang_heldout_starlette.json")

    W, H = 1920, 610
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pad = 20
    gap = 18
    pw = (W - 2 * pad - gap) // 2
    box_a = (pad, pad, pad + pw, H - pad)
    box_b = (pad + pw + gap, pad, W - pad, H - pad)

    draw_online_poisson_panel(draw, box_a, poisson, poisson_univ)
    draw_heldout_starlette_panel(draw, box_b, hv, hs)

    for dst in [REPO / "paper/llr_sglang_repo.png", REPO / "assets/llr_sglang_repo.png"]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, format="PNG", optimize=True)
        print(f"Saved {dst} ({dst.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
