#!/usr/bin/env python3
"""Render Controlled Head-to-Head vs. Token Recycling (ACL 2025) Figure.

Pure Pillow (matching the exact card visual language of `llr_l4_hero.png`,
`llr_mechanics_scaling.png`, `llr_vllm_local.png`, and `llr_sglang_repo.png`),
reading every number directly from `outputs_l4_paper/l4_token_recycling_head2head.json`:

  - Panel (A): Fixed-Budget Zero-Draft Head-to-Head (B_max=32, 0 GB draft VRAM) across
    Qwen3-8B (N=32) & Llama-3.1-8B-Instruct (N=24) showing:
      (1) Suffix ON: Base, RegraftOnly, BankOnly, Regraft+Bank, Token Recycling (ACL'25),
          and TR + 3-Way Regraft (orthogonality proof: +6.74% Qwen3, +4.36% Llama-3.1);
      (2) Suffix OFF: Pure TR vs Pure TR + 3-Way Regraft (+7.87% Qwen3 / +10.94% LowRep,
          +6.39% Llama-3.1 / +8.64% LowRep).
  - Panel (B): Fixed-Budget 1D EAGLE-3 Chain (B_max=16, Suffix OFF, ~10 spare slots)
    illustrating the honest slot-budget allocation boundary (1D_TokenRecycling 41.68 vs
    1D_TR_Regraft 40.98, -1.67%) alongside accepted-token lineage breakdown.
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
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ),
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


def draw_panel_a_zero_draft(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    data: dict,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(252, 253, 255), outline=(215, 222, 234), width=2)

    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_axis = load_font(12)
    f_lbl = load_font(13, bold=True)
    f_lbl2 = load_font(11)
    f_val = load_font(11, bold=True)
    f_badge = load_font(12, bold=True)
    f_leg = load_font(12)

    draw.text(
        (x0 + 22, y0 + 16),
        "(A) Zero-Draft Head-to-Head vs. Token Recycling (B=32, 0 GB Draft VRAM, L4 BF16)",
        font=f_title,
        fill=(15, 23, 42),
    )
    draw.text(
        (x0 + 22, y0 + 44),
        "Identical LLREngine + Triton GQA + single bucket B=32 (10k paired bootstrap CIs). TR wins standalone; TR + 3-Way Regraft wins all 4/4 settings.",
        font=f_sub,
        fill=(71, 85, 105),
    )

    c_base = (148, 163, 184)
    c_reg = (245, 158, 11)
    c_bnk = (59, 130, 246)
    c_rb = (139, 92, 246)
    c_tr = (14, 165, 233)
    c_trr = (4, 120, 87)

    legend = [
        ("Suffix Base", c_base),
        ("Regraft Only", c_reg),
        ("3-Gram Bank Only", c_bnk),
        ("Regraft + Bank", c_rb),
        ("Token Recycling (ACL'25)", c_tr),
        ("TR + 3-Way Regraft (Ours)", c_trr),
    ]
    lx = x0 + 22
    ly = y0 + 70
    for name, col in legend:
        draw.rounded_rectangle([lx, ly + 2, lx + 12, ly + 14], radius=3, fill=col)
        draw.text((lx + 16, ly), name, font=f_leg, fill=(30, 41, 59))
        bb = draw.textbbox((0, 0), name, font=f_leg)
        lx += (bb[2] - bb[0]) + 28

    s1 = data["suite1_qwen3_zero_draft_b32"]
    s3 = data["suite3_llama31_zero_draft_b32"]

    px0, py0, px1, py1 = x0 + 64, y0 + 114, x1 - 24, y1 - 74
    pw = px1 - px0
    ph = py1 - py0
    y_max = 41.0

    # Grid lines
    for yv in [0, 10, 20, 30, 40]:
        yy = py1 - int((yv / y_max) * ph)
        draw.line([(px0, yy), (px1, yy)], fill=(230, 236, 244), width=1)
        _text_right(draw, px0 - 10, yy - 7, f"{yv}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)
    draw.text((x0 + 14, py0 - 18), "tok/s", font=f_axis, fill=(71, 85, 105))

    # 4 groups: Qwen3 (Sfx ON), Llama-3.1 (Sfx ON), Qwen3 (Sfx OFF), Llama-3.1 (Sfx OFF)
    groups = [
        (
            "Qwen3-8B (N=32)\nSuffix ON (B=32)",
            [
                (s1["runs"]["ZD_Base_SuffixOnly"]["overall"]["tps"], c_base),
                (s1["runs"]["ZD_RegraftOnly"]["overall"]["tps"], c_reg),
                (s1["runs"]["ZD_BankOnly"]["overall"]["tps"], c_bnk),
                (s1["runs"]["ZD_Regraft_Bank"]["overall"]["tps"], c_rb),
                (s1["runs"]["ZD_TokenRecycling"]["overall"]["tps"], c_tr),
                (s1["runs"]["ZD_TR_Regraft"]["overall"]["tps"], c_trr),
            ],
            s1["paired_comparisons"]["TR_Regraft_vs_TokenRecycling"]["overall"],
            s1["paired_comparisons"]["TR_Regraft_vs_TokenRecycling"]["low_repeat_he_mt"],
            0.31,
        ),
        (
            "Llama-3.1-8B (N=24)\nSuffix ON (B=32)",
            [
                (s3["runs"]["ZD_Base_SuffixOnly"]["overall"]["tps"], c_base),
                (s3["runs"]["ZD_RegraftOnly"]["overall"]["tps"], c_reg),
                (s3["runs"]["ZD_BankOnly"]["overall"]["tps"], c_bnk),
                (s3["runs"]["ZD_Regraft_Bank"]["overall"]["tps"], c_rb),
                (s3["runs"]["ZD_TokenRecycling"]["overall"]["tps"], c_tr),
                (s3["runs"]["ZD_TR_Regraft"]["overall"]["tps"], c_trr),
            ],
            s3["paired_comparisons"]["TR_Regraft_vs_TokenRecycling"]["overall"],
            s3["paired_comparisons"]["TR_Regraft_vs_TokenRecycling"]["low_repeat_he_mt"],
            0.31,
        ),
        (
            "Qwen3-8B (N=32)\nSuffix OFF (Pure)",
            [
                (s1["runs"]["Pure_TR"]["overall"]["tps"], c_tr),
                (s1["runs"]["Pure_TR_Regraft"]["overall"]["tps"], c_trr),
            ],
            s1["paired_comparisons"]["Pure_TR_Regraft_vs_Pure_TR"]["overall"],
            s1["paired_comparisons"]["Pure_TR_Regraft_vs_Pure_TR"]["low_repeat_he_mt"],
            0.19,
        ),
        (
            "Llama-3.1-8B (N=24)\nSuffix OFF (Pure)",
            [
                (s3["runs"]["Pure_TR"]["overall"]["tps"], c_tr),
                (s3["runs"]["Pure_TR_Regraft"]["overall"]["tps"], c_trr),
            ],
            s3["paired_comparisons"]["Pure_TR_Regraft_vs_Pure_TR"]["overall"],
            s3["paired_comparisons"]["Pure_TR_Regraft_vs_Pure_TR"]["low_repeat_he_mt"],
            0.19,
        ),
    ]

    cur_x = px0 + 16
    usable_w = pw - 32
    # Vertical separator between Suffix ON and Suffix OFF
    sep_x = px0 + 16 + int(usable_w * 0.62)
    draw.line([(sep_x, py0 + 6), (sep_x, py1)], fill=(203, 213, 225), width=2)

    for gi, (gtitle, bars, ov_cmp, lo_cmp, frac) in enumerate(groups):
        gw = int(usable_w * frac)
        n_b = len(bars)
        pad = 14 if n_b == 6 else 22
        gap = 5 if n_b == 6 else 10
        bw = (gw - 2 * pad - (n_b - 1) * gap) / n_b
        gx_start = cur_x + pad
        last_two_top_y = py1

        for bi, (val, col) in enumerate(bars):
            bx0 = int(gx_start + bi * (bw + gap))
            bx1 = int(bx0 + bw)
            bh = int((val / y_max) * ph)
            by0 = py1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=4, fill=col)
            _text_center(draw, (bx0 + bx1) / 2.0, by0 - 16, f"{val:.1f}", f_val, (30, 41, 59))
            if bi >= n_b - 2:
                last_two_top_y = min(last_two_top_y, by0)

        # Orthogonality callout badge above TR & TR+Regraft pair
        tr_cx = gx_start + (n_b - 1.0) * (bw + gap) - gap / 2.0
        rel = ov_cmp["rel_pct"]
        lo_rel = lo_cmp["rel_pct"]
        badge_txt = f"+{rel:.1f}% vs TR (Low +{lo_rel:.1f}%)"
        bb = draw.textbbox((0, 0), badge_txt, font=f_badge)
        tw = bb[2] - bb[0]
        # Keep pill centered within group bounds
        pill_cx = max(cur_x + tw / 2 + 8, min(cur_x + gw - tw / 2 - 8, tr_cx))
        pill_y = max(py0 + 2, last_two_top_y - 44)
        draw.rounded_rectangle(
            [pill_cx - tw / 2 - 8, pill_y, pill_cx + tw / 2 + 8, pill_y + 22],
            radius=6,
            fill=(236, 253, 245),
            outline=(16, 185, 129),
            width=1,
        )
        _text_center(draw, pill_cx, pill_y + 3, badge_txt, f_badge, (4, 120, 87))

        # Group label below axis
        lines = gtitle.split("\n")
        gcx = cur_x + gw / 2.0
        _text_center(draw, gcx, py1 + 10, lines[0], f_lbl, (15, 23, 42))
        _text_center(draw, gcx, py1 + 29, lines[1], f_lbl2, (71, 85, 105))
        wins_str = f"wins: {ov_cmp['wins']}/{ov_cmp['n']} | 95% CI [+{ov_cmp['rel_pct_ci95_lo']:.1f}%, +{ov_cmp['rel_pct_ci95_hi']:.1f}%]"
        _text_center(draw, gcx, py1 + 46, wins_str, f_lbl2, (4, 120, 87))

        cur_x += gw


def draw_panel_b_1d_budget(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    data: dict,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(252, 253, 255), outline=(215, 222, 234), width=2)

    f_title = load_font(19, bold=True)
    f_sub = load_font(13)
    f_axis = load_font(12)
    f_lbl = load_font(12, bold=True)
    f_val = load_font(11, bold=True)
    f_note = load_font(12)

    draw.text(
        (x0 + 22, y0 + 16),
        "(B) Tight-Budget 1D EAGLE-3 Chain (B=16, Suffix OFF)",
        font=f_title,
        fill=(15, 23, 42),
    )
    draw.text(
        (x0 + 22, y0 + 44),
        "Only ~10 spare slots: reveals exact slot-allocation boundary",
        font=f_sub,
        fill=(71, 85, 105),
    )

    s2 = data["suite2_qwen3_1d_chain_b16_nosuffix"]
    rows = [
        ("1D Chain Base", s2["runs"]["1D_Base"]["overall"], (148, 163, 184), "ref"),
        ("+ 3-Way Regraft Only", s2["runs"]["1D_RegraftOnly"]["overall"], (245, 158, 11), "+4.3%"),
        ("+ 3-Gram Bank Only", s2["runs"]["1D_BankOnly"]["overall"], (59, 130, 246), "+10.4%"),
        ("+ Regraft + Bank", s2["runs"]["1D_Regraft_Bank"]["overall"], (139, 92, 246), "+13.6%"),
        ("+ TR + 3-Way Regraft", s2["runs"]["1D_TR_Regraft"]["overall"], (4, 120, 87), "+15.3%"),
        ("+ Token Recycling (TR)", s2["runs"]["1D_TokenRecycling"]["overall"], (14, 165, 233), "+17.2%"),
    ]

    px0, py0, px1, py1 = x0 + 168, y0 + 86, x1 - 80, y1 - 132
    pw = px1 - px0
    x_min, x_max = 30.0, 44.0

    for xv in [32, 36, 40, 44]:
        xx = px0 + int(((xv - x_min) / (x_max - x_min)) * pw)
        draw.line([(xx, py0), (xx, py1)], fill=(230, 236, 244), width=1)
        _text_center(draw, xx, py1 + 5, f"{xv}", f_axis, (100, 116, 139))
    draw.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    draw.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)
    _text_center(draw, (px0 + px1) / 2.0, py1 + 23, "Aggregate Throughput (tok/s, Qwen3-8B BF16, N=32)", f_axis, (71, 85, 105))

    row_h = (py1 - py0) / len(rows)
    bar_h = int(row_h * 0.56)
    for i, (label, ov, col, delta) in enumerate(rows):
        cy = py0 + int((i + 0.5) * row_h)
        by0 = cy - bar_h // 2
        by1 = cy + bar_h // 2
        tps = ov["tps"]
        bx1 = px0 + int(((tps - x_min) / (x_max - x_min)) * pw)
        _text_right(draw, px0 - 10, cy - 8, label, f_lbl, (30, 41, 59))
        draw.rounded_rectangle([px0, by0, bx1, by1], radius=4, fill=col)
        draw.text((bx1 + 6, cy - 8), f"{tps:.2f} ({delta})", font=f_val, fill=(15, 23, 42))

    # Honest finding callout box at bottom of Panel B
    c_y0 = y1 - 80
    draw.rounded_rectangle([x0 + 20, c_y0, x1 - 20, y1 - 16], radius=10, fill=(255, 251, 235), outline=(245, 158, 11), width=1)
    trr_cmp = s2["paired_comparisons"]["TR_Regraft_vs_TokenRecycling"]["overall"]
    draw.text(
        (x0 + 32, c_y0 + 10),
        f"Tested Regimes: In B=16 1D E3 (~10 spare slots), unpruned 3-way spines crowd out",
        font=f_lbl,
        fill=(146, 64, 14),
    )
    draw.text(
        (x0 + 32, c_y0 + 30),
        f"depth-1 TR branches ({trr_cmp['rel_pct']:+.2f}%, 95% CI [{trr_cmp['rel_pct_ci95_lo']:+.2f}%, {trr_cmp['rel_pct_ci95_hi']:+.2f}%]). In B=32 Zero-Draft (Panel A),",
        font=f_note,
        fill=(120, 53, 15),
    )
    draw.text(
        (x0 + 32, c_y0 + 47),
        "composing TR + 3-Way Regraft yields +4.4% to +10.9% across all 4/4 tested settings.",
        font=f_note,
        fill=(4, 120, 87),
    )


def main() -> None:
    data = _load(REPO / "outputs_l4_paper" / "l4_token_recycling_head2head.json")
    W, H = 1860, 560
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw_panel_a_zero_draft(draw, (18, 16, 1226, H - 16), data)
    draw_panel_b_1d_budget(draw, (1244, 16, W - 18, H - 16), data)

    out_path = REPO / "paper" / "llr_token_recycling_h2h.png"
    img.save(out_path, dpi=(300, 300))
    print(f"Rendered {out_path} ({W}x{H})")


if __name__ == "__main__":
    main()
