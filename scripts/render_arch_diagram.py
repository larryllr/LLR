"""Render crisp publication-grade Figure 2 architecture diagram for LLR paper."""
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


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    lines: list[str],
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    title_color: tuple[int, int, int],
    radius: int = 14,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=3)
    f_t = load_font(20, bold=True)
    f_b = load_font(15)
    tb = draw.textbbox((0, 0), title, font=f_t)
    draw.text(((x0 + x1 - (tb[2] - tb[0])) // 2, y0 + 14), title, fill=title_color, font=f_t)
    y = y0 + 48
    for ln in lines:
        lb = draw.textbbox((0, 0), ln, font=f_b)
        draw.text(((x0 + x1 - (lb[2] - lb[0])) // 2, y), ln, fill=(38, 48, 66), font=f_b)
        y += 22


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int] = (51, 65, 85),
    width: int = 4,
    label: str = "",
    label_offset: tuple[int, int] = (0, -22),
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
    # Arrowhead
    import math
    ang = math.atan2(y1 - y0, x1 - x0)
    ah = 14
    a1 = (x1 - ah * math.cos(ang - 0.42), y1 - ah * math.sin(ang - 0.42))
    a2 = (x1 - ah * math.cos(ang + 0.42), y1 - ah * math.sin(ang + 0.42))
    draw.polygon([(x1, y1), a1, a2], fill=color)
    if label:
        f = load_font(14, bold=True)
        lb = draw.textbbox((0, 0), label, font=f)
        mx = (x0 + x1) // 2 + label_offset[0] - (lb[2] - lb[0]) // 2
        my = (y0 + y1) // 2 + label_offset[1]
        draw.text((mx, my), label, fill=color, font=f)


def main() -> None:
    W, H = 2100, 920
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_main = load_font(28, bold=True)
    f_sub = load_font(16)
    mt = "LLR (Lossless Logit Regrafting) — End-to-End Multi-Source Speculative Tree & Roofline Verification Architecture"
    st = "100% Causal Proposals -> Exact Multi-Branch Residual Verification -> Zero-Cost Counterfactual Salvage Loop (T=0 & T>0 Lossless)"
    mw = draw.textbbox((0, 0), mt, font=f_main)[2]
    draw.text(((W - mw) // 2, 18), mt, fill=(15, 23, 42), font=f_main)
    sw = draw.textbbox((0, 0), st, font=f_sub)[2]
    draw.text(((W - sw) // 2, 54), st, fill=(71, 85, 105), font=f_sub)

    # Column 1: Causal Multi-Source Proposal Inputs (Left)
    draw_box(
        draw, (30, 110, 490, 265),
        "1. Neural Beam Drafter (Optional)",
        [
            "EAGLE-3 (FP8) / Small Draft / MTP",
            "Parallel Shared-KV Beam (Q=4)",
            "Skipped on Zero-Draft Fast-Path!",
        ],
        fill=(239, 246, 255), outline=(37, 99, 235), title_color=(29, 78, 216),
    )
    draw_box(
        draw, (30, 290, 490, 455),
        "2. Two-Tier Suffix Index (7.05 us C++17)",
        [
            "Tier-1: Session Prompt + History",
            "Tier-2: Persistent Repo / RAG Corpus",
            "VS Code / Cursor / llr-index-repo",
        ],
        fill=(236, 253, 245), outline=(5, 150, 105), title_color=(4, 120, 87),
    )
    draw_box(
        draw, (30, 480, 490, 645),
        "3. Counterfactual 3-Way Spine Salvage",
        [
            "Primary + Top-2 Sibling Spines",
            "Sub / Ins / Del Edit Alignment",
            "Exact p_cf Distributions for T > 0",
        ],
        fill=(254, 242, 242), outline=(220, 38, 38), title_color=(185, 28, 28),
    )
    draw_box(
        draw, (30, 670, 490, 825),
        "4. Online 3-Gram Target Bank",
        [
            "Harvested Free from ALL N Verify Rows",
            "Dual-Confirms Zero-Draft Fast-Path",
            "Spare-Slot Leaf Stitching (0 ms GPU)",
        ],
        fill=(255, 247, 237), outline=(234, 88, 12), title_color=(194, 65, 12),
    )

    # Column 2: Prefix-Merged Trie & Online Causal Controller
    draw_box(
        draw, (585, 225, 1020, 625),
        "Prefix-Merged Verification Trie",
        [
            "Strict Causal Priority Order:",
            "Suffix -> Bank -> Ins -> Sub -> Del -> Draft",
            "",
            "Online Causal Controllers:",
            "- EMA Adaptive Budget Controller",
            "- Hardware-Calibrated Sequoia DP",
            "- Dual-Confirmed Zero-Draft Fast-Path",
            "- Bucket-Aligned Leaf Stitching",
            "  (Zero Bucket-Upgrade Tax!)",
            "",
            "Output: Flattened Trie T_t (B in {16,32,48})",
        ],
        fill=(248, 250, 252), outline=(71, 85, 105), title_color=(15, 23, 42),
    )

    # Arrows Col 1 -> Col 2
    draw_arrow(draw, (490, 188), (585, 290), color=(37, 99, 235))
    draw_arrow(draw, (490, 372), (585, 380), color=(5, 150, 105))
    draw_arrow(draw, (490, 562), (585, 470), color=(220, 38, 38))
    draw_arrow(draw, (490, 748), (585, 565), color=(234, 88, 12))

    # Column 3: Roofline Target Forward Pass (Top-Right) & Hybrid Path (Bottom-Right)
    draw_box(
        draw, (1110, 125, 1585, 455),
        "Roofline Target Forward (1 Pass)",
        [
            "Zero-Model-Edit HF Registration:",
            "- Triton Dynamic-KV GQA Tree Attn",
            "  (0 repeat_kv, supports odd G=7)",
            "- 145x Fused F.rms_norm + GateUp",
            "- Single-Pass HBM Triton SwiGLU",
            "- Rowwise FP8 / Split-K W4A16 INT4",
            "- Static CUDA-Graph Buckets (16/32/48)",
            "L4 Qwen3-8B: B48 = 40.1 ms (5.73 GiB)",
        ],
        fill=(238, 242, 255), outline=(79, 70, 229), title_color=(67, 56, 202),
    )

    draw_box(
        draw, (1110, 495, 1585, 705),
        "Hybrid / Production Backends",
        [
            "- vLLM V1 General Plugin & SGLang Hook",
            "- Basalt C++20 Route C v3 (Blackwell G4)",
            "- Exact Fork-Join DeltaNetTreeVerifier",
            "  (5.33x State Mem Savings, 0.00e+00 err)",
        ],
        fill=(240, 253, 250), outline=(13, 148, 136), title_color=(15, 118, 110),
    )

    draw_arrow(draw, (1020, 350), (1110, 290), color=(79, 70, 229), label="T_t", label_offset=(0, -26))
    draw_arrow(draw, (1020, 520), (1110, 580), color=(13, 148, 136), label="Plugins", label_offset=(0, 18))

    # Column 4: Exact Multi-Branch Rejection Verifier + Feedback Recycling Loop
    draw_box(
        draw, (1670, 210, 2070, 580),
        "Exact Tree Rejection Verifier",
        [
            "Theorem 1 (100% Lossless):",
            "Sequential Multi-Branch Accept",
            "+ Exact Residual Resampling:",
            "p_res = norm(max(0, p - q_eff))",
            "(SparseMappedProbs: 0 dense 151K)",
            "",
            "Commit Accepted Path + Bonus y*",
            "Single-Launch Triton KV Compact",
            "(0.085 ms vs 1.994 ms -> 23.5x)",
        ],
        fill=(240, 253, 244), outline=(22, 163, 74), title_color=(21, 128, 61),
    )

    draw_arrow(draw, (1585, 290), (1670, 330), color=(22, 163, 74), label="Logits", label_offset=(0, -26))
    draw_arrow(draw, (1585, 580), (1670, 480), color=(13, 148, 136))

    # Feedback recycling loop along bottom!
    fb_color = (220, 38, 38)
    y_bot = 868
    draw.line([(1870, 580), (1870, y_bot)], fill=fb_color, width=4)
    draw.line([(1870, y_bot), (260, y_bot)], fill=fb_color, width=4)
    draw_arrow(draw, (260, y_bot), (260, 825), color=fb_color, width=4)
    draw.line([(535, y_bot), (535, 592)], fill=fb_color, width=3)
    draw_arrow(draw, (535, 592), (490, 592), color=fb_color, width=3)
    f_fb = load_font(16, bold=True)
    fb_txt = "Zero-Cost Counterfactual Feedback Loop: Harvest Rejected Subtree Logits -> 3-Way Spines + Online 3-Gram Bank + Tier-1/Tier-2 Commit"
    fbw = draw.textbbox((0, 0), fb_txt, font=f_fb)[2]
    draw.rectangle([(1120 - fbw // 2 - 12, y_bot - 16), (1120 + fbw // 2 + 12, y_bot + 14)], fill=(255, 255, 255))
    draw.text((1120 - fbw // 2, y_bot - 12), fb_txt, fill=fb_color, font=f_fb)

    root = pathlib.Path(__file__).resolve().parent.parent
    for rel in ("assets/llr_architecture.png", "paper/llr_architecture.png"):
        out = root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
