#!/usr/bin/env python3
"""Draw the five report figures from diagnostics and experiment measurements."""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INSIGHT = Path(__file__).resolve().parents[1] / "reference"
OUT = Path("figures")

# Okabe-Ito colorblind-safe & grayscale-distinguishable palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_DARK = "#1F2328"
C_GRAY = "#57606A"
C_LIGHT_BLUE = "#E6F2FA"
C_LIGHT_VERM = "#FDF0E6"
C_LIGHT_AMBER = "#FFF6DC"
C_LIGHT_GREEN = "#E6F6F0"
C_LIGHT_GRAY = "#F3F4F6"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8.3,
        "axes.labelsize": 8.3,
        "axes.titlesize": 8.6,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save_fig(fig, stem):
    pdf_path = OUT / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"Saved {pdf_path}")


def draw_box(ax, x, y, w, h, fc="white", ec=C_DARK, lw=0.8, ls="-", r=0.5, hatch=None, zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.1,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        hatch=hatch,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def draw_arrow(ax, x1, y1, x2, y2, col=C_DARK, lw=0.85, rad=0.0, ls="-", head=3.3):
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=f"-|>,head_length={head},head_width={head * 0.58}",
        color=col,
        lw=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=4,
    )
    ax.add_patch(a)


# ---------------------------------------------------------------------------
# Figure 1 (Single-Column): Minimalist Visual Intuition of Scan-Order Effect
# ---------------------------------------------------------------------------
def make_fig1():
    fig, ax = plt.subplots(figsize=(3.35, 1.72))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    # Row 1: Chronological (BLASST)
    ax.text(1.0, 42.5, "BLASST", fontsize=7.6, fontweight="bold", color=C_BLUE, va="center")
    ax.text(1.0, 36.2, "(chrono.)", fontsize=6.6, color=C_GRAY, va="center")

    row1 = [
        (21, "3", True, "$p\\!=\\!3$"),
        (43, "8", True, "$p\\!=\\!8$"),
        (65, "2", False, "$p\\!=\\!8$"),
    ]
    for idx, (tx, score, load_v, ptxt) in enumerate(row1):
        if load_v:
            draw_box(ax, tx, 34.5, 14.5, 11.0, fc=C_LIGHT_BLUE, ec=C_BLUE, lw=0.95, r=0.8)
            ax.text(
                tx + 7.25,
                41.2,
                score,
                fontsize=8.4,
                fontweight="bold",
                color=C_DARK,
                ha="center",
                va="center",
            )
            ax.text(tx + 7.25, 36.8, "Load $V$", fontsize=6.2, color=C_BLUE, ha="center", va="center")
        else:
            draw_box(ax, tx, 34.5, 14.5, 11.0, fc=C_LIGHT_GRAY, ec="#888888", lw=0.85, ls="--", r=0.8)
            ax.text(tx + 7.25, 41.2, score, fontsize=8.4, color=C_GRAY, ha="center", va="center")
            ax.text(tx + 7.25, 36.8, "Skip $V$", fontsize=6.2, color=C_GRAY, ha="center", va="center")
        ax.text(tx + 7.25, 48.2, ptxt, fontsize=6.5, color=C_GRAY, ha="center", va="center")
        if idx < 2:
            draw_arrow(ax, tx + 15.2, 40.0, tx + 21.3, 40.0, col=C_GRAY, lw=0.8, head=3.0)

    # Outcome pill Row 1
    draw_box(ax, 82.8, 35.8, 16.0, 8.4, fc="#FDECEC", ec="#C0392B", lw=0.75, r=0.7)
    ax.text(
        90.8,
        40.0,
        "2 $V$ loads",
        fontsize=6.9,
        fontweight="bold",
        color="#A93226",
        ha="center",
        va="center",
    )

    # Subtle divider
    ax.plot([1.0, 99.0], [29.5, 29.5], color="#DDDDDD", lw=0.65, ls=":")

    # Row 2: Fronting (Peak First)
    ax.text(1.0, 20.5, "Fronting", fontsize=7.6, fontweight="bold", color=C_VERM, va="center")
    ax.text(1.0, 14.2, "(peak 1st)", fontsize=6.6, color=C_GRAY, va="center")

    row2 = [
        (21, "8", True, "$p\\!=\\!8$"),
        (43, "3", False, "$p\\!=\\!8$"),
        (65, "2", False, "$p\\!=\\!8$"),
    ]
    for idx, (tx, score, load_v, ptxt) in enumerate(row2):
        if load_v:
            draw_box(ax, tx, 12.5, 14.5, 11.0, fc=C_LIGHT_AMBER, ec=C_VERM, lw=1.05, r=0.8)
            ax.text(
                tx + 7.25,
                19.2,
                score,
                fontsize=8.4,
                fontweight="bold",
                color=C_VERM,
                ha="center",
                va="center",
            )
            ax.text(
                tx + 7.25,
                14.8,
                "Load $V$",
                fontsize=6.2,
                fontweight="bold",
                color=C_VERM,
                ha="center",
                va="center",
            )
        else:
            draw_box(ax, tx, 12.5, 14.5, 11.0, fc=C_LIGHT_GRAY, ec="#888888", lw=0.85, ls="--", r=0.8)
            ax.text(tx + 7.25, 19.2, score, fontsize=8.4, color=C_GRAY, ha="center", va="center")
            ax.text(tx + 7.25, 14.8, "Skip $V$", fontsize=6.2, color=C_GRAY, ha="center", va="center")
        ax.text(
            tx + 7.25,
            26.0,
            ptxt,
            fontsize=6.5,
            color=C_VERM if idx == 0 else C_GRAY,
            fontweight="bold" if idx == 0 else "normal",
            ha="center",
            va="center",
        )
        if idx < 2:
            draw_arrow(ax, tx + 15.2, 18.0, tx + 21.3, 18.0, col=C_GRAY, lw=0.8, head=3.0)

    # Outcome pill Row 2
    draw_box(ax, 82.8, 13.8, 16.0, 8.4, fc=C_LIGHT_GREEN, ec=C_GREEN, lw=0.85, r=0.7)
    ax.text(
        90.8,
        18.0,
        "1 $V$ load",
        fontsize=6.9,
        fontweight="bold",
        color=C_GREEN,
        ha="center",
        va="center",
    )

    # Minimal bottom legend strip
    ax.text(
        50.0,
        3.2,
        "Tile max $QK^\\top$ score  |  cutoff $\\lambda\\!=\\!0.01$  |  $e^{3-8}\\!=\\!0.0067 < \\lambda$",
        fontsize=6.4,
        color=C_GRAY,
        ha="center",
        va="center",
    )

    save_fig(fig, "fig1_motivation_concept")


# ---------------------------------------------------------------------------
# Figure 2 (Double-Column): Empirical Diagnostics (Thresholds + Key Reuse)
# ---------------------------------------------------------------------------
def make_fig2(folder):
    rows1 = list(csv.DictReader((folder / "experiment1_layer_thresholds.csv").open()))
    layers = np.array([int(r["layer"]) for r in rows1])
    tile_run = np.array([float(r["blasst_lambda"]) for r in rows1])
    tile_glob = np.array([float(r["tile_global_max_lambda"]) for r in rows1])
    skv_run = np.array([float(r["single_kv_running_max_lambda"]) for r in rows1])
    skv_glob = np.array([float(r["ideal_single_kv_lambda"]) for r in rows1])

    rows2 = list(csv.DictReader((folder / "experiment2_token_retention.csv").open()))
    centers = [2048, 4096, 6144, 8192]
    offsets = [1, 2, 4, 8]
    data2 = {(c, d): [] for c in centers for d in offsets}
    for r in rows2:
        data2[(int(r["context_center_tokens"]), int(r["future_offset_tokens"]))].append(
            float(r["mean_retention_percent"])
        )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.08), gridspec_kw={"width_ratios": [1.14, 0.86], "wspace": 0.24}
    )

    # Panel (a)
    ms, me = 3.3, 4
    ax1.semilogy(
        layers,
        tile_run,
        color=C_BLUE,
        ls="-",
        lw=1.4,
        marker="o",
        ms=ms,
        markevery=me,
        label="Tile, running max (BLASST)",
    )
    ax1.semilogy(
        layers,
        tile_glob,
        color=C_PURPLE,
        ls=":",
        lw=1.4,
        marker="D",
        ms=ms,
        markevery=me,
        label="Tile, global max (Oracle)",
    )
    ax1.semilogy(
        layers,
        skv_run,
        color=C_GREEN,
        ls="-.",
        lw=1.25,
        marker="^",
        ms=ms,
        markevery=me,
        label="Single KV, running max",
    )
    ax1.semilogy(
        layers,
        skv_glob,
        color=C_VERM,
        ls="--",
        lw=1.25,
        marker="s",
        ms=ms,
        markevery=me,
        label="Single KV, global max",
    )
    ax1.fill_between(layers, tile_glob, tile_run, color=C_BLUE, alpha=0.09)

    ax1.annotate(
        "",
        xy=(12, tile_glob[12] * 1.15),
        xytext=(12, tile_run[12] * 0.85),
        arrowprops={"arrowstyle": "<->", "color": C_DARK, "lw": 0.85, "shrinkA": 0, "shrinkB": 0},
    )
    ax1.text(
        13.1,
        0.0155,
        f"{np.median(tile_run / tile_glob):.1f}× median\n({min(tile_run / tile_glob):.1f}–{max(tile_run / tile_glob):.0f}×)",
        fontsize=6.6,
        fontweight="bold",
        color=C_DARK,
        va="center",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#CCCCCC", "lw": 0.5, "alpha": 0.95},
    )

    ax1.set_xlabel("Layer index")
    ax1.set_ylabel("50%-pruning threshold $\\lambda$")
    ax1.set_title("(a) Cold-start threshold inflation (Qwen3-4B, 8K)", fontsize=8.4, pad=4)
    ax1.set_xlim(-0.8, 35.8)
    ax1.set_ylim(2.5e-8, 2.5)
    ax1.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    ax1.set_xticks([0, 6, 12, 18, 24, 30, 35])
    ax1.grid(True, which="major", ls="--", lw=0.45, alpha=0.35)
    ax1.legend(
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.95,
        fontsize=6.1,
        handlelength=1.55,
        columnspacing=0.6,
        handletextpad=0.35,
    )

    # Panel (b)
    styles2 = {
        2048: (C_BLUE, "-", "o", "2K"),
        4096: (C_VERM, "--", "s", "4K"),
        6144: (C_GREEN, "-.", "^", "6K"),
        8192: (C_PURPLE, ":", "D", "8K"),
    }
    for c in centers:
        col, ls, mk, lab = styles2[c]
        ys = [statistics.mean(data2[(c, d)]) for d in offsets]
        ax2.plot(offsets, ys, color=col, ls=ls, lw=1.4, marker=mk, ms=3.9, label=f"{lab}")

    y8_1 = statistics.mean(data2[(8192, 1)])
    y8_8 = statistics.mean(data2[(8192, 8)])
    ax2.annotate(
        f"{y8_1:.1f}%",
        xy=(1, y8_1),
        xytext=(1.55, y8_1 + 1.4),
        fontsize=7.0,
        fontweight="bold",
        color=C_PURPLE,
        arrowprops={"arrowstyle": "-", "color": C_PURPLE, "lw": 0.6},
    )
    ax2.annotate(
        f"{y8_8:.1f}%",
        xy=(8, y8_8),
        xytext=(6.45, y8_8 + 2.2),
        fontsize=7.0,
        fontweight="bold",
        color=C_PURPLE,
        arrowprops={"arrowstyle": "-", "color": C_PURPLE, "lw": 0.6},
    )

    ax2.set_xlabel("Future token offset $\\Delta$")
    ax2.set_ylabel("Top-1% KV union retention (%)")
    ax2.set_title("(b) Cross-head top-key persistence", fontsize=8.4, pad=4)
    ax2.set_xlim(0.65, 8.35)
    ax2.set_ylim(38, 64.5)
    ax2.set_xticks(offsets)
    ax2.set_xticklabels([f"+{d}" for d in offsets])
    ax2.grid(True, ls="--", lw=0.45, alpha=0.35)
    ax2.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.95,
        fontsize=6.6,
        title="Context",
        title_fontsize=6.4,
        handlelength=1.6,
        columnspacing=0.7,
    )

    save_fig(fig, "fig2_diagnostics")


# ---------------------------------------------------------------------------
# Figure 3 (Double-Column): Minimalist Academic Method Architecture Diagram
# ---------------------------------------------------------------------------
def make_fig3():
    fig, ax = plt.subplots(figsize=(7.0, 2.38))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    # ---- Left Panel (a): History-Guided Logical Reordering ----
    draw_box(ax, 0.4, 1.0, 44.6, 40.0, fc="#FAFBFC", ec="#C5CCD4", lw=0.75, r=0.9, zorder=1)
    ax.text(
        22.7,
        38.8,
        "(a) History-Guided Logical Reordering",
        fontsize=8.0,
        fontweight="bold",
        color=C_DARK,
        ha="center",
        va="center",
    )

    # Row 1: Step t tiles
    ax.text(2.0, 34.4, "Step $t$", fontsize=6.7, fontweight="bold", color=C_BLUE, va="center")
    tiles = [
        (10.0, "Kept", [("A:1", False), ("B:3", True)], True),
        (22.2, "Kept", [("C:7", False), ("D:8", True)], True),
        (34.4, "Skip", [("E:1", False), ("F:2", False)], False),
    ]
    for tx, tag, toks, kept in tiles:
        fc = C_LIGHT_BLUE if kept else C_LIGHT_GRAY
        ec = C_BLUE if kept else "#999999"
        ls = "-" if kept else "--"
        draw_box(ax, tx, 29.6, 10.4, 6.2, fc=fc, ec=ec, lw=0.75, ls=ls, r=0.45)
        ax.text(
            tx + 5.2,
            34.7,
            tag,
            fontsize=5.8,
            fontweight="bold",
            color=C_BLUE if kept else C_GRAY,
            ha="center",
            va="center",
        )
        for j, (tlabel, is_max) in enumerate(toks):
            bx = tx + 0.55 + j * 4.85
            draw_box(
                ax,
                bx,
                30.2,
                4.45,
                3.1,
                fc=C_LIGHT_AMBER if is_max else "white",
                ec=C_VERM if is_max else "#BBBBBB",
                lw=0.85 if is_max else 0.5,
                r=0.3,
            )
            ax.text(
                bx + 2.22,
                31.75,
                tlabel,
                fontsize=5.9,
                fontweight="bold" if is_max else "normal",
                color=C_VERM if is_max else (C_DARK if kept else C_GRAY),
                ha="center",
                va="center",
            )

    # Clean arrow from Step t -> Logical Order (argmax + cumsum)
    draw_arrow(ax, 22.8, 29.3, 22.8, 23.6, col=C_VERM, lw=0.9, head=3.2)
    ax.text(
        24.0, 26.5, "argmax + stable cumsum", fontsize=6.0, fontweight="bold", color=C_VERM, va="center"
    )

    # Row 2: Logical Order array
    ax.text(
        2.0, 20.6, "\\texttt{Order}", fontsize=6.6, fontweight="bold", color=C_VERM, va="center"
    ) if False else None
    ax.text(
        2.0,
        20.6,
        "Order",
        fontsize=6.8,
        fontweight="bold",
        color=C_VERM,
        va="center",
        family="monospace",
    )
    ax.text(2.0, 17.5, "(step $t{+}1$)", fontsize=5.8, color=C_GRAY, va="center")

    order_slots = [
        ("B", "front"),
        ("D", "front"),
        ("A", "rest"),
        ("C", "rest"),
        ("E", "rest"),
        ("F", "rest"),
        ("G", "new"),
    ]
    ox_centers = {}
    x0 = 10.0
    sw = 4.5
    gap = 0.42
    for idx, (lbl, kind) in enumerate(order_slots):
        cx = x0 + idx * (sw + gap)
        ox_centers[lbl] = cx + sw / 2.0
        if kind == "front":
            fc, ec, tc, fw = C_LIGHT_AMBER, C_VERM, C_VERM, "bold"
        elif kind == "new":
            fc, ec, tc, fw = C_LIGHT_GREEN, C_GREEN, C_GREEN, "bold"
        else:
            fc, ec, tc, fw = "white", "#999999", C_DARK, "normal"
        draw_box(ax, cx, 17.6, sw, 4.4, fc=fc, ec=ec, lw=0.85 if kind != "rest" else 0.65, r=0.35)
        ax.text(
            cx + sw / 2.0, 19.8, lbl, fontsize=6.8, fontweight=fw, color=tc, ha="center", va="center"
        )

    # Prefix bracket above Order[0:2]
    ax.plot([x0, x0 + 2 * sw + gap], [23.0, 23.0], color=C_VERM, lw=1.2)
    ax.text(
        x0 + sw + gap / 2,
        24.5,
        "Prefix $P$",
        fontsize=6.2,
        fontweight="bold",
        color=C_VERM,
        ha="center",
        va="center",
    )

    # Row 3: Untouched Physical KV Cache
    ax.text(
        2.0, 8.2, "KV", fontsize=6.8, fontweight="bold", color=C_DARK, va="center", family="monospace"
    )
    ax.text(2.0, 5.1, "(untouched)", fontsize=5.6, color=C_GRAY, va="center")

    phys_slots = ["A", "B", "C", "D", "E", "F", "G"]
    px_centers = {}
    for idx, lbl in enumerate(phys_slots):
        cx = x0 + idx * (sw + gap)
        px_centers[lbl] = cx + sw / 2.0
        is_new = lbl == "G"
        draw_box(
            ax,
            cx,
            4.6,
            sw,
            4.4,
            fc=C_LIGHT_GREEN if is_new else "white",
            ec=C_GREEN if is_new else "#AAAAAA",
            lw=0.75 if is_new else 0.65,
            r=0.35,
        )
        ax.text(
            cx + sw / 2.0,
            6.8,
            lbl,
            fontsize=6.8,
            fontweight="bold" if is_new else "normal",
            color=C_GREEN if is_new else C_DARK,
            ha="center",
            va="center",
        )

    # Indirection arrows showing zero-copy mapping (highlight B, D, and subtle A/G)
    for lbl, col, lw, ls in [
        ("B", C_VERM, 0.85, "-"),
        ("D", C_VERM, 0.85, "-"),
        ("A", "#999999", 0.55, ":"),
        ("G", C_GREEN, 0.75, "-"),
    ]:
        draw_arrow(ax, ox_centers[lbl], 17.3, px_centers[lbl], 9.4, col=col, lw=lw, ls=ls, head=2.6)

    ax.text(
        26.8,
        2.3,
        "Zero KV copy  |  Exact RoPE preserved",
        fontsize=6.0,
        color=C_GRAY,
        ha="center",
        va="center",
        style="italic",
    )

    # Connector arrow between (a) and (b)
    draw_arrow(ax, 45.2, 21.0, 47.7, 21.0, col=C_DARK, lw=1.1, head=3.5)

    # ---- Right Panel (b): Shared-Prefix Split-KV Execution ----
    draw_box(ax, 47.9, 1.0, 51.7, 40.0, fc="#FAFBFC", ec="#C5CCD4", lw=0.75, r=0.9, zorder=1)
    ax.text(
        73.75,
        38.8,
        "(b) Shared-Prefix Split-KV Decode",
        fontsize=8.0,
        fontweight="bold",
        color=C_DARK,
        ha="center",
        va="center",
    )

    # Minimal column headers
    ax.text(
        62.4,
        34.8,
        "Shared Prefix $P$",
        fontsize=6.6,
        fontweight="bold",
        color=C_VERM,
        ha="center",
        va="center",
    )
    ax.text(
        79.3,
        34.8,
        "Disjoint Range",
        fontsize=6.6,
        fontweight="bold",
        color=C_BLUE,
        ha="center",
        va="center",
    )
    ax.text(
        93.8, 34.8, "Merge", fontsize=6.6, fontweight="bold", color=C_GREEN, ha="center", va="center"
    )

    ctas = [
        (
            "CTA 0",
            "Score $P$, kept $V$\n(update $\\mathrm{pm}$, $m$)",
            True,
            "Range $0\\,(\\geq\\!P)$\n(skip via $\\mathrm{pm}$)",
            26.2,
        ),
        (
            "CTA 1",
            "Score $P$ only\n(seed $\\mathrm{pm}$)",
            False,
            "Range $1$\n(skip via $\\mathrm{pm}$)",
            17.0,
        ),
        (
            "CTA $S\\!\\!-\\!\\!1$",
            "Score $P$ only\n(seed $\\mathrm{pm}$)",
            False,
            "Range $S\\!\\!-\\!\\!1$\n(skip via $\\mathrm{pm}$)",
            6.8,
        ),
    ]
    for cname, ptxt, is_owner, rtxt, cy in ctas:
        ax.text(
            48.8, cy + 3.1, cname, fontsize=6.6, fontweight="bold", color=C_DARK, ha="left", va="center"
        )
        draw_box(
            ax,
            55.6,
            cy,
            13.6,
            6.2,
            fc=C_LIGHT_AMBER if is_owner else "#FFFBF0",
            ec=C_VERM,
            lw=0.95 if is_owner else 0.75,
            ls="-" if is_owner else "--",
            hatch=None if is_owner else "///",
            zorder=2,
        )
        # white backing box behind text on hatched fill for crisp legibility
        if not is_owner:
            ax.add_patch(
                Rectangle((56.3, cy + 0.8), 12.2, 4.6, facecolor="#FFFDF7", edgecolor="none", zorder=2.5)
            )
        ax.text(
            62.4,
            cy + 3.1,
            ptxt,
            fontsize=5.9,
            fontweight="bold" if is_owner else "normal",
            color=C_DARK,
            ha="center",
            va="center",
            zorder=3,
        )
        draw_arrow(ax, 69.5, cy + 3.1, 72.5, cy + 3.1, col=C_VERM, lw=0.8, head=2.8)
        draw_box(ax, 72.7, cy, 13.2, 6.2, fc=C_LIGHT_BLUE, ec=C_BLUE, lw=0.8, r=0.5)
        ax.text(79.3, cy + 3.1, rtxt, fontsize=5.9, color=C_DARK, ha="center", va="center")
        draw_arrow(ax, 86.2, cy + 3.1, 89.4, 19.8, col=C_BLUE, lw=0.75, head=2.8)

    ax.text(51.6, 14.9, "$\\vdots$", fontsize=8.5, color=C_GRAY, ha="center", va="center")

    # Merge box
    draw_box(ax, 89.6, 13.8, 8.4, 12.0, fc=C_LIGHT_GREEN, ec=C_GREEN, lw=0.95, r=0.6)
    ax.text(
        93.8,
        22.0,
        "$O_s,\\,\\mathrm{LSE}_s$",
        fontsize=6.4,
        fontweight="bold",
        color=C_GREEN,
        ha="center",
        va="center",
    )
    ax.plot([90.7, 96.9], [19.5, 19.5], color=C_GREEN, lw=0.6, ls=":")
    ax.text(
        93.8, 16.7, "Output $O$", fontsize=6.3, fontweight="bold", color=C_DARK, ha="center", va="center"
    )

    # Compact visual legend at bottom of panel (b)
    draw_box(ax, 51.8, 2.2, 2.8, 2.0, fc=C_LIGHT_AMBER, ec=C_VERM, lw=0.8, r=0.2)
    ax.text(55.4, 3.2, "Owned ($K$ + kept $V$, once)", fontsize=5.8, color=C_DARK, va="center")
    draw_box(ax, 76.2, 2.2, 2.8, 2.0, fc="#FFFBF0", ec=C_VERM, lw=0.7, ls="--", hatch="///", r=0.2)
    ax.text(79.8, 3.2, "Seed ($K$ only, zero sync)", fontsize=5.8, color=C_DARK, va="center")

    save_fig(fig, "fig3_architecture")


# ---------------------------------------------------------------------------
# Figure 4 (Double-Column): Qwen3-8B Matched-CTA C4 Per-Layer Results
# ---------------------------------------------------------------------------
def make_fig4(m):
    layers = np.arange(36)
    b, o = m["blasst"], m["ours"]
    b_skip = np.array(b["per_layer_skip"]) * 100
    o_skip = np.array(o["per_layer_skip"]) * 100
    ctas = m["ctas"]
    sp = np.array(b["core_ms"]) / np.array(o["core_ms"])
    aggregate = sum(b["core_ms"]) / sum(o["core_ms"])
    peak = int(sp.argmax())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.05), gridspec_kw={"wspace": 0.23})

    ax1.plot(
        layers,
        o_skip,
        color=C_VERM,
        ls="-",
        lw=1.4,
        marker="s",
        ms=3.0,
        markevery=2,
        label="Fronting ($\\lambda_{\\mathrm{BLASST}}/5$, " + f"{o['skip']:.1%})",
    )
    ax1.plot(
        layers,
        b_skip,
        color=C_BLUE,
        ls="--",
        lw=1.3,
        marker="o",
        ms=3.0,
        markevery=2,
        label="BLASST (frozen $\\lambda$, " + f"{b['skip']:.1%})",
    )
    ax1.fill_between(
        layers, b_skip, o_skip, where=(o_skip >= b_skip), color=C_VERM, alpha=0.12, interpolate=True
    )
    ax1.set_xlabel("Layer index")
    ax1.set_ylabel("Whole-tile skip rate (%)")
    ax1.set_title("(a) Per-layer tile skipping (Qwen3-8B, 16K)", fontsize=8.4, pad=4)
    ax1.set_xlim(-0.8, 35.8)
    ax1.set_ylim(min(58, b_skip.min() - 3, o_skip.min() - 3), 100)
    ax1.set_xticks([0, 6, 12, 18, 24, 30, 35])
    ax1.grid(True, ls="--", lw=0.45, alpha=0.35)
    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.94,
        fontsize=6.6,
        handlelength=1.8,
    )

    cta_styles = {
        8: (C_PURPLE, "///", "8 CTAs (1 split)"),
        16: (C_GREEN, "//", "16 CTAs (2 splits)"),
        24: (C_VERM, "", "24 CTAs (3 splits)"),
        40: (C_BLUE, "...", "40 CTAs (5 splits)"),
    }
    used = set()
    for i in range(36):
        c = int(ctas[i])
        col, hatch, lab = cta_styles[c]
        ax2.bar(
            i,
            sp[i],
            width=0.76,
            color=col,
            edgecolor=C_DARK,
            linewidth=0.32,
            hatch=hatch,
            alpha=0.88,
            label=lab if c not in used else None,
        )
        used.add(c)

    ax2.axhline(1.0, color=C_DARK, ls="--", lw=0.85)
    ax2.axhline(aggregate, color=C_GREEN, ls="-.", lw=1, label=f"Aggregate ({aggregate:.2f}×)")
    ax2.annotate(
        f"{sp[peak]:.2f}× (L{peak})",
        xy=(peak, sp[peak]),
        xytext=(peak + 2 if peak < 24 else peak - 9, sp[peak] * 0.98),
        fontsize=6.8,
        fontweight="bold",
        color=C_VERM,
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 0.75},
    )

    ax2.set_xlabel("Layer index")
    ax2.set_ylabel("Warm core speedup ($\\times$ vs. BLASST)")
    ax2.set_title("(b) Per-layer warm core speedup (Qwen3-8B, 16K)", fontsize=8.4, pad=4)
    ax2.set_xlim(-0.8, 35.8)
    ax2.set_ylim(min(0.85, sp.min() * 0.95), max(2.16, sp.max() * 1.25))
    ax2.set_xticks([0, 6, 12, 18, 24, 30, 35])
    ax2.grid(True, axis="y", ls="--", lw=0.45, alpha=0.35)
    ax2.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.95,
        fontsize=6.3,
        handlelength=1.4,
        columnspacing=0.65,
    )

    save_fig(fig, "fig4_qwen8b_per_layer")


# ---------------------------------------------------------------------------
# Figure 5 (Double-Column): Qwen3-4B GovReport Scaling + Replay Skipping
# ---------------------------------------------------------------------------
def make_fig5(run, pruning):
    gpu = run["ours_gpu"]
    points = run["points"]
    totals = run["streams"]

    def values(key):
        return np.array([row[key] for row in points])

    mean_in = values("tokens") / 1000
    d1_ms = values(f"dense_gpu{gpu}")
    b_ms, o_ms = values("blasst"), values("ours")
    layers = np.arange(36)

    def rates(key):
        skip, total = np.array([x[key] for x in pruning]).T
        return 100 * skip / total, 100 * skip.sum() / total.sum()

    act_rates, active = rates("active_counts")
    all_rates, padded = rates("all_counts")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.08), gridspec_kw={"wspace": 0.23})

    xs = np.linspace(mean_in.min() - 0.1, mean_in.max() + 0.1, 50)
    if gpu == 1:
        m0, c0 = np.polyfit(mean_in, values("dense_gpu0"), 1)
        ax1.plot(
            xs,
            m0 * xs + c0,
            color="#6E7781",
            ls=":",
            lw=1.05,
            label=f"Dense (GPU 0, {totals['dense_gpu0']['ms']:.2f} ms)",
        )
    for y, col, mk, ls, arm, title, slot in [
        (d1_ms, C_GREEN, "^", "-", f"dense_gpu{gpu}", "Dense", gpu),
        (b_ms, C_BLUE, "o", "--", "blasst", "BLASST", 0),
        (o_ms, C_VERM, "s", "-", "ours", "Fronting", gpu),
    ]:
        lab = f"{title} (GPU {slot}, {totals[arm]['ms']:.2f} ms)"
        ax1.scatter(mean_in, y, s=13, color=col, marker=mk, alpha=0.80, edgecolors="none", label=lab)
        m, c = np.polyfit(mean_in, y, 1)
        ax1.plot(xs, m * xs + c, color=col, ls=ls, lw=1.2)

    longest = int(mean_in.argmax())
    x = mean_in[longest]
    lo, hi = o_ms[longest], d1_ms[longest]
    ax1.annotate(
        "", xy=(x, lo), xytext=(x, hi), arrowprops={"arrowstyle": "<->", "color": C_DARK, "lw": 0.85}
    )
    ax1.text(
        x - 0.08,
        (lo + hi) / 2,
        f"{lo / hi - 1:+.1%}\n(GPU {gpu})",
        fontsize=6.2,
        color=C_DARK,
        ha="right",
        va="center",
        bbox={"fc": "white", "ec": "#CCCCCC", "alpha": 0.96},
    )

    ax1.set_xlabel("Mean batch prompt length (K tokens)")
    ax1.set_ylabel("Mean decode latency (ms/step)")
    ax1.set_title("(a) Decode latency vs. prompt length (358 docs)", fontsize=8.4, pad=4)
    ax1.set_xlim(mean_in.min() - 0.25, mean_in.max() + 0.25)
    ax1.margins(y=0.15)
    ax1.grid(True, ls="--", lw=0.45, alpha=0.35)
    ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.94,
        fontsize=5.9,
        markerscale=0.95,
        handletextpad=0.35,
        labelspacing=0.25,
    )

    ax2.bar(
        layers,
        act_rates,
        width=0.76,
        color=C_VERM,
        edgecolor=C_DARK,
        linewidth=0.30,
        alpha=0.84,
        label=f"Fronting active tokens ({active:.1f}%)",
    )
    ax2.plot(
        layers,
        all_rates,
        color=C_PURPLE,
        ls=":",
        lw=1.3,
        marker="D",
        ms=2.5,
        markevery=3,
        label=f"Fronting all rows ({padded:.1f}%)",
    )
    ax2.axhline(active, color=C_DARK, ls="-.", lw=0.85, label=f"Active mean ({active:.1f}%)")
    ax2.axhline(50.0, color=C_BLUE, ls="--", lw=1.1, label="BLASST calib. target (50.0%)")
    ax2.text(
        33.9,
        99,
        f"Peak L{act_rates.argmax()} · {act_rates.max():.1f}%",
        fontsize=6.6,
        fontweight="bold",
        color=C_VERM,
        ha="right",
        va="top",
    )

    ax2.set_xlabel("Layer index")
    ax2.set_ylabel("Whole-tile skip rate (%)")
    ax2.set_title("(b) Per-layer tile skipping (8-doc replay, $\\lambda/4$)", fontsize=8.4, pad=4)
    ax2.set_xlim(-0.8, 35.8)
    ax2.set_ylim(min(40, act_rates.min() - 4, all_rates.min() - 4), 102)
    ax2.set_xticks([0, 6, 12, 18, 24, 30, 35])
    ax2.grid(True, axis="y", ls="--", lw=0.45, alpha=0.35)
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.94,
        fontsize=6.0,
        handlelength=1.55,
        labelspacing=0.25,
    )

    save_fig(fig, "fig5_govreport_results")


if __name__ == "__main__":
    from scripts.metrics import load

    m = load("summary.json")
    OUT.mkdir(exist_ok=True)
    if m["origin"] == "reference":
        make_fig1()
        make_fig2(INSIGHT)
        make_fig3()
    if "diagnostics" in m:
        make_fig2(Path(m["diagnostics"]))
    if "c4" in m and "core_ms" in m["c4"]["ours"]:
        make_fig4(m["c4"])
    if "full" in m:
        make_fig5(m["full"], m["pilot"]["pruning"])
