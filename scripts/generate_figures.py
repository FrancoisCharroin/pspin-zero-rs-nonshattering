#!/usr/bin/env python3
"""
Publication-grade vector figure generator for:
  Unconditional Zero-RS Non-Shattering for All Pure Spherical p-Spin Models
  (p >= 4) and Quantitative Contiguity Past beta_d.

Reads certified numerical data from `data/zero_rs_cert_results.json` and writes
three publication-ready vector PDF figures under `paper/figures/`:
  1. fig1_universal_floors_all_p.pdf
  2. fig2_p4_regime2_and_large_p.pdf
  3. fig3_contiguity_past_betad.pdf

Configured for TrueType (Type 42) font embedding with zero Type 3 bitmap fonts,
deterministic PDF metadata (CreationDate=None, Author="François Charroin"),
bit-exact reproducible PDF SHA-256 digests, and strict warning-free execution
under `python -B -W error scripts/generate_figures.py`.
"""

import sys
sys.dont_write_bytecode = True

import hashlib
import json
import logging
import math
import re
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "data" / "zero_rs_cert_results.json"
FIG_DIR = ROOT / "paper" / "figures"

# Colorblind-safe academic palette suited to Annals of Probability / PTRF
COL_NAVY = "#1B365D"
COL_SLATE_BLUE = "#4A6FA5"
COL_TEAL = "#007C77"
COL_CRIMSON = "#A61C3C"
COL_AMBER = "#C67D1B"
COL_GRAY = "#5A6570"
COL_LIGHT_GRAY = "#D9DFE6"
COL_SHADE_AMBER = "#F2C14E"
COL_SHADE_GREEN = "#2E8B57"


def configure_matplotlib() -> None:
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "text.usetex": False,
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.3,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#CBD2D9",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.55,
        "savefig.dpi": 300,
    })


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, which="major", zorder=0)
    ax.set_axisbelow(True)


def set_log_integer_ticks(ax: plt.Axes, ticks: List[int]) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{int(round(x))}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))


def save_clean_pdf(fig: plt.Figure, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={
            "Title": title,
            "Author": "Fran\u00e7ois Charroin",
            "Subject": "Pure spherical p-spin non-shattering and contiguity",
            "Creator": "matplotlib",
            "CreationDate": None,
        },
    )
    plt.close(fig)


def inspect_pdf_streams(pdf_path: Path) -> Tuple[int, int]:
    """
    Scan both raw bytes and every zlib-decompressed PDF stream in `pdf_path`
    for `/Type3` font entries. Returns (raw_type3_count, stream_type3_count).
    """
    raw = pdf_path.read_bytes()
    raw_hits = len(re.findall(rb"/Type3\b", raw))
    stream_hits = 0
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        chunk = match.group(1)
        try:
            decoded = zlib.decompress(chunk)
        except zlib.error:
            decoded = chunk
        stream_hits += len(re.findall(rb"/Type3\b", decoded))
    return raw_hits, stream_hits


def make_fig1_universal_floors(data: Dict) -> Path:
    """Figure 1: Universal Zero-RS non-shattering floors across p = 4, 5, ..., 300."""
    mp_c = data["high_precision_constants"]
    t1 = data["theorem_1_zero_rs_non_shattering"]
    t2 = data["theorem_2_full_hessian_resolvent_and_barrier"]

    kim_floor = float(mp_c["kim_universal_floor_sqrt_log2"])
    kim_peak = float(mp_c["kim_global_peak_beta_kl"])
    inf_eg = float(t1["key_p_and_asymptotic_anchors"]["inf"]["energy_gradient_floor"])
    inf_eg_4dec = math.floor(inf_eg * 1e4) / 1e4

    rows_297 = t1["all_integers_p4_to_p300_floors"]
    ps_all = np.array([r["p"] for r in rows_297], dtype=float)
    fl_e = np.array([r["energy_only_floor"] for r in rows_297], dtype=float)
    fl_eg = np.array([r["energy_gradient_floor"] for r in rows_297], dtype=float)

    res_rows = t2["resolvent_floors_across_p4_to_p300"]
    ps_res = np.array([r["p"] for r in res_rows], dtype=float)
    fl_res_lp = np.array([r["resolvent_r_lp_floor"] for r in res_rows], dtype=float)

    marker_ps = {4, 5, 6, 8, 10, 20, 50, 100, 300}
    idx_m = [i for i, r in enumerate(rows_297) if r["p"] in marker_ps]

    fig, ax = plt.subplots(figsize=(7.8, 4.75))
    style_axes(ax, grid_axis="both")

    # Background band below Kim's global pointwise peak
    ax.axhspan(0.81, kim_peak, color=COL_LIGHT_GRAY, alpha=0.35, zorder=1)
    ax.axhline(
        kim_floor,
        color=COL_GRAY,
        linestyle=":",
        linewidth=1.25,
        zorder=2,
        label=rf"Kim universal floor $\sqrt{{\log 2}} = {kim_floor:.6f}$",
    )
    ax.axhline(
        kim_peak,
        color=COL_AMBER,
        linestyle="--",
        linewidth=1.45,
        zorder=2,
        label=rf"Kim global pointwise peak $\max_q \beta_{{\mathrm{{KL}}}}(q) = {kim_peak:.6f}$",
    )
    ax.axhline(
        inf_eg,
        color=COL_NAVY,
        linestyle="-.",
        linewidth=1.15,
        alpha=0.85,
        zorder=2,
        label=rf"EG asymptotic floor $\liminf_{{p\to\infty}} \geq {inf_eg:.6f}$",
    )

    # Three certified universal floor curves
    ax.plot(
        ps_all,
        fl_e,
        color=COL_SLATE_BLUE,
        linewidth=1.7,
        zorder=3,
        label="Theorem 1: Energy-only ($p = 4, \\dots, 300$)",
    )
    ax.scatter(
        ps_all[idx_m],
        fl_e[idx_m],
        color=COL_SLATE_BLUE,
        s=18,
        marker="s",
        zorder=4,
    )

    ax.plot(
        ps_all,
        fl_eg,
        color=COL_TEAL,
        linewidth=1.85,
        zorder=4,
        label="Theorem 1: Energy + Gradient ($p = 4, \\dots, 300$)",
    )
    ax.scatter(
        ps_all[idx_m],
        fl_eg[idx_m],
        color=COL_TEAL,
        s=20,
        marker="^",
        zorder=5,
    )

    ax.plot(
        ps_res,
        fl_res_lp,
        color=COL_CRIMSON,
        linewidth=2.0,
        marker="o",
        markersize=3.6,
        markerfacecolor="white",
        markeredgewidth=1.35,
        zorder=6,
        label="Theorem 2: Full-Hessian Resolvent ($\\mathcal{R}_{\\mathrm{LP}}$ shell)",
    )

    # Callout annotations for p = 4 and p = 5 harmonized verbatim with Table 3 & Theorem 2
    p4_res = res_rows[0]
    p5_res = res_rows[1]
    ax.annotate(
        f"$p=4$: {p4_res['resolvent_r_lp_floor']:.6f}\n({p4_res['resolvent_r_lp_gap_pct']:.2f}% of gap)",
        xy=(4.0, p4_res["resolvent_r_lp_floor"]),
        xytext=(5.5, 1.158),
        fontsize=8.1,
        color=COL_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=COL_CRIMSON, lw=0.9, shrinkA=2, shrinkB=3),
        ha="left",
        va="center",
    )
    ax.annotate(
        f"$p=5$: {p5_res['resolvent_r_lp_floor']:.6f} ($\\mathcal{{R}}_{{\\mathrm{{LP}}}}$, {p5_res['resolvent_r_lp_gap_pct']:.2f}%)\n"
        f"$\\mathcal{{R}}_{{\\mathrm{{KL}},2}}$: {p5_res['resolvent_r_kl2_floor']:.6f} ({p5_res['resolvent_r_kl2_gap_pct']:.2f}%)",
        xy=(5.0, p5_res["resolvent_r_lp_floor"]),
        xytext=(7.8, 1.098),
        fontsize=7.9,
        color=COL_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=COL_CRIMSON, lw=0.9, shrinkA=2, shrinkB=3),
        ha="left",
        va="center",
    )

    # Clear margin callout in open bottom-right region below Kim's peak
    ax.text(
        18.0,
        0.870,
        "Every integer $p \\geq 4$ (direct $p \\leq 300$ + analytic $p \\geq 300$ bridge)\n"
        f"strictly exceeds Kim's global pointwise peak ${kim_peak:.6f}$",
        fontsize=8.2,
        color="#334E68",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#BCCCDC", alpha=0.95, lw=0.75),
    )

    set_log_integer_ticks(ax, [4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 200, 300])
    ax.set_xlim(3.65, 345.0)
    ax.set_ylim(0.818, 1.192)
    ax.set_xlabel(r"Spin-interaction order $p$ (logarithmic scale)")
    ax.set_ylabel(r"Certified universal Zero-RS non-shattering floor $\beta_{\mathrm{floor}}(p)$")
    ax.set_title(
        r"Unconditional Zero-RS Non-Shattering Floors Across All $p \geq 4$",
        pad=9,
    )

    # Inset zoom over large p in [20, 300] to display strict separation above 0.911300
    ax_in = inset_axes(ax, width="44%", height="44%", loc="upper right", borderpad=1.0)
    ax_in.set_facecolor("white")
    ax_in.spines["top"].set_visible(True)
    ax_in.spines["right"].set_visible(True)
    for sp in ax_in.spines.values():
        sp.set_linewidth(0.7)
        sp.set_color("#52606D")
    ax_in.grid(True, which="major", linestyle=":", linewidth=0.45, alpha=0.55)

    mask_all = ps_all >= 20
    mask_res = ps_res >= 20
    ax_in.axhspan(0.905, kim_peak, color=COL_LIGHT_GRAY, alpha=0.40, zorder=1)
    ax_in.axhline(kim_peak, color=COL_AMBER, linestyle="--", linewidth=1.2, zorder=2)
    ax_in.axhline(inf_eg, color=COL_NAVY, linestyle="-.", linewidth=1.0, alpha=0.85, zorder=2)
    ax_in.plot(ps_all[mask_all], fl_e[mask_all], color=COL_SLATE_BLUE, linewidth=1.45, zorder=3)
    ax_in.plot(ps_all[mask_all], fl_eg[mask_all], color=COL_TEAL, linewidth=1.55, zorder=4)
    ax_in.plot(
        ps_res[mask_res],
        fl_res_lp[mask_res],
        color=COL_CRIMSON,
        linewidth=1.65,
        marker="o",
        markersize=2.8,
        markerfacecolor="white",
        markeredgewidth=1.0,
        zorder=5,
    )
    set_log_integer_ticks(ax_in, [20, 50, 100, 300])
    ax_in.set_xlim(19.0, 325.0)
    ax_in.set_ylim(0.906, 0.964)
    ax_in.tick_params(labelsize=7.5)
    ax_in.set_title(r"Large-$p$ separation ($p \in [20, 300]$)", fontsize=8.2, pad=4)
    ax_in.text(
        22.0,
        0.9130,
        rf"$\max_q \beta_{{\mathrm{{KL}}}} = {kim_peak:.6f}$",
        fontsize=7.2,
        color=COL_AMBER,
        va="bottom",
    )
    ax_in.text(
        82.0,
        0.9222,
        rf"EG $\liminf \geq {inf_eg_4dec:.4f}$",
        fontsize=7.1,
        color=COL_NAVY,
        va="top",
    )

    # Place legend cleanly below the x-axis so the entire plot interior stays unobstructed
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.145),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        framealpha=0.98,
        ncol=2,
        fontsize=8.1,
        columnspacing=1.3,
        borderpad=0.5,
        handlelength=2.2,
    )

    out_path = FIG_DIR / "fig1_universal_floors_all_p.pdf"
    save_clean_pdf(fig, out_path, "Universal Zero-RS Non-Shattering Floors for All p >= 4")
    return out_path


def make_fig2_p4_regime2_and_large_p(data: Dict) -> Path:
    """Figure 2: (a) p=4 Regime-II excess at beta_d(4) & single-band barrier; (b) beta_d(p) open-window closure."""
    t1 = data["theorem_1_zero_rs_non_shattering"]
    t2 = data["theorem_2_full_hessian_resolvent_and_barrier"]

    p4_closed_pct = float(t1["exact_m2_p4_p5"]["4"]["energy_gradient_closed_at_beta_d_pct"])
    curve = t2["p4_harmonized_regime_ii_curve"]
    pts = curve["curve_points"]
    qs = np.array([r["q"] for r in pts], dtype=float)
    y_kim = np.array([r["kim_untruncated_m2"] for r in pts], dtype=float)
    y_e = np.array([r["energy_only_m2"] for r in pts], dtype=float)
    y_eg = np.array([r["energy_gradient_m2"] for r in pts], dtype=float)
    y_res = np.array([r["full_hessian_resolvent"] for r in pts], dtype=float)

    barrier = t2["single_band_regime_ii_barrier"]["lock2_unconditional_packing_barrier"]
    q_csw = float(barrier["q_csw_exact_crossing"])
    gap_csw = float(barrier["contact_gap_r_csw_minus_sigma4"])
    q_contact = float(curve["q_contact_4"])
    q_pk_eg = float(curve["peak_energy_gradient_q"])
    v_pk_eg = float(curve["peak_energy_gradient_val"])
    q_pk_res = float(curve["peak_resolvent_q"])
    v_pk_res = float(curve["peak_resolvent_val"])
    pct_red = float(curve["peak_reduction_pct"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.45))
    fig.subplots_adjust(wspace=0.25)

    # ---------------- Panel (a) ----------------
    style_axes(ax_a, grid_axis="both")
    ax_a.axhspan(-0.0032, 0.0, color=COL_SHADE_GREEN, alpha=0.09, zorder=1)
    ax_a.axhline(0.0, color="#334E68", linewidth=1.05, zorder=2)

    # Single-band packing-capacity barrier region (q_CSW, sqrt(2/3)]
    ax_a.axvspan(q_csw, q_contact, color=COL_SHADE_AMBER, alpha=0.26, zorder=1)
    ax_a.axvline(q_csw, color=COL_AMBER, linestyle="--", linewidth=1.25, zorder=2)
    ax_a.axvline(q_contact, color="#334E68", linestyle=":", linewidth=1.1, zorder=2)

    ax_a.plot(
        qs,
        y_kim,
        color=COL_GRAY,
        linestyle="--",
        linewidth=1.6,
        zorder=3,
        label="Kim untruncated baseline ($m \\leq 2$)",
    )
    ax_a.plot(
        qs,
        y_e,
        color=COL_SLATE_BLUE,
        linestyle=":",
        linewidth=1.6,
        zorder=3,
        label="Energy-only ($m \\leq 2$, Thm. 1)",
    )
    ax_a.plot(
        qs,
        y_eg,
        color=COL_TEAL,
        linewidth=2.0,
        zorder=4,
        label=f"Energy + Gradient ($m \\leq 2$, peak $+{v_pk_eg:.7f}$)",
    )
    ax_a.plot(
        qs,
        y_res,
        color=COL_CRIMSON,
        linewidth=2.15,
        zorder=5,
        label=f"Full-Hessian Resolvent (peak $+{v_pk_res:.7f}$)",
    )

    ax_a.scatter([q_pk_eg], [v_pk_eg], color=COL_TEAL, s=26, zorder=6)
    ax_a.scatter([q_pk_res], [v_pk_res], color=COL_CRIMSON, s=28, zorder=6)

    # Peak reduction annotation positioned cleanly below Kim's dashed baseline
    ax_a.annotate(
        f"$-{pct_red:.2f}\\%$ peak\n($+{v_pk_eg:.6f} \\to +{v_pk_res:.6f}$)",
        xy=(q_pk_res, v_pk_res),
        xytext=(0.7552, 0.0070),
        fontsize=7.8,
        color=COL_CRIMSON,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=COL_CRIMSON, lw=0.95, shrinkA=2, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#E6B8C2", alpha=0.95, lw=0.65),
    )

    # Barrier annotation placed cleanly below the legend box with ample vertical clearance
    ax_a.annotate(
        f"Single-band barrier\n$q_{{\\mathrm{{CSW}}}} = {q_csw:.5f}$\ngap $+{gap_csw:.6f}$",
        xy=(0.5 * (q_csw + q_contact), 0.0046),
        xytext=(0.7860, 0.0096),
        fontsize=7.7,
        color="#8C5308",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=COL_AMBER, lw=0.95, shrinkA=2, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFBF0", edgecolor=COL_AMBER, alpha=0.96, lw=0.7),
    )

    ax_a.text(
        0.7668,
        -0.00145,
        f"Certified non-shattering ($\\Psi < 0$; ${p4_closed_pct:.2f}\\%$ closed)",
        fontsize=7.5,
        color="#1E6B43",
        va="center",
        ha="left",
    )

    ax_a.set_xlim(0.7535, 0.8182)
    ax_a.set_ylim(-0.0026, 0.0172)
    ax_a.set_xlabel(r"Overlap $q$ in upper Regime-II window up to $q_* = \sqrt{2/3}$")
    ax_a.set_ylabel(r"Excess rate $\Psi(q, \beta_d(4))$")
    ax_a.set_title(r"(a) $p = 4$ Regime-II Excess at $\beta_d(4)$ and Single-Band Barrier", pad=8)
    ax_a.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        framealpha=0.95,
        fontsize=7.35,
        borderpad=0.32,
    )

    # ---------------- Panel (b) ----------------
    style_axes(ax_b, grid_axis="both")
    closure_rows = t1["open_window_closure_at_beta_d"]["curve"]
    small_rows = [r for r in closure_rows if r["p"] in (4, 5)]
    zero_rows = [r for r in closure_rows if r["method"] == "spanning_forest_onset_not_reached"]
    forest_rows = [r for r in closure_rows if r["method"] == "spanning_forest"]

    ax_b.axhline(100.0, color=COL_GRAY, linestyle="--", linewidth=1.15, zorder=2, label="Full window ($100\\%$)")

    ps_sm = np.array([r["p"] for r in small_rows], dtype=float)
    ys_sm = np.array([r["closed_pct"] for r in small_rows], dtype=float)
    ax_b.plot(
        ps_sm,
        ys_sm,
        color=COL_TEAL,
        linewidth=1.5,
        linestyle="-",
        marker="D",
        markersize=5.6,
        zorder=5,
        label="Energy + Gradient ($m \\leq 2$, $p = 4, 5$)",
    )

    ps_z = np.array([r["p"] for r in zero_rows], dtype=float)
    ys_z = np.array([r["closed_pct"] for r in zero_rows], dtype=float)
    ax_b.scatter(
        ps_z,
        ys_z,
        facecolors="white",
        edgecolors=COL_GRAY,
        s=22,
        linewidths=1.0,
        zorder=4,
        label="Intermediate ($0\\%$ at $\\beta_d(p)$)",
    )

    ps_for = np.array([r["p"] for r in forest_rows], dtype=float)
    ys_for = np.array([r["closed_pct"] for r in forest_rows], dtype=float)
    ax_b.plot(
        ps_for,
        ys_for,
        color=COL_NAVY,
        linewidth=2.1,
        marker="o",
        markersize=4.2,
        markerfacecolor="white",
        markeredgewidth=1.3,
        zorder=5,
        label="Spanning forest ($100\\% - O(1/p)$)",
    )

    p_lb = np.geomspace(801.0, 5000.0, 120)
    q_min = 1.0 / math.sqrt(2.0)
    q_max_lb = np.sqrt((p_lb - 2.0) / (p_lb - 1.0))
    y_lb = 100.0 * (np.sqrt(1.0 - 400.0 / p_lb) - q_min) / (q_max_lb - q_min)
    ax_b.plot(
        p_lb,
        y_lb,
        color=COL_AMBER,
        linestyle="--",
        linewidth=1.85,
        zorder=4,
        label=r"$C_0 = 400$ bound ($q \leq \sqrt{1 - 400/p},\; p \geq 801$)",
    )

    c500 = next(r for r in forest_rows if r["p"] == 500)
    c1000 = next(r for r in forest_rows if r["p"] == 1000)

    ax_b.annotate(
        f"$p=4$: {small_rows[0]['closed_pct']:.2f}%",
        xy=(4.0, small_rows[0]["closed_pct"]),
        xytext=(6.2, 50.0),
        fontsize=8.0,
        color=COL_TEAL,
        arrowprops=dict(arrowstyle="->", color=COL_TEAL, lw=0.85, shrinkA=2, shrinkB=4),
        va="center",
    )
    ax_b.annotate(
        f"$p=5$: {small_rows[1]['closed_pct']:.2f}%",
        xy=(5.0, small_rows[1]["closed_pct"]),
        xytext=(8.2, 22.6),
        fontsize=8.0,
        color=COL_TEAL,
        arrowprops=dict(arrowstyle="->", color=COL_TEAL, lw=0.85, shrinkA=2, shrinkB=4),
        va="center",
    )
    ax_b.annotate(
        f"$p=500$: {c500['closed_pct']:.2f}%",
        xy=(500.0, c500["closed_pct"]),
        xytext=(52.0, 56.0),
        fontsize=8.0,
        color=COL_NAVY,
        arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=0.85, shrinkA=2, shrinkB=3),
        va="center",
    )
    ax_b.annotate(
        f"$p=1000$: {c1000['closed_pct']:.2f}%",
        xy=(1000.0, c1000["closed_pct"]),
        xytext=(395.0, 93.5),
        fontsize=7.9,
        color=COL_NAVY,
        arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=0.85, shrinkA=2, shrinkB=4),
        ha="left",
        va="center",
    )

    set_log_integer_ticks(ax_b, [4, 5, 10, 20, 50, 100, 250, 500, 1000, 2000, 5000])
    ax_b.set_xlim(3.3, 6200.0)
    ax_b.set_ylim(-5.0, 107.0)
    ax_b.set_xlabel(r"Spin-interaction order $p$ (logarithmic scale)")
    ax_b.set_ylabel(r"Fraction of Kim's open $q$-window closed at $\beta_d(p)$ (\%)")
    ax_b.set_title(r"(b) Open $q$-Window Closure at $\beta_d(p)$ ($100\% - O(1/p)$)", pad=8)
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.012, 0.94),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        framealpha=0.95,
        fontsize=6.95,
        borderpad=0.30,
        handlelength=1.9,
    )

    out_path = FIG_DIR / "fig2_p4_regime2_and_large_p.pdf"
    save_clean_pdf(fig, out_path, "p=4 Regime-II Excess and Asymptotic Open-Window Closure at beta_d(p)")
    return out_path


def make_fig3_contiguity_past_betad(data: Dict) -> Path:
    """Figure 3: (a) beta_EG(p) > beta_d(p) vs beta_c(p); (b) Contiguity and variance parity exponents."""
    t3 = data["theorem_3_and_corollary_3b_contiguity"]
    th_rows = t3["thresholds_p3_to_p20_and_large_p"]
    exp_rows = [r for r in t3["negative_moments_and_contiguity_exponents"] if r["p"] <= 12]
    an_p10 = t3["analytic_all_p_ge_10_clearance"]
    b10_lb_6dec = float(an_p10["energy_only_beta_lower_bound_all_p_ge_10_6dec"])

    ps = np.array([r["p"] for r in th_rows], dtype=float)
    b_d = np.array([r["beta_d"] for r in th_rows], dtype=float)
    b_2 = np.array([r["beta_second_moment"] for r in th_rows], dtype=float)
    b_eg = np.array([r["beta_eg"] for r in th_rows], dtype=float)
    b_c = np.array([r["beta_c"] for r in th_rows], dtype=float)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.45))
    fig.subplots_adjust(wspace=0.25)

    # ---------------- Panel (a) ----------------
    style_axes(ax_a, grid_axis="both")
    ax_a.fill_between(
        ps,
        b_d,
        b_eg,
        color=COL_CRIMSON,
        alpha=0.11,
        zorder=2,
        label=r"Theorem 3 clearance ($\beta_d(p) < \beta < \beta_{\mathrm{EG}}(p)$)",
    )
    ax_a.axhline(
        math.sqrt(math.e),
        color=COL_TEAL,
        linestyle=":",
        linewidth=1.1,
        alpha=0.75,
        zorder=2,
    )
    ax_a.plot(
        ps,
        b_c,
        color=COL_NAVY,
        linestyle="--",
        linewidth=1.75,
        zorder=3,
        label=r"Static condensation $\beta_c(p)$",
    )
    ax_a.plot(
        ps,
        b_eg,
        color=COL_CRIMSON,
        linewidth=2.1,
        marker="o",
        markersize=3.4,
        markerfacecolor="white",
        markeredgewidth=1.2,
        zorder=5,
        label=r"Two-sided EG threshold $\beta_{\mathrm{EG}}(p)$ (Thm. 3)",
    )
    ax_a.plot(
        ps,
        b_d,
        color=COL_TEAL,
        linewidth=1.95,
        zorder=4,
        label=r"Dynamical threshold $\beta_d(p) \uparrow \sqrt{e}$",
    )
    ax_a.plot(
        ps,
        b_2,
        color=COL_GRAY,
        linestyle=":",
        linewidth=1.45,
        zorder=3,
        label=r"Untruncated 2nd moment $\beta_{\mathrm{2nd}}(p)$",
    )

    r3 = th_rows[0]
    ax_a.annotate(
        f"$p = 3$ strict clearance:\n$\\beta_{{\\mathrm{{EG}}}}(3) = {r3['beta_eg']:.6f}$\n$> {r3['beta_d']:.6f} = \\beta_d(3)$",
        xy=(3.0, r3["beta_eg"]),
        xytext=(3.15, 2.24),
        fontsize=7.7,
        color=COL_CRIMSON,
        ha="left",
        va="center",
        arrowprops=dict(
            arrowstyle="->",
            color=COL_CRIMSON,
            lw=0.95,
            shrinkA=2,
            shrinkB=4,
            connectionstyle="arc3,rad=0.14",
        ),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#E6B8C2", alpha=0.95, lw=0.7),
    )

    ax_a.text(
        155.0,
        1.595,
        r"$\sqrt{e} = 1.6487$",
        fontsize=7.8,
        color=COL_TEAL,
        ha="left",
        va="top",
    )
    ax_a.text(
        35.0,
        1.22,
        f"Analytic $p \\geq 10$ bound:\n$\\beta_{{\\mathrm{{EG}}}}(p) > {b10_lb_6dec:.6f} > \\sqrt{{e}}$",
        fontsize=7.6,
        color="#334E68",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD2D9", alpha=0.94, lw=0.65),
    )

    set_log_integer_ticks(ax_a, [3, 4, 5, 6, 8, 10, 20, 50, 100, 300, 1000])
    ax_a.set_xlim(2.75, 1180.0)
    ax_a.set_ylim(1.03, 3.16)
    ax_a.set_xlabel(r"Spin-interaction order $p$ (logarithmic scale)")
    ax_a.set_ylabel(r"Inverse temperature threshold $\beta$")
    ax_a.set_title(r"(a) Two-Sided Truncation Threshold $\beta_{\mathrm{EG}}(p) > \beta_d(p)$ ($p \geq 3$)", pad=8)
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        framealpha=0.94,
        fontsize=7.45,
        borderpad=0.35,
    )

    # ---------------- Panel (b) ----------------
    style_axes(ax_b, grid_axis="both")
    pe = np.array([r["p"] for r in exp_rows], dtype=float)
    e_contig = np.array([r["contiguity_exponent"] for r in exp_rows], dtype=float)
    e_neg = np.array([r["negative_moment_error_exponent"] for r in exp_rows], dtype=float)
    e_rp = np.array([r["variance_parity_exponent_r_p"] for r in exp_rows], dtype=float)
    e_bench = np.full_like(pe, 0.2)

    odd_mask = (pe.astype(int) % 2) == 1
    even_mask = ~odd_mask

    ax_b.fill_between(
        pe,
        e_bench,
        e_contig,
        color=COL_CRIMSON,
        alpha=0.10,
        zorder=1,
    )
    ax_b.axhline(
        0.2,
        color=COL_GRAY,
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=r"Benchmark contiguity $e^{-c N^{1/5}}$ (exp. $0.20$)",
    )

    ax_b.plot(
        pe,
        e_rp,
        color=COL_AMBER,
        linestyle=":",
        linewidth=1.3,
        alpha=0.85,
        zorder=3,
    )
    ax_b.scatter(
        pe[odd_mask],
        e_rp[odd_mask],
        color=COL_AMBER,
        marker="^",
        s=46,
        zorder=5,
        label=r"Variance parity $r_p = p - 2$ (odd $p$)",
    )
    ax_b.scatter(
        pe[even_mask],
        e_rp[even_mask],
        facecolors="none",
        edgecolors=COL_AMBER,
        marker="o",
        s=78,
        linewidths=1.5,
        zorder=6,
        label=r"Variance parity $r_p = (p - 2)/2$ (even $p$)",
    )

    ax_b.plot(
        pe,
        e_contig,
        color=COL_CRIMSON,
        linewidth=2.1,
        marker="o",
        markersize=4.8,
        zorder=4,
        label=r"Contiguity $e^{-c N^{(p-2)/2}}$ (exp. $(p-2)/2$, Thm. 3)",
    )
    ax_b.plot(
        pe,
        e_neg,
        color=COL_TEAL,
        linewidth=1.85,
        marker="s",
        markersize=4.3,
        zorder=4,
        label=r"Neg.-moment error $N^{-(p-2)/4}$ (exp. $(p-2)/4$)",
    )

    ax_b.annotate(
        "$p=3$: $0.50$ vs $0.20$\n($2.5\\times$ exponent)",
        xy=(3.0, 0.50),
        xytext=(3.2, 4.75),
        fontsize=7.8,
        color=COL_CRIMSON,
        ha="left",
        va="center",
        arrowprops=dict(
            arrowstyle="->",
            color=COL_CRIMSON,
            lw=0.95,
            shrinkA=2,
            shrinkB=4,
            connectionstyle="arc3,rad=0.25",
        ),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#E6B8C2", alpha=0.95, lw=0.65),
    )
    ax_b.annotate(
        "$p=10$: $4.0$ vs $0.20$\n($20\\times$ exponent)",
        xy=(10.0, 4.0),
        xytext=(9.15, 3.05),
        fontsize=7.8,
        color=COL_CRIMSON,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=COL_CRIMSON, lw=0.95, shrinkA=2, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#E6B8C2", alpha=0.95, lw=0.65),
    )

    ax_b.xaxis.set_major_locator(FixedLocator(list(range(3, 13))))
    ax_b.set_xlim(2.55, 12.45)
    ax_b.set_ylim(-0.30, 11.35)
    ax_b.set_xlabel(r"Spin-interaction order $p$")
    ax_b.set_ylabel(r"Scaling exponent in $N^{\alpha}$")
    ax_b.set_title(r"(b) Contiguity, Negative-Moment, and Variance Parity Exponents", pad=8)
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD2D9",
        framealpha=0.95,
        fontsize=7.25,
        borderpad=0.33,
    )

    out_path = FIG_DIR / "fig3_contiguity_past_betad.pdf"
    save_clean_pdf(fig, out_path, "Energy+Gradient Contiguity Threshold and Exponent Scaling Past beta_d")
    return out_path


def main() -> None:
    if not DATA_JSON.exists():
        raise FileNotFoundError(
            f"Missing certified data file: {DATA_JSON}. Run scripts/certify_zero_rs.py first."
        )
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    configure_matplotlib()

    outputs = [
        make_fig1_universal_floors(data),
        make_fig2_p4_regime2_and_large_p(data),
        make_fig3_contiguity_past_betad(data),
    ]

    for pdf_path in outputs:
        raw_t3, stream_t3 = inspect_pdf_streams(pdf_path)
        if raw_t3 != 0 or stream_t3 != 0:
            raise RuntimeError(
                f"Detected Type3 bitmap font in {pdf_path.name}: raw={raw_t3}, stream={stream_t3}"
            )
        sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest().upper()
        size_kb = pdf_path.stat().st_size / 1024.0
        print(f"[OK] {pdf_path.name} | size={size_kb:.1f}KB | type3_raw=0 | type3_stream=0 | sha256={sha}")


if __name__ == "__main__":
    main()
