#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 04: Publication-Grade Figures (Fig 1 - Fig 4) for Sustainable Cities and Society (v3)

Peer-Review M8, M2, N2, N3, N7, N8 & N10 Compliance:
- Calibrated to 6.55-inch target width (<= 6.60 in printable column on 8.5 x 11 in Letter with 0.95 in margins)
  so figures embed at ~1:1 scale without downscaling.
- Minimum >= 8.3 pt native typography (>= 8.2 pt effective legibility at 6.55 in print width).
- TrueType font embedding (pdf.fonttype = 42, ps.fonttype = 42) -> ZERO Type 3 fonts.
- Color-blind-safe Okabe-Ito & YlGnBu palettes + distinct marker shapes.
- Zoom insets on dense central Olaya-CBD spine (Fig 1), KKIA Airport LL enclaves (Fig 4B),
  and south-central nocturnal HH hotspot core (Fig 4C).
- Reports parameter-penalized Delta AIC_pen = -LR + 2 (aligned to 2 decimals: -11.21, -16.90, -29.46)
  and overlays N = 80 (no-airport) ML-SEM point estimates from Table 7 in Fig 3D.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image

# =============================================================================
# 1. GLOBAL MATPLOTLIB CONFIGURATION (6.6 INCH PRINT COLUMN, >= 8.2 PT LEGIBILITY)
# =============================================================================
mpl.rcParams["pdf.fonttype"] = 42   # TrueType fonts -> ZERO Type 3 fonts in PDF
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["font.size"] = 8.8
mpl.rcParams["axes.titlesize"] = 9.3
mpl.rcParams["axes.titleweight"] = "bold"
mpl.rcParams["axes.labelsize"] = 8.8
mpl.rcParams["axes.linewidth"] = 0.8
mpl.rcParams["xtick.labelsize"] = 8.5
mpl.rcParams["ytick.labelsize"] = 8.5
mpl.rcParams["legend.fontsize"] = 8.3
mpl.rcParams["figure.dpi"] = 300
mpl.rcParams["savefig.dpi"] = 300

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs_v3"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MAX_TARGET_WIDTH_IN = 6.60

# Color-blind-safe Okabe-Ito corridor & typology palettes
LINE_COLORS = {
    "L1_Blue": "#0072B2",
    "L2_Red": "#D55E00",
    "L3_Orange": "#E69F00",
    "L4_Yellow": "#C4A000",
    "L5_Green": "#009E73",
    "L6_Purple": "#CC79A7",
}

QUAD_COLORS = {
    "Q1_Benchmark_Cool_TOD": "#009E73",                  # Bluish-green
    "Q2_Priority_Heat_Retrofit_TOD": "#D55E00",          # Vermilion
    "Q3_Infill_Intensification_Opportunity": "#0072B2",  # Blue
    "Q4_Dual_Deficit_Intervention": "#CC79A7",           # Reddish-purple
}

QUAD_MARKERS = {
    "Q1_Benchmark_Cool_TOD": "o",
    "Q2_Priority_Heat_Retrofit_TOD": "s",
    "Q3_Infill_Intensification_Opportunity": "^",
    "Q4_Dual_Deficit_Intervention": "v",
}

QUAD_COMPACT = {
    "Q1_Benchmark_Cool_TOD": "Q1: Benchmark Cool",
    "Q2_Priority_Heat_Retrofit_TOD": "Q2: Heat-Retrofit",
    "Q3_Infill_Intensification_Opportunity": "Q3: Infill Opportunity",
    "Q4_Dual_Deficit_Intervention": "Q4: Dual-Deficit",
}

# Color-blind-safe diverging LISA palette (Okabe-Ito vermilion / blue)
LISA_COLORS = {
    "HH": "#D55E00",
    "LL": "#0072B2",
    "HL": "#E69F00",
    "LH": "#56B4E9",
    "NS": "#E6E6E6",
}


def save_dual(fig: plt.Figure, stem: str, target_w_in: float = 6.54) -> None:
    """
    Calibrate figure canvas so tight-cropped export lands cleanly within <= 6.60 in
    printable width (at 300 DPI PNG + TrueType PDF) while keeping >= 8.2 pt effective font size.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(renderer).padded(0.04)
    if tb.width > MAX_TARGET_WIDTH_IN or tb.width < 6.25:
        scale_w = target_w_in / tb.width
        cur_w, cur_h = fig.get_size_inches()
        # Adjust horizontal figure dimension so tight width lands at ~target_w_in
        fig.set_size_inches(cur_w * scale_w, cur_h)
        fig.canvas.draw()

    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)

    with Image.open(png_path) as im:
        w_px, h_px = im.size
    w_in, h_in = w_px / 300.0, h_px / 300.0
    eff_min_pt = 8.3 * min(1.0, 6.55 / w_in)
    print(f"  [SAVED] {png_path.name} ({w_px}x{h_px} px = {w_in:.2f}x{h_in:.2f} in; min eff font >= {eff_min_pt:.2f} pt)")
    assert w_in <= MAX_TARGET_WIDTH_IN + 0.02, f"{stem} width {w_in:.2f} in exceeds {MAX_TARGET_WIDTH_IN} in!"


def build_metro_line_segments(df: pd.DataFrame) -> dict[str, list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Reconstruct ordered 6-line metro MST polylines in km coordinates for crisp mapping."""
    segments: dict[str, list] = {}
    for line in LINE_COLORS:
        sub = df[df["lines_served"].str.contains(line, na=False)].copy()
        coords = sub[["x_utm", "y_utm"]].to_numpy(dtype=float) / 1000.0
        G = nx.Graph()
        for i in range(len(sub)):
            for j in range(i + 1, len(sub)):
                d = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))
                G.add_edge(i, j, weight=d)
        mst = nx.minimum_spanning_tree(G, weight="weight")
        segments[line] = [
            ((coords[u, 0], coords[u, 1]), (coords[v, 0], coords[v, 1]))
            for u, v in mst.edges()
        ]
    return segments


# =============================================================================
# FIGURE 1: STUDY AREA, 83 CATCHMENTS, NPM READINESS & CENTRAL SPINE ZOOM INSET
# =============================================================================
def make_figure_1(vor: gpd.GeoDataFrame, df: pd.DataFrame) -> None:
    print("[1/4] Generating Figure 1 (6.6 in Study Area + Central Spine Zoom Inset)...")
    vor_km = vor.copy()
    vor_km["geometry"] = vor_km.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
    vmin, vmax = float(df["NPM_Readiness"].min()), float(df["NPM_Readiness"].max())

    fig, ax = plt.subplots(figsize=(6.45, 7.25))
    fig.subplots_adjust(left=0.12, right=0.87, top=0.92, bottom=0.18)

    vor_km.plot(
        column="NPM_Readiness",
        ax=ax,
        cmap="YlGnBu",
        edgecolor="#222222",
        linewidth=0.48,
        alpha=0.92,
        vmin=vmin,
        vmax=vmax,
        legend=False,
        zorder=2,
    )

    line_segs = build_metro_line_segments(df)
    for line, segs in line_segs.items():
        col = LINE_COLORS[line]
        for (x1, y1), (x2, y2) in segs:
            ax.plot([x1, x2], [y1, y2], color=col, linewidth=1.65, alpha=0.88, zorder=3)

    x_km = df["x_utm"].to_numpy() / 1000.0
    y_km = df["y_utm"].to_numpy() / 1000.0
    lcnt = df["node_lines_count"].to_numpy()

    ax.scatter(x_km[lcnt == 1], y_km[lcnt == 1], s=13, c="white", edgecolors="#222222", linewidths=0.55, zorder=4)
    ax.scatter(x_km[lcnt == 2], y_km[lcnt == 2], s=34, marker="s", c="white", edgecolors="#111111", linewidths=0.85, zorder=5)
    ax.scatter(x_km[lcnt == 3], y_km[lcnt == 3], s=95, marker="*", c="#FFD700", edgecolors="#111111", linewidths=0.85, zorder=6)

    callouts = [
        ("RUH_53", "KAFD (3-Line Hub)", (5.4, 8.5)),
        ("RUH_71", "Qasr Al Hokm (CBD)", (5.5, -1.3)),
        ("RUH_06", "KKIA T1–T5 (n=3)", (2.4, -0.9)),
        ("RUH_37", "Ishbiliyah (800 m cap)", (-5.5, 4.2)),
    ]
    for sid, label, (dx, dy) in callouts:
        row = df[df["station_id"] == sid]
        if row.empty:
            continue
        rx, ry = float(row["x_utm"].iloc[0]) / 1000.0, float(row["y_utm"].iloc[0]) / 1000.0
        ax.annotate(
            label,
            xy=(rx, ry),
            xytext=(rx + dx, ry + dy),
            fontsize=8.4,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#555555", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.85, connectionstyle="arc3,rad=0.12"),
            zorder=8,
        )

    xmin, ymin, xmax, ymax = vor_km.total_bounds
    pad_x_l, pad_x_r, pad_y = 9.0, 5.5, 2.8
    ax.set_xlim(xmin - pad_x_l, xmax + pad_x_r)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal")
    ax.set_xlabel("UTM Zone 38N Easting (km)")
    ax.set_ylabel("UTM Zone 38N Northing (km)")
    ax.set_title("Riyadh Metro Exclusive 800 m Voronoi Catchments (N = 83)\n& Thermally Independent Structural NPM Readiness")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#BDBDBD", zorder=0)

    # Central Olaya-Batha Spine Zoom Inset in western whitespace
    ax_ins = ax.inset_axes([0.02, 0.24, 0.35, 0.43])
    vor_km.plot(
        column="NPM_Readiness",
        ax=ax_ins,
        cmap="YlGnBu",
        edgecolor="#111111",
        linewidth=0.5,
        alpha=0.94,
        vmin=vmin,
        vmax=vmax,
        legend=False,
        zorder=2,
    )
    for line, segs in line_segs.items():
        col = LINE_COLORS[line]
        for (x1, y1), (x2, y2) in segs:
            ax_ins.plot([x1, x2], [y1, y2], color=col, linewidth=1.4, alpha=0.85, zorder=3)
    ax_ins.scatter(x_km[lcnt == 1], y_km[lcnt == 1], s=11, c="white", edgecolors="#222222", linewidths=0.5, zorder=4)
    ax_ins.scatter(x_km[lcnt == 2], y_km[lcnt == 2], s=28, marker="s", c="white", edgecolors="#111111", linewidths=0.75, zorder=5)
    ax_ins.scatter(x_km[lcnt == 3], y_km[lcnt == 3], s=78, marker="*", c="#FFD700", edgecolors="#111111", linewidths=0.75, zorder=6)
    ax_ins.set_xlim(667.2, 675.2)
    ax_ins.set_ylim(2723.5, 2736.8)
    ax_ins.set_aspect("equal")
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    ax_ins.set_xlabel("")
    ax_ins.set_ylabel("")
    ax_ins.set_title("Central Spine Zoom", fontsize=8.4, fontweight="bold", pad=3)
    for sp in ax_ins.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.95)
    mark_inset(ax, ax_ins, loc1=1, loc2=4, fc="none", ec="#444444", lw=0.7, ls="--", zorder=7)

    # 10 km Scalebar & North Arrow
    sb_x0 = xmin - pad_x_l + 1.8
    sb_y0 = ymin - pad_y + 1.8
    ax.plot([sb_x0, sb_x0 + 10.0], [sb_y0, sb_y0], color="#111111", lw=2.2, zorder=8)
    ax.plot([sb_x0, sb_x0], [sb_y0 - 0.35, sb_y0 + 0.35], color="#111111", lw=1.1, zorder=8)
    ax.plot([sb_x0 + 10.0, sb_x0 + 10.0], [sb_y0 - 0.35, sb_y0 + 0.35], color="#111111", lw=1.1, zorder=8)
    ax.text(sb_x0 + 5.0, sb_y0 + 0.55, "10 km", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    na_x = xmin - pad_x_l + 2.8
    na_y = ymax + pad_y - 4.5
    ax.annotate(
        "N",
        xy=(na_x, na_y + 2.6),
        xytext=(na_x, na_y),
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#111111"),
        zorder=8,
    )

    sm_cbar = mpl.cm.ScalarMappable(cmap="YlGnBu", norm=mpl.colors.Normalize(vmin=vmin, vmax=vmax))
    sm_cbar._A = []
    cbar = fig.colorbar(sm_cbar, ax=ax, fraction=0.036, pad=0.02, shrink=0.62)
    cbar.set_label("Thermally Independent NPM Readiness (0–1)", fontsize=8.6)

    line_handles = [Line2D([0], [0], color=col, lw=2.2, label=line.replace("_", " ")) for line, col in LINE_COLORS.items()]
    station_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FFD700", markeredgecolor="#111", markersize=9.5, label="3-Line Hub (n=1)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor="#111", markersize=6.0, label="2-Line Hub (n=9)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#222", markersize=4.8, label="1-Line Node (n=73)"),
    ]
    ax.legend(
        handles=line_handles + station_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.3,
        columnspacing=0.95,
    )

    save_dual(fig, "Fig1_Study_Area_Riyadh_Metro_Catchments_v3")


# =============================================================================
# FIGURE 2: STACKED 6.6-INCH (A) CRITIC vs. VARIANCE SHARE & (B) QUADRANT PROFILES
# =============================================================================
def make_figure_2(df: pd.DataFrame, tbl2: pd.DataFrame) -> None:
    print("[2/4] Generating Figure 2 (6.6 in Stacked CRITIC Weights & Quadrant Sub-Scores)...")
    npm_t2 = tbl2[tbl2["Index_Family"] == "NPM_Readiness_12Ind"].copy()
    npm_t2 = npm_t2.iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.50, 7.95),
        gridspec_kw={"height_ratios": [1.30, 1.0], "hspace": 0.48},
    )
    fig.subplots_adjust(left=0.35, right=0.97, top=0.94, bottom=0.10)

    y_pos = np.arange(len(npm_t2))
    h = 0.37
    w_pct = npm_t2["CRITIC_Weight"].to_numpy() * 100.0
    v_pct = npm_t2["Actual_VarCov_Share"].to_numpy() * 100.0

    ax1.barh(y_pos + h / 2, w_pct, height=h, color="#0072B2", label="Nominal CRITIC Weight (%)")
    ax1.barh(y_pos - h / 2, v_pct, height=h, color="#E69F00", alpha=0.94, label="Realized Variance Share (%)")
    ax1.axvline(100.0 / 12.0, color="#444444", linestyle="--", lw=1.05, label="Equal Weight (8.33%)")
    ax1.axvline(0.0, color="#111111", lw=0.7)

    compact_ind_map = {
        "node_lines_count": "[Node] Metro Lines Served",
        "node_rail_closeness": "[Node] Rail Closeness Centrality",
        "node_feeder_bus_count": "[Node] Feeder Bus Stops",
        "true_ped_shed_ratio": "[Node] Pedestrian Shed Ratio",
        "ghsl_pop_density_sqkm": "[Place] Population Density",
        "ghsl_built_fraction": "[Place] Built-Up Fraction",
        "place_poi_density": "[Place] Functional POI Density",
        "place_landuse_entropy_raw": "[Place] 6-Class Land-Use Entropy",
        "morph_intersec_density": "[Morph] 15m Intersection Density",
        "morph_link_node_ratio": "[Morph] Link-to-Node Ratio",
        "morph_avg_block_len": "[Morph] Mean Block Length (inv.)",
        "morph_ped_infra_share": "[Morph] Pedestrian Infra. Share",
    }
    short_labels = [compact_ind_map.get(r["Indicator"], r["Indicator"]) for _, r in npm_t2.iterrows()]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_labels, fontsize=8.5)
    ax1.set_xlim(-3.2, 23.2)
    ax1.set_xlabel("Percentage Contribution (%)")
    ax1.set_title("(A) NPM CRITIC Weights vs. Realized Variance Share", loc="right", fontsize=9.2)
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.38, -0.16),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.3,
        columnspacing=0.8,
    )

    dims = [
        ("score_node", "Node"),
        ("score_place", "Place"),
        ("score_morphology", "Morphology"),
        ("score_microclimate", "Microclimate\n(External)"),
    ]
    quad_order = [
        "Q1_Benchmark_Cool_TOD",
        "Q2_Priority_Heat_Retrofit_TOD",
        "Q3_Infill_Intensification_Opportunity",
        "Q4_Dual_Deficit_Intervention",
    ]
    x_base = np.arange(len(dims))
    offsets = np.linspace(-0.25, 0.25, len(quad_order))

    for q_idx, q_name in enumerate(quad_order):
        sub = df[df["policy_quadrant"] == q_name]
        medians, err_lo, err_hi = [], [], []
        for col, _ in dims:
            med = float(sub[col].median())
            q25 = float(sub[col].quantile(0.25))
            q75 = float(sub[col].quantile(0.75))
            medians.append(med)
            err_lo.append(med - q25)
            err_hi.append(q75 - med)

        ax2.errorbar(
            x_base + offsets[q_idx],
            medians,
            yerr=[err_lo, err_hi],
            fmt=QUAD_MARKERS[q_name],
            markersize=6.2,
            capsize=3.2,
            lw=1.4,
            color=QUAD_COLORS[q_name],
            label=f"{QUAD_COMPACT[q_name]} (n={len(sub)})",
        )

    ax2.set_xticks(x_base)
    ax2.set_xticklabels([lbl for _, lbl in dims], fontsize=8.6)
    ax2.set_ylim(-0.07, 1.07)
    ax2.axhline(0.0, color="#999999", lw=0.6, linestyle=":")
    ax2.axhline(1.0, color="#999999", lw=0.6, linestyle=":")
    ax2.set_ylabel("Sub-Score (Median ± IQR, 0–1)")
    ax2.set_title("(B) Sub-Score Profiles Across Deterministic 2×2 Quadrants", loc="right", fontsize=9.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.38, -0.20),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.3,
        columnspacing=0.9,
    )

    save_dual(fig, "Fig2_CRITIC_Weights_and_Quadrant_Profiles_v3")


# =============================================================================
# FIGURE 3: 6.6-INCH DIURNAL THERMAL PHYSICS & ML-SEM FOREST PLOT (N=83 + N=80)
# =============================================================================
def make_figure_3(df: pd.DataFrame, tbl6: pd.DataFrame, tbl7: pd.DataFrame) -> None:
    print("[3/4] Generating Figure 3 (6.6 in Diurnal LST/SUHI & ML-SEM with N=80 & Penalized AIC)...")
    fig = plt.figure(figsize=(6.50, 8.15))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.35], hspace=0.40, wspace=0.33)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.94, bottom=0.12)

    diurnal_specs = [
        ("lst_landsat_morning_c", "ref_desert_morning_c", "suhi_morning_c", "(A) Morning (30 m)\n10:30 LT", "#E69F00"),
        ("lst_aqua_afternoon_c", "ref_desert_afternoon_c", "suhi_afternoon_c", "(B) Afternoon (1 km)\n13:30 LT", "#D55E00"),
        ("lst_aqua_night_c", "ref_desert_night_c", "suhi_night_c", "(C) Night (1 km)\n01:30 LT", "#0072B2"),
    ]

    for idx, (lst_col, ref_col, suhi_col, title, color) in enumerate(diurnal_specs):
        ax = fig.add_subplot(gs[0, idx])
        vals = df[lst_col].to_numpy(dtype=float)
        ref_val = float(df[ref_col].iloc[0])
        mean_suhi = float(df[suhi_col].mean())
        n_pos = int((df[suhi_col] > 0).sum())

        vp = ax.violinplot([vals], positions=[0], widths=0.58, showmeans=False, showmedians=True, showextrema=False)
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(0.32)
            body.set_edgecolor(color)
        vp["cmedians"].set_color("#111111")
        vp["cmedians"].set_linewidth(1.7)

        rng = np.random.default_rng(42 + idx)
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(jitter, vals, s=12, color=color, alpha=0.80, edgecolors="white", linewidths=0.3, zorder=3)

        ax.axhline(ref_val, color="#222222", linestyle="--", lw=1.2, zorder=4)
        y_lo = min(vals.min(), ref_val) - 0.85
        y_hi = max(vals.max(), ref_val) + 3.05
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(-0.52, 0.52)
        ax.set_xticks([0])
        ax.set_xticklabels([f"Mean {vals.mean():.2f} °C"], fontsize=8.4)
        if idx == 0:
            ax.set_ylabel("LST (°C)")
        ax.set_title(title, fontsize=8.9)
        ax.grid(axis="y", linestyle=":", alpha=0.6)

        badge = (
            f"Ref: {ref_val:.2f} °C\n"
            f"SUHI: {mean_suhi:+.2f} °C\n"
            f">0: {n_pos}/83"
        )
        ax.text(
            0.96, 0.96, badge,
            transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#888888", alpha=0.95),
            zorder=8,
        )

    ax_sem = fig.add_subplot(gs[1, :])
    t6_k6 = tbl6[(tbl6["Weight_Matrix"] == "KNN-6") & (tbl6["Predictor"] != "Intercept")].copy()
    t7_n80 = tbl7[(tbl7["Sample_Subset"] == "N80_No_Airport_Enclaves") & (tbl7["Predictor"] != "Intercept")].copy()
    predictors = list(dict.fromkeys(t6_k6["Predictor"].tolist()))

    nice_names = {
        "ghsl_bldg_height_m": "Building Height (m)",
        "ghsl_built_fraction": "Built-Up Fraction",
        "ndvi": "Summer NDVI",
        "albedo": "Broadband Albedo",
        "morph_intersec_density": "15m Intersections",
        "true_ped_shed_ratio": "Pedestrian Shed",
        "elevation_m": "Ground Elevation",
    }

    reg_meta = [
        ("Morning_Landsat_30m_1030LT", "Morning 30m", "#E69F00", "o", +0.23),
        ("Afternoon_MODIS_1km_1330LT", "Afternoon 1km", "#D55E00", "s", 0.0),
        ("Night_MODIS_1km_0130LT", "Night 1km", "#0072B2", "D", -0.23),
    ]

    y_idx = np.arange(len(predictors))[::-1]
    ax_sem.axvline(0.0, color="#222222", linestyle="--", lw=1.05, zorder=1)

    for reg_key, reg_lbl, col, mk, dy in reg_meta:
        sub = t6_k6[t6_k6["Thermal_Regime"] == reg_key].set_index("Predictor").loc[predictors]
        betas = sub["SEM_Beta_Std"].to_numpy(dtype=float)
        ci95 = 1.96 * sub["SEM_SE"].to_numpy(dtype=float)
        lam = float(sub["SEM_Lambda"].iloc[0])
        daic_pen = float(sub["Delta_AIC_Penalized"].iloc[0])

        ax_sem.errorbar(
            betas,
            y_idx + dy,
            xerr=ci95,
            fmt=mk,
            color=col,
            ecolor=col,
            markersize=5.6,
            capsize=2.8,
            lw=1.3,
            label=f"{reg_lbl} (λ={lam:.2f}, ΔAIC_pen={daic_pen:+.2f})",
            zorder=3,
        )

        # Overlay open markers for N=80 (excluding 3 KKIA Airport enclaves, from Table 7)
        sub80 = t7_n80[t7_n80["Thermal_Regime"] == reg_key].set_index("Predictor").loc[predictors]
        b80 = sub80["SEM_Beta_Std"].to_numpy(dtype=float)
        ax_sem.scatter(
            b80,
            y_idx + dy,
            marker=mk,
            s=32,
            facecolors="white",
            edgecolors="#111111",
            linewidths=0.95,
            zorder=5,
        )

    n80_handle = Line2D(
        [0], [0], marker="o", linestyle="none", markerfacecolor="white",
        markeredgecolor="#111111", markersize=5.6, label="Open markers: N=80 (no airport enclaves)",
    )
    handles, labels = ax_sem.get_legend_handles_labels()
    handles.append(n80_handle)
    labels.append("Open markers: N=80 (no airport enclaves)")

    ax_sem.set_yticks(y_idx)
    ax_sem.set_yticklabels([nice_names.get(p, p) for p in predictors], fontsize=8.6)
    ax_sem.set_xlabel("Standardized ML-SEM Slope (β ± 95% CI, °C per 1 SD; VIF < 2.6)")
    ax_sem.set_title("(D) Diurnal ML-SEM Associations (KNN-6; ΔAIC_pen = −LR + 2)", fontsize=9.1)
    ax_sem.grid(axis="x", linestyle=":", alpha=0.6)
    ax_sem.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.43, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.3,
        columnspacing=0.8,
    )

    save_dual(fig, "Fig3_Diurnal_Thermal_Physics_and_ML_SEM_v3")


# =============================================================================
# FIGURE 4: 6.6-INCH 2-ROW QUADRANT SCATTER + BH-FDR LISA MAPS WITH ZOOM INSETS
# =============================================================================
def make_figure_4(vor: gpd.GeoDataFrame, df: pd.DataFrame, verified: dict) -> None:
    print("[4/4] Generating Figure 4 (6.6 in 2x2 Quadrant + BH-FDR LISA Maps with Zoom Insets)...")
    fig = plt.figure(figsize=(6.50, 8.15))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], hspace=0.45, wspace=0.16)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.94, bottom=0.10)

    ax0 = fig.add_subplot(gs[0, :])
    npm_med = verified["typology_audit"]["npm_median_threshold"]
    heat_med = verified["typology_audit"]["thermal_stress_median_threshold"]

    ax0.axvline(npm_med, color="#333333", linestyle="--", lw=1.05, zorder=1)
    ax0.axhline(heat_med, color="#333333", linestyle="--", lw=1.05, zorder=1)

    for q_name, col in QUAD_COLORS.items():
        sub = df[(df["policy_quadrant"] == q_name) & (df["is_airport_enclave"] == 0)]
        ax0.scatter(
            sub["NPM_Readiness"],
            sub["thermal_stress_index"],
            s=38,
            marker=QUAD_MARKERS[q_name],
            c=col,
            edgecolors="#222222",
            linewidths=0.45,
            alpha=0.88,
            label=f"{QUAD_COMPACT[q_name]} (n={(df['policy_quadrant'] == q_name).sum()})",
            zorder=3,
        )

    air = df[df["is_airport_enclave"] == 1]
    ax0.scatter(
        air["NPM_Readiness"],
        air["thermal_stress_index"],
        s=62,
        marker="D",
        c="#111111",
        edgecolors="#FFD700",
        linewidths=1.05,
        label="Airport Enclaves (n=3)",
        zorder=5,
    )

    key_pts = [
        ("RUH_53", "KAFD (#25)", (0.022, -0.054)),
        ("RUH_71", "Qasr Al Hokm", (-0.118, 0.040)),
        ("RUH_76", "STC", (-0.072, -0.058)),
        ("RUH_06", "Airport T1–2", (0.022, 0.032)),
        ("RUH_36", "Bank Al Bilad (#1)", (-0.095, -0.132)),
    ]
    for sid, lbl, (dx, dy) in key_pts:
        row = df[df["station_id"] == sid]
        if row.empty:
            continue
        x0, y0 = float(row["NPM_Readiness"].iloc[0]), float(row["thermal_stress_index"].iloc[0])
        ax0.annotate(
            lbl,
            xy=(x0, y0),
            xytext=(x0 + dx, y0 + dy),
            fontsize=8.4,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#666666", alpha=0.92),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"),
            zorder=6,
        )

    ax0.set_xlim(0.09, 0.62)
    ax0.set_ylim(0.24, 0.82)
    ax0.set_xlabel("Thermally Independent Structural NPM Readiness (0–1)")
    ax0.set_ylabel("External Thermal Stress Index (0–1)")
    ax0.set_title("(A) Deterministic 2×2 Operational Policy Quadrant (Median Split)")
    ax0.grid(True, linestyle=":", alpha=0.55)
    ax0.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.3,
        columnspacing=0.75,
    )

    vor_km = vor.copy()
    vor_km["geometry"] = vor_km.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
    # Bounds (672.3, 675.9, 2721.9, 2727.8) enclose the compact 10-station south-central HH core (<= 0.82 km)
    lisa_panels = [
        ("lisa_NPM_Readiness_fdr", "(B) BH-FDR LISA: NPM Readiness", (671.2, 673.2, 2759.0, 2762.1), "KKIA LL (n=3)"),
        ("lisa_lst_aqua_night_c_fdr", "(C) BH-FDR LISA: Night LST", (672.3, 675.9, 2721.9, 2727.8), "Core HH (10/13)"),
    ]

    lisa_axes = []
    for p_idx, (col_fdr, title, ins_bounds, ins_title) in enumerate(lisa_panels):
        ax = fig.add_subplot(gs[1, p_idx])
        lisa_axes.append(ax)
        colors_series = vor_km[col_fdr].map(LISA_COLORS).fillna("#E6E6E6")
        vor_km.plot(ax=ax, color=colors_series, edgecolor="#333333", linewidth=0.42, zorder=2)

        counts = vor_km[col_fdr].value_counts().to_dict()
        summary_txt = f"HH={counts.get('HH', 0)} | LL={counts.get('LL', 0)}\nHL={counts.get('HL', 0)} | LH={counts.get('LH', 0)}"
        ax.text(
            0.03, 0.97, summary_txt,
            transform=ax.transAxes, ha="left", va="top", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#888888", alpha=0.93),
            zorder=7,
        )

        ins_rect = [0.59, 0.56, 0.38, 0.38] if p_idx == 0 else [0.57, 0.54, 0.39, 0.39]
        ax_i = ax.inset_axes(ins_rect)
        vor_km.plot(ax=ax_i, color=colors_series, edgecolor="#111111", linewidth=0.5, zorder=2)
        ax_i.set_xlim(ins_bounds[0], ins_bounds[1])
        ax_i.set_ylim(ins_bounds[2], ins_bounds[3])
        ax_i.set_aspect("equal")
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        ax_i.set_xlabel("")
        ax_i.set_ylabel("")
        ax_i.set_title(ins_title, fontsize=8.3, fontweight="bold", pad=2)
        for sp in ax_i.spines.values():
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.85)
        loc_pair = (2, 3) if p_idx == 0 else (2, 4)
        mark_inset(ax, ax_i, loc1=loc_pair[0], loc2=loc_pair[1], fc="none", ec="#444444", lw=0.65, ls="--", zorder=6)

        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("UTM Easting (km)")
        if p_idx == 0:
            ax.set_ylabel("UTM Northing (km)")
        else:
            ax.set_yticklabels([])
            ax.set_ylabel("")
        ax.set_xlim(653.0, 691.5)
        ax.set_ylim(2715.0, 2764.5)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.5)

    lisa_handles = [
        mpatches.Patch(facecolor=LISA_COLORS["HH"], edgecolor="#333", label="HH (Hotspot)"),
        mpatches.Patch(facecolor=LISA_COLORS["LL"], edgecolor="#333", label="LL (Coldspot)"),
        mpatches.Patch(facecolor=LISA_COLORS["HL"], edgecolor="#333", label="HL Outlier"),
        mpatches.Patch(facecolor=LISA_COLORS["LH"], edgecolor="#333", label="LH Outlier"),
        mpatches.Patch(facecolor=LISA_COLORS["NS"], edgecolor="#333", label="Not Sig. (q≥0.05)"),
    ]
    lisa_axes[0].legend(
        handles=lisa_handles,
        loc="upper center",
        bbox_to_anchor=(1.08, -0.16),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.3,
        columnspacing=0.8,
    )

    save_dual(fig, "Fig4_Policy_Quadrant_and_FDR_LISA_v3")


def main() -> None:
    print("=" * 80)
    print("RIYADH METRO v3 PIPELINE -- SCRIPT 04: 6.6-INCH N10 PUBLICATION FIGURES")
    print("=" * 80)
    df = pd.read_csv(OUT_DIR / "riyadh_tod_83_replication_v3.csv")
    vor = gpd.read_file(OUT_DIR / "riyadh_tod_83_enriched_utm38n_v3.geojson")
    tbl2 = pd.read_csv(OUT_DIR / "Table_2_CRITIC_Weights_and_Variance_Shares_v3.csv")
    tbl6 = pd.read_csv(OUT_DIR / "Table_6_Diurnal_OLS_vs_ML_SEM_v3.csv")
    tbl7 = pd.read_csv(OUT_DIR / "Table_7_Subset_SEM_Sensitivity_N83_N80_N79_v3.csv")
    with open(OUT_DIR / "manuscript_verified_numbers_v3.json", "r", encoding="utf-8") as f:
        verified = json.load(f)

    make_figure_1(vor, df)
    make_figure_2(df, tbl2)
    make_figure_3(df, tbl6, tbl7)
    make_figure_4(vor, df, verified)

    print("\n[SUCCESS] Script 04 completed. All 6.6-inch N10 figures saved in:", FIG_DIR)


if __name__ == "__main__":
    main()
