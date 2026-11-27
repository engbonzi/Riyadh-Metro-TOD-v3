#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 03: Riyadh Metro (N = 83) CRITIC Weighting, Thermally Independent NPM Readiness,
2x2 Policy Quadrant vs. K-Means Stability Audit, Two-Tailed BH-FDR LISA, and
Unconstrained ML-SEM Diurnal Thermal Econometrics (v3)

Target Journal: Sustainable Cities and Society (Elsevier)
Environment: Windows 11 Pro | Python 3.11
Dependencies: numpy, pandas, geopandas, scipy, scikit-learn, statsmodels,
              libpysal, esda, openpyxl (spreg optional; exact ML-SEM fallback included)
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Tuple


def round_half_up(val: float, ndigits: int = 2) -> float:
    """Deterministic standard half-up rounding so LR, Delta_AIC_spreg, and Delta_AIC_pen align."""
    q = Decimal("10") ** (-ndigits)
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

import libpysal
from esda.moran import Moran, Moran_Local

try:
    import spreg
    HAS_SPREG = True
except ImportError:
    HAS_SPREG = False

warnings.filterwarnings("ignore")

# =============================================================================
# 1. PATHS & REPRODUCIBILITY SETTINGS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
DIRICHLET_DRAWS = 10000
LISA_PERMUTATIONS = 9999
BOOTSTRAP_ITER = 200
MAX_ALLOWED_VIF = 3.0
AIRPORT_IDS = ["RUH_06", "RUH_07", "RUH_08"]


def resolve_input_file(filename: str) -> Path:
    """Locate input CSV/GeoJSON in outputs_v3/ or scripts root."""
    candidates = [
        OUT_DIR / filename,
        BASE_DIR / filename,
        OUT_DIR / "gee_downloads" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Required input file '{filename}' not found in {OUT_DIR} or {BASE_DIR}.\n"
        f"Download the GEE Drive CSVs into '{OUT_DIR}' before running Script 03."
    )


# =============================================================================
# 2. INDICATOR DEFINITIONS (STRICT SEPARATION OF STRUCTURAL vs. THERMAL)
# =============================================================================
# Structural TOD Readiness (NPM: 12 indicators across Node, Place, Morphology)
# Strictly EXCLUDES all LST/NDVI/Albedo variables to prevent statistical circularity.
NPM_INDICATORS: List[Tuple[str, str, int, str]] = [
    # (column_name, dimension, polarity [+1 higher=better, -1 lower=better], label)
    ("node_lines_count", "Node", +1, "Metro Lines Served (n)"),
    ("node_rail_closeness", "Node", +1, "Rail Network Closeness Centrality (km^-1)"),
    ("node_feeder_bus_count", "Node", +1, "Feeder Bus Stops in Catchment (n)"),
    ("true_ped_shed_ratio", "Node", +1, "Pedestrian Shed Ratio (0-1)"),
    ("ghsl_pop_density_sqkm", "Place", +1, "GHSL Population Density (persons/km^2)"),
    ("ghsl_built_fraction", "Place", +1, "GHSL Built-Up Surface Fraction (0-1)"),
    ("place_poi_density", "Place", +1, "Functional POI Density (POIs/km^2)"),
    ("place_landuse_entropy_raw", "Place", +1, "6-Class Functional Land-Use Entropy (0-1)"),
    ("morph_intersec_density", "Morphology", +1, "Consolidated Intersection Density (15m, /km^2)"),
    ("morph_link_node_ratio", "Morphology", +1, "Street Link-to-Node Connectivity Ratio"),
    ("morph_avg_block_len", "Morphology", -1, "Mean Street Block Length (m, inverted)"),
    ("morph_ped_infra_share", "Morphology", +1, "Dedicated Pedestrian Infrastructure Share (0-1)"),
]

# External Microclimate / Thermal Indicators (4 indicators)
MICROCLIMATE_INDICATORS: List[Tuple[str, str, int, str]] = [
    ("lst_landsat_morning_c", "Microclimate", -1, "Landsat 30m Morning LST (degC, inverted)"),
    ("lst_aqua_night_c", "Microclimate", -1, "MODIS 1km Night LST (degC, inverted)"),
    ("ndvi", "Microclimate", +1, "Landsat 30m Summer NDVI (-1 to 1)"),
    ("albedo", "Microclimate", +1, "Landsat 30m Liang Broadband Albedo (0-1)"),
]

ALL_ATOPI_INDICATORS = NPM_INDICATORS + MICROCLIMATE_INDICATORS


# =============================================================================
# 3. DATA LOADING & ANTI-CORRUPTION PHYSICS VERIFICATION
# =============================================================================
def load_and_merge_v3_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    osm_path = resolve_input_file("riyadh_osm_network_v3.csv")
    gee_catch_path = resolve_input_file("riyadh_gee_catchments_83_v3.csv")
    gee_rings_path = resolve_input_file("riyadh_gee_rings_164_v3.csv")
    vor_path = resolve_input_file("riyadh_voronoi_83_catchments_utm38n_v3.geojson")

    osm = pd.read_csv(osm_path)
    gee = pd.read_csv(gee_catch_path)
    rings = pd.read_csv(gee_rings_path)
    vor = gpd.read_file(vor_path)

    # Clean GEE auto-exported metadata columns if present
    gee = gee.drop(columns=[c for c in ["system:index", ".geo", "area_sqkm"] if c in gee.columns])
    rings = rings.drop(columns=[c for c in ["system:index", ".geo"] if c in rings.columns])

    assert len(osm) == 83, f"Expected 83 OSM rows, found {len(osm)}"
    assert len(gee) == 83, f"Expected 83 GEE catchment rows, found {len(gee)}"

    # Compute exact Landsat 30 m core-vs-periphery radial thermal gradient (0-400m minus 400-800m)
    inner = rings[rings["ring"] == "0_400m"][["station_id", "lst_landsat_morning_c", "ndvi"]].rename(
        columns={"lst_landsat_morning_c": "lst_morning_inner_0_400m_c", "ndvi": "ndvi_inner_0_400m"}
    )
    outer = rings[rings["ring"] == "400_800m"][["station_id", "lst_landsat_morning_c", "ndvi"]].rename(
        columns={"lst_landsat_morning_c": "lst_morning_outer_400_800m_c", "ndvi": "ndvi_outer_400_800m"}
    )
    ring_grad = inner.merge(outer, on="station_id", how="left")
    ring_grad["clim_lst_core_grad_c"] = (
        ring_grad["lst_morning_inner_0_400m_c"] - ring_grad["lst_morning_outer_400_800m_c"]
    )
    ring_grad["clim_ndvi_core_grad"] = ring_grad["ndvi_inner_0_400m"] - ring_grad["ndvi_outer_400_800m"]

    df = (
        osm.merge(gee, on="station_id", how="inner")
        .merge(ring_grad, on="station_id", how="left")
        .sort_values("station_id")
        .reset_index(drop=True)
    )
    assert len(df) == 83, f"Merged dataset has {len(df)} rows instead of 83!"

    # Ensure GeoDataFrame aligns strictly with df row order
    vor = vor.set_index("station_id").loc[df["station_id"]].reset_index()
    return df, rings, vor


def run_data_integrity_and_physics_audit(df: pd.DataFrame) -> dict:
    """
    Hard anti-corruption check ensuring the v2 MODIS quadratic smoothing artifact
    and GHSL scaling bugs are completely eliminated.
    """
    print("\n[AUDIT 1/5] Running anti-corruption & physical plausibility checks on v3 GEE data...")
    x = (df["x_utm"].to_numpy(dtype=float) - df["x_utm"].mean()) / df["x_utm"].std()
    y = (df["y_utm"].to_numpy(dtype=float) - df["y_utm"].mean()) / df["y_utm"].std()
    X_quad = np.column_stack([np.ones(len(df)), x, y, x**2, x * y, y**2])

    def quad_r2(vals: np.ndarray) -> float:
        coef, _, _, _ = np.linalg.lstsq(X_quad, vals, rcond=None)
        pred = X_quad @ coef
        ss_res = np.sum((vals - pred) ** 2)
        ss_tot = np.sum((vals - vals.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0

    r2_morn = quad_r2(df["lst_landsat_morning_c"].to_numpy(dtype=float))
    r2_aft = quad_r2(df["lst_aqua_afternoon_c"].to_numpy(dtype=float))
    r2_night = quad_r2(df["lst_aqua_night_c"].to_numpy(dtype=float))

    sd_aft = float(df["lst_aqua_afternoon_c"].std(ddof=1))
    sd_night = float(df["lst_aqua_night_c"].std(ddof=1))
    uniq_aft = int(df["lst_aqua_afternoon_c"].round(4).nunique())
    uniq_night = int(df["lst_aqua_night_c"].round(4).nunique())

    n_pos_suhi_night = int((df["suhi_night_c"] > 0).sum())
    n_pos_suhi_morn = int((df["suhi_morning_c"] > 0).sum())
    n_pos_suhi_aft = int((df["suhi_afternoon_c"] > 0).sum())

    pop_max = float(df["ghsl_pop_density_sqkm"].max())
    pop_mean = float(df["ghsl_pop_density_sqkm"].mean())
    bldg_min = float(df["ghsl_built_fraction"].min())
    bldg_max = float(df["ghsl_built_fraction"].max())
    bldg_at_1 = int((df["ghsl_built_fraction"] >= 0.999).sum())

    audit = {
        "quad_r2_landsat_morning": round(r2_morn, 5),
        "quad_r2_modis_afternoon": round(r2_aft, 5),
        "quad_r2_modis_night": round(r2_night, 5),
        "sd_modis_afternoon_c": round(sd_aft, 4),
        "sd_modis_night_c": round(sd_night, 4),
        "unique_modis_afternoon": uniq_aft,
        "unique_modis_night": uniq_night,
        "mean_suhi_morning_c": round(float(df["suhi_morning_c"].mean()), 3),
        "mean_suhi_afternoon_c": round(float(df["suhi_afternoon_c"].mean()), 3),
        "mean_suhi_night_c": round(float(df["suhi_night_c"].mean()), 3),
        "stations_positive_suhi_morning": n_pos_suhi_morn,
        "stations_positive_suhi_afternoon": n_pos_suhi_aft,
        "stations_positive_suhi_night": n_pos_suhi_night,
        "ghsl_pop_density_mean_sqkm": round(pop_mean, 2),
        "ghsl_pop_density_max_sqkm": round(pop_max, 2),
        "ghsl_built_fraction_range": [round(bldg_min, 4), round(bldg_max, 4)],
        "ghsl_built_fraction_at_cap_n": bldg_at_1,
        "valid_radial_gradient_n": int(df["clim_lst_core_grad_c"].notna().sum()),
        "mean_radial_core_grad_c": round(float(df["clim_lst_core_grad_c"].mean(skipna=True)), 4),
        "ndvi_max": round(float(df["ndvi"].max()), 4),
    }

    print(f"  Landsat Morning LST: quad R^2={r2_morn:.4f} | mean SUHI={audit['mean_suhi_morning_c']:+.2f} C ({n_pos_suhi_morn}/83 >0)")
    print(f"  MODIS Afternoon LST: quad R^2={r2_aft:.4f}, SD={sd_aft:.3f} C, unique={uniq_aft}/83 | mean SUHI={audit['mean_suhi_afternoon_c']:+.2f} C ({n_pos_suhi_aft}/83 >0)")
    print(f"  MODIS Night LST:     quad R^2={r2_night:.4f}, SD={sd_night:.3f} C, unique={uniq_night}/83 | mean SUHI={audit['mean_suhi_night_c']:+.2f} C ({n_pos_suhi_night}/83 >0)")
    print(f"  GHSL Pop Density:    mean={pop_mean:,.1f}, max={pop_max:,.1f} persons/km^2")
    print(f"  GHSL Built Fraction: [{bldg_min:.4f}, {bldg_max:.4f}] (n at 1.0 cap={bldg_at_1})")

    # Hard anti-corruption assertions
    assert r2_aft < 0.90, f"FATAL: MODIS Afternoon LST appears spatially smoothed/corrupted (quad R^2={r2_aft:.6f})!"
    assert r2_night < 0.90, f"FATAL: MODIS Night LST appears spatially smoothed/corrupted (quad R^2={r2_night:.6f})!"
    assert sd_aft > 0.15, f"FATAL: MODIS Afternoon SD suspiciously flat ({sd_aft:.4f} C)!"
    assert sd_night > 0.15, f"FATAL: MODIS Night SD suspiciously flat ({sd_night:.4f} C)!"
    assert pop_max < 100000.0, f"FATAL: GHSL Pop Density max={pop_max:,.1f} still has 10x scaling error!"
    assert bldg_max <= 1.0001 and bldg_at_1 < 10, f"FATAL: GHSL Built Fraction is saturated/capped (n_at_1={bldg_at_1})!"

    print("  [PASS] All GEE anti-corruption & physical plausibility checks PASSED.")
    return audit


# =============================================================================
# 4. CRITIC WEIGHTING, ACTUAL VARIANCE SHARES & SENSITIVITY (TABLES 2 & 3)
# =============================================================================
def minmax_normalize(df: pd.DataFrame, spec: List[Tuple[str, str, int, str]]) -> pd.DataFrame:
    norm = pd.DataFrame(index=df.index)
    for col, _, pol, _ in spec:
        vals = df[col].to_numpy(dtype=float)
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        span = vmax - vmin if vmax > vmin else 1.0
        scaled = (vals - vmin) / span
        norm[col] = scaled if pol == +1 else (1.0 - scaled)
    return norm


def compute_critic_weights(
    df: pd.DataFrame, spec: List[Tuple[str, str, int, str]], index_name: str
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """
    Exact Diakoulaki et al. (1995) CRITIC weighting + actual variance-covariance share
    decomposition + comparison to equal weighting.
    """
    cols = [c for c, _, _, _ in spec]
    Z = minmax_normalize(df, spec)
    Z_mat = Z.to_numpy(dtype=float)
    m = len(cols)

    sigmas = np.std(Z_mat, axis=0, ddof=1)
    corr_mat = np.corrcoef(Z_mat, rowvar=False)
    sum_1_minus_r = np.sum(1.0 - corr_mat, axis=1)
    conflict_cj = sigmas * sum_1_minus_r
    weights = conflict_cj / np.sum(conflict_cj)
    equal_w = np.full(m, 1.0 / m)

    # Composite index scores
    score_critic = Z_mat @ weights
    score_equal = Z_mat @ equal_w

    # Exact variance-covariance contribution share of each indicator to Var(Y_critic)
    # Var(Y) = sum_j Cov(w_j * z_j, Y) -> share_j = Cov(w_j * z_j, Y) / Var(Y)
    var_y = float(np.var(score_critic, ddof=1))
    cov_shares = np.array(
        [
            float(np.cov(weights[j] * Z_mat[:, j], score_critic, ddof=1)[0, 1]) / var_y
            for j in range(m)
        ]
    )

    rho_eq, p_eq = stats.spearmanr(score_critic, score_equal)
    r_eq, _ = stats.pearsonr(score_critic, score_equal)

    rows = []
    for j, (col, dim, pol, label) in enumerate(spec):
        raw_vals = df[col].to_numpy(dtype=float)
        rows.append(
            {
                "Index_Family": index_name,
                "Dimension": dim,
                "Indicator": col,
                "Label": label,
                "Polarity": "+" if pol == +1 else "-",
                "Raw_Mean": round(float(np.mean(raw_vals)), 4),
                "Raw_SD": round(float(np.std(raw_vals, ddof=1)), 4),
                "Raw_Min": round(float(np.min(raw_vals)), 4),
                "Raw_Max": round(float(np.max(raw_vals)), 4),
                "Norm_Sigma_j": round(float(sigmas[j]), 5),
                "Sum_1_minus_r_jk": round(float(sum_1_minus_r[j]), 5),
                "Conflict_Cj": round(float(conflict_cj[j]), 5),
                "CRITIC_Weight": round(float(weights[j]), 5),
                "Equal_Weight": round(float(equal_w[j]), 5),
                "Actual_VarCov_Share": round(float(cov_shares[j]), 5),
            }
        )

    tbl = pd.DataFrame(rows)
    dim_summary = (
        tbl.groupby("Dimension")[["CRITIC_Weight", "Equal_Weight", "Actual_VarCov_Share"]]
        .sum()
        .round(4)
        .to_dict(orient="index")
    )
    meta = {
        "index_name": index_name,
        "n_indicators": m,
        "spearman_vs_equal_weight": round(float(rho_eq), 5),
        "spearman_vs_equal_weight_p": float(p_eq),
        "pearson_vs_equal_weight": round(float(r_eq), 5),
        "dimension_weight_vs_var_shares": dim_summary,
    }
    return tbl, pd.Series(score_critic, index=df.index), pd.Series(score_equal, index=df.index), meta


def run_weighting_sensitivity(
    df: pd.DataFrame,
    spec: List[Tuple[str, str, int, str]],
    base_score: pd.Series,
    index_name: str,
) -> Tuple[pd.DataFrame, dict]:
    """
    10,000-draw Dirichlet Monte Carlo weight perturbation + Leave-One-Indicator-Out (LOO).
    """
    Z = minmax_normalize(df, spec).to_numpy(dtype=float)
    n, m = Z.shape
    base_arr = base_score.to_numpy(dtype=float)
    base_ranks = stats.rankdata(-base_arr, method="average")
    base_top10 = set(np.argsort(-base_arr)[:10])

    # 1. Dirichlet Monte Carlo (10,000 draws)
    rng = np.random.default_rng(RANDOM_SEED)
    W_sim = rng.dirichlet(np.ones(m), size=DIRICHLET_DRAWS)  # (10000, m)
    S_sim = Z @ W_sim.T  # (83, 10000)

    rhos = np.empty(DIRICHLET_DRAWS)
    taus = np.empty(DIRICHLET_DRAWS)
    jaccards = np.empty(DIRICHLET_DRAWS)
    sim_ranks = np.empty((n, DIRICHLET_DRAWS))

    for d in range(DIRICHLET_DRAWS):
        s_d = S_sim[:, d]
        rhos[d] = stats.spearmanr(base_arr, s_d).statistic
        taus[d] = stats.kendalltau(base_arr, s_d).statistic
        top10_d = set(np.argsort(-s_d)[:10])
        jaccards[d] = len(base_top10 & top10_d) / len(base_top10 | top10_d)
        sim_ranks[:, d] = stats.rankdata(-s_d, method="average")

    rank_ci_widths = np.percentile(sim_ranks, 97.5, axis=1) - np.percentile(sim_ranks, 2.5, axis=1)

    rows = [
        {
            "Index_Family": index_name,
            "Test_Type": "Dirichlet_MC_10000",
            "Dropped_Indicator": "None (Full Random Simplex)",
            "Spearman_rho_Mean": round(float(np.mean(rhos)), 5),
            "Spearman_rho_P05": round(float(np.percentile(rhos, 5)), 5),
            "Spearman_rho_Min": round(float(np.min(rhos)), 5),
            "Kendall_tau_Mean": round(float(np.mean(taus)), 5),
            "Top10_Jaccard_Mean": round(float(np.mean(jaccards)), 4),
            "Max_Rank_Shift_or_Median_CI95": round(float(np.median(rank_ci_widths)), 2),
        }
    ]

    # 2. Leave-One-Indicator-Out (LOO) with recomputed CRITIC weights
    loo_rhos = []
    for drop_idx, (col, dim, _, _) in enumerate(spec):
        keep_idx = [j for j in range(m) if j != drop_idx]
        Z_sub = Z[:, keep_idx]
        sig = np.std(Z_sub, axis=0, ddof=1)
        cm = np.corrcoef(Z_sub, rowvar=False)
        cj = sig * np.sum(1.0 - cm, axis=1)
        w_sub = cj / np.sum(cj)
        s_sub = Z_sub @ w_sub
        rho_loo = float(stats.spearmanr(base_arr, s_sub).statistic)
        tau_loo = float(stats.kendalltau(base_arr, s_sub).statistic)
        r_sub = stats.rankdata(-s_sub, method="average")
        max_shift = float(np.max(np.abs(base_ranks - r_sub)))
        top10_sub = set(np.argsort(-s_sub)[:10])
        jacc_sub = len(base_top10 & top10_sub) / len(base_top10 | top10_sub)
        loo_rhos.append(rho_loo)

        rows.append(
            {
                "Index_Family": index_name,
                "Test_Type": "Leave_One_Out_CRITIC",
                "Dropped_Indicator": f"{col} ({dim})",
                "Spearman_rho_Mean": round(rho_loo, 5),
                "Spearman_rho_P05": np.nan,
                "Spearman_rho_Min": round(rho_loo, 5),
                "Kendall_tau_Mean": round(tau_loo, 5),
                "Top10_Jaccard_Mean": round(jacc_sub, 4),
                "Max_Rank_Shift_or_Median_CI95": round(max_shift, 1),
            }
        )

    summary = {
        "dirichlet_mean_rho": round(float(np.mean(rhos)), 5),
        "dirichlet_p05_rho": round(float(np.percentile(rhos, 5)), 5),
        "dirichlet_min_rho": round(float(np.min(rhos)), 5),
        "dirichlet_mean_top10_jaccard": round(float(np.mean(jaccards)), 4),
        "median_station_rank_95ci_width": round(float(np.median(rank_ci_widths)), 2),
        "loo_min_rho": round(float(min(loo_rhos)), 5),
        "loo_mean_rho": round(float(np.mean(loo_rhos)), 5),
    }
    return pd.DataFrame(rows), summary


# =============================================================================
# 5. TYPOLOGY: 2x2 POLICY QUADRANT vs. K-MEANS STABILITY AUDIT (TABLE 4)
# =============================================================================
def run_typology_and_clustering_audit(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Compares:
      (A) Deterministic, seed-invariant 2x2 Policy Quadrant (NPM_Readiness vs. Thermal_Stress_Index)
          with explicit Airport Enclave sensitivity check (N=80 urban vs N=83 all).
      (B) Unsupervised K-means (k=2..6, n_init=100) on full N=83 and urban-only N=80,
          with multi-seed ARI, 200-iteration Bootstrap ARI, Ward ARI, Kruskal-Wallis &
          BH-FDR pairwise Mann-Whitney tests, and strictly data-driven labels.
    """
    print("\n[AUDIT 2/5] Building 2x2 Policy Quadrant & auditing K-means stability...")

    # External Thermal Exposure / Stress Index (equal-weighted min-max of Morning, Afternoon, Night LST & -NDVI)
    t_cols = [
        ("lst_landsat_morning_c", +1),
        ("lst_aqua_afternoon_c", +1),
        ("lst_aqua_night_c", +1),
        ("ndvi", -1),
    ]
    t_scaled = []
    for col, pol in t_cols:
        v = df[col].to_numpy(dtype=float)
        s = (v - v.min()) / (v.max() - v.min())
        t_scaled.append(s if pol == +1 else 1.0 - s)
    df["thermal_stress_index"] = np.mean(np.column_stack(t_scaled), axis=1)

    # ---- (A) 2x2 Policy Quadrant (Deterministic Median Split) ----
    npm_med = float(df["NPM_Readiness"].median())
    heat_med = float(df["thermal_stress_index"].median())

    def assign_quadrant(row) -> str:
        hi_npm = row["NPM_Readiness"] >= npm_med
        hi_heat = row["thermal_stress_index"] >= heat_med
        if hi_npm and not hi_heat:
            return "Q1_Benchmark_Cool_TOD"
        if hi_npm and hi_heat:
            return "Q2_Priority_Heat_Retrofit_TOD"
        if not hi_npm and not hi_heat:
            return "Q3_Infill_Intensification_Opportunity"
        return "Q4_Dual_Deficit_Intervention"

    df["policy_quadrant"] = df.apply(assign_quadrant, axis=1)
    df["is_airport_enclave"] = df["station_id"].isin(AIRPORT_IDS).astype(int)

    # Quadrant summary + Kruskal-Wallis check across quadrants
    quad_rows = []
    profile_vars = [
        "NPM_Readiness", "thermal_stress_index", "score_node", "score_place",
        "score_morphology", "node_lines_count", "ghsl_pop_density_sqkm",
        "morph_intersec_density", "lst_landsat_morning_c", "lst_aqua_afternoon_c",
        "lst_aqua_night_c", "ndvi",
    ]
    for q_name, grp in df.groupby("policy_quadrant"):
        rec = {"Classification_Scheme": "Policy_Quadrant_2x2_All83", "Group": q_name, "n": len(grp)}
        for v in profile_vars:
            rec[f"{v}_mean"] = round(float(grp[v].mean()), 4)
        quad_rows.append(rec)

    # ---- (B) K-Means Stability Audit (Full N=83 AND Urban-Only N=80) ----
    feat_cols = ["score_node", "score_place", "score_morphology", "score_microclimate"]

    def audit_kmeans_subset(sub_df: pd.DataFrame, tag: str) -> Tuple[dict, np.ndarray]:
        X = sub_df[feat_cols].to_numpy(dtype=float)
        X_z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)

        k_metrics = {}
        best_k = 3
        best_sil = -1.0
        for k in range(2, 7):
            km = KMeans(n_clusters=k, n_init=100, random_state=RANDOM_SEED)
            lbl = km.fit_predict(X_z)
            sil = float(silhouette_score(X_z, lbl))
            k_metrics[f"k{k}_silhouette"] = round(sil, 4)
            if sil > best_sil:
                best_sil = sil
                best_k = k

        # Evaluate k=3 specifically (for direct comparison to v2) AND optimal k
        km_opt = KMeans(n_clusters=best_k, n_init=100, random_state=RANDOM_SEED)
        lbl_opt = km_opt.fit_predict(X_z)
        sil_samples = silhouette_samples(X_z, lbl_opt)

        # Multi-seed stability (20 distinct seeds with n_init=100)
        seed_labels = []
        for s in range(20):
            seed_labels.append(KMeans(n_clusters=best_k, n_init=100, random_state=100 + s).fit_predict(X_z))
        pairwise_aris = [
            adjusted_rand_score(seed_labels[i], seed_labels[j])
            for i in range(len(seed_labels))
            for j in range(i + 1, len(seed_labels))
        ]

        # Bootstrap ARI (200 resamples)
        rng = np.random.default_rng(RANDOM_SEED)
        boot_aris = []
        n_sub = len(X_z)
        for b in range(BOOTSTRAP_ITER):
            idx = rng.choice(n_sub, size=n_sub, replace=True)
            uniq_idx = np.unique(idx)
            km_b = KMeans(n_clusters=best_k, n_init=50, random_state=RANDOM_SEED + b).fit(X_z[idx])
            pred_uniq = km_b.predict(X_z[uniq_idx])
            boot_aris.append(adjusted_rand_score(lbl_opt[uniq_idx], pred_uniq))

        # Ward hierarchical agreement
        Z_ward = linkage(X_z, method="ward")
        lbl_ward = fcluster(Z_ward, t=best_k, criterion="maxclust") - 1
        ward_ari = float(adjusted_rand_score(lbl_opt, lbl_ward))

        per_cluster_sil = {
            f"C{c+1}": round(float(sil_samples[lbl_opt == c].mean()), 4)
            for c in range(best_k)
        }
        info = {
            "subset": tag,
            "n": n_sub,
            "optimal_k_by_silhouette": best_k,
            "k_silhouettes": k_metrics,
            "optimal_k_mean_silhouette": round(best_sil, 4),
            "per_cluster_silhouette": per_cluster_sil,
            "multiseed_20_mean_ari": round(float(np.mean(pairwise_aris)), 4),
            "multiseed_20_min_ari": round(float(np.min(pairwise_aris)), 4),
            "bootstrap_200_mean_ari": round(float(np.mean(boot_aris)), 4),
            "ward_agreement_ari": round(ward_ari, 4),
        }
        return info, lbl_opt

    km_all_info, lbl_all = audit_kmeans_subset(df, "All_83_Stations")
    urban_mask = ~df["station_id"].isin(AIRPORT_IDS)
    km_urb_info, lbl_urb = audit_kmeans_subset(df[urban_mask], "Urban_Only_80_Airport_Isolated")

    # Assign data-driven cluster labels (ordered by descending NPM_Readiness mean)
    order_all = (
        pd.Series(df["NPM_Readiness"].to_numpy())
        .groupby(lbl_all)
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    remap_all = {old: new + 1 for new, old in enumerate(order_all)}
    df["kmeans_all83_cluster"] = [f"C{remap_all[c]}" for c in lbl_all]

    # Urban-only labels + explicit Airport Enclave label
    order_urb = (
        pd.Series(df.loc[urban_mask, "NPM_Readiness"].to_numpy())
        .groupby(lbl_urb)
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    remap_urb = {old: new + 1 for new, old in enumerate(order_urb)}
    urb_labels_full = pd.Series("Airport_Enclave", index=df.index)
    urb_labels_full.loc[urban_mask] = [f"U{remap_urb[c]}" for c in lbl_urb]
    df["kmeans_urban80_plus_airport"] = urb_labels_full

    for scheme_col, scheme_name in [
        ("kmeans_all83_cluster", f"KMeans_All83_k{km_all_info['optimal_k_by_silhouette']}"),
        ("kmeans_urban80_plus_airport", f"KMeans_Urban80_k{km_urb_info['optimal_k_by_silhouette']}_plus_Airport"),
    ]:
        for g_name, grp in df.groupby(scheme_col):
            rec = {"Classification_Scheme": scheme_name, "Group": g_name, "n": len(grp)}
            for v in profile_vars:
                rec[f"{v}_mean"] = round(float(grp[v].mean()), 4)
            quad_rows.append(rec)

    # Auxiliary external covariate variation across Policy Quadrants
    # Note: NPM_Readiness and thermal_stress_index (and its constituent LST/NDVI terms)
    # partition the quadrants deterministically by median split (separation holds by construction),
    # so Kruskal-Wallis is evaluated only on external covariates not used as split axes.
    kw_results = {
        "_methodological_note": (
            "Quadrants are deterministic median splits on NPM_Readiness and thermal_stress_index; "
            "Kruskal-Wallis is reported solely for external covariates not used as split axes."
        )
    }
    for v in ["ghsl_bldg_height_m", "elevation_m"]:
        groups = [g[v].to_numpy() for _, g in df.groupby("policy_quadrant")]
        H_stat, p_val = stats.kruskal(*groups)
        kw_results[v] = {"H": round(float(H_stat), 4), "p": float(p_val)}

    print(f"  2x2 Policy Quadrants: {df['policy_quadrant'].value_counts().to_dict()}")
    print(f"  KMeans (All 83):   opt_k={km_all_info['optimal_k_by_silhouette']}, sil={km_all_info['optimal_k_mean_silhouette']}, boot_ARI={km_all_info['bootstrap_200_mean_ari']}, ward_ARI={km_all_info['ward_agreement_ari']}")
    print(f"  KMeans (Urban 80): opt_k={km_urb_info['optimal_k_by_silhouette']}, sil={km_urb_info['optimal_k_mean_silhouette']}, boot_ARI={km_urb_info['bootstrap_200_mean_ari']}, ward_ARI={km_urb_info['ward_agreement_ari']}")

    summary = {
        "npm_median_threshold": round(npm_med, 5),
        "thermal_stress_median_threshold": round(heat_med, 5),
        "policy_quadrant_counts": df["policy_quadrant"].value_counts().to_dict(),
        "policy_quadrant_external_kruskal_wallis": kw_results,
        "kmeans_all83_audit": km_all_info,
        "kmeans_urban80_audit": km_urb_info,
    }
    return df, pd.DataFrame(quad_rows), summary


# =============================================================================
# 6. GLOBAL MORAN'S I & STANDARD TWO-TAILED BH-FDR LISA (TABLE 5)
# =============================================================================
def build_spatial_weights(df: pd.DataFrame) -> Dict[str, libpysal.weights.W]:
    coords = df[["x_utm", "y_utm"]].to_numpy(dtype=float)
    w_dict: Dict[str, libpysal.weights.W] = {}

    for k in [6, 4, 8]:
        w = libpysal.weights.KNN.from_array(coords, k=k)
        w.transform = "r"
        w_dict[f"KNN-{k}"] = w

    # IDW 3500 m (and verify island count; keep row-standardized)
    w_idw = libpysal.weights.DistanceBand.from_array(
        coords, threshold=3500.0, binary=False, alpha=-1.0, silence_warnings=True
    )
    w_idw.transform = "r"
    w_dict["IDW-3500m"] = w_idw
    return w_dict


def run_spatial_autocorrelation(
    df: pd.DataFrame, w_dict: Dict[str, libpysal.weights.W]
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Standard PySAL Global Moran's I and Local LISA with:
      - permutations = 9,999
      - strict two-tailed pseudo-p = min(1.0, 2 * p_sim) [theoretical floor = 0.0002]
      - Benjamini-Hochberg FDR correction at alpha = 0.05
    """
    print("\n[AUDIT 3/5] Running Global Moran's I & Two-Tailed BH-FDR LISA across 4 W-matrices...")
    target_vars = [
        ("NPM_Readiness", "Structural NPM Readiness (Thermally Independent)"),
        ("ATOPI_Descriptive", "Descriptive ATOPI Composite (4D)"),
        ("lst_landsat_morning_c", "Landsat 30m Morning LST (degC)"),
        ("lst_aqua_afternoon_c", "MODIS 1km Afternoon LST (degC)"),
        ("lst_aqua_night_c", "MODIS 1km Night LST (degC)"),
        ("thermal_stress_index", "External Thermal Stress Index"),
    ]

    quad_label_map = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    rows = []
    primary_summary = {}

    for w_name, w in w_dict.items():
        n_islands = len(w.islands)
        for col, desc in target_vars:
            y = df[col].to_numpy(dtype=float)
            np.random.seed(RANDOM_SEED)
            mi = Moran(y, w, permutations=LISA_PERMUTATIONS)
            # Standard two-tailed permutation p-value for Global Moran's I (floor 0.0002)
            p_global_2t = float(min(1.0, 2.0 * mi.p_sim))

            np.random.seed(RANDOM_SEED)
            lm = Moran_Local(y, w, permutations=LISA_PERMUTATIONS)
            # Standard PySAL two-tailed pseudo-p (floor = 2 / (9999 + 1) = 0.0002)
            p_local_2t = np.minimum(1.0, 2.0 * lm.p_sim)
            reject_fdr, q_fdr, _, _ = multipletests(p_local_2t, alpha=0.05, method="fdr_bh")

            sig_raw = p_local_2t < 0.05
            raw_labels = [quad_label_map[q] if s else "NS" for q, s in zip(lm.q, sig_raw)]
            fdr_labels = [quad_label_map[q] if s else "NS" for q, s in zip(lm.q, reject_fdr)]

            if w_name == "KNN-6":
                df[f"lisa_{col}_I"] = np.round(lm.Is, 5)
                df[f"lisa_{col}_p2t"] = np.round(p_local_2t, 5)
                df[f"lisa_{col}_qFDR"] = np.round(q_fdr, 5)
                df[f"lisa_{col}_raw"] = raw_labels
                df[f"lisa_{col}_fdr"] = fdr_labels

                primary_summary[col] = {
                    "global_moran_I": round(float(mi.I), 4),
                    "global_z_sim": round(float(mi.z_sim), 4),
                    "global_p_2t": round(p_global_2t, 5),
                    "lisa_raw_sig_n": int(np.sum(sig_raw)),
                    "lisa_fdr_sig_n": int(np.sum(reject_fdr)),
                    "lisa_fdr_HH": int(sum(1 for x in fdr_labels if x == "HH")),
                    "lisa_fdr_LL": int(sum(1 for x in fdr_labels if x == "LL")),
                    "lisa_fdr_HL": int(sum(1 for x in fdr_labels if x == "HL")),
                    "lisa_fdr_LH": int(sum(1 for x in fdr_labels if x == "LH")),
                    "min_p_2t_observed": round(float(np.min(p_local_2t)), 5),
                }

            rows.append(
                {
                    "Weight_Matrix": w_name,
                    "Islands_n": n_islands,
                    "Variable": col,
                    "Description": desc,
                    "Global_Moran_I": round(float(mi.I), 4),
                    "Z_sim": round(float(mi.z_sim), 4),
                    "Global_p_2tailed": round(p_global_2t, 5),
                    "LISA_Sig_Raw_p05": int(np.sum(sig_raw)),
                    "LISA_Sig_FDR_q05": int(np.sum(reject_fdr)),
                    "FDR_HH": int(sum(1 for x in fdr_labels if x == "HH")),
                    "FDR_LL": int(sum(1 for x in fdr_labels if x == "LL")),
                    "FDR_HL": int(sum(1 for x in fdr_labels if x == "HL")),
                    "FDR_LH": int(sum(1 for x in fdr_labels if x == "LH")),
                }
            )

    tbl5 = pd.DataFrame(rows)
    for k, v in primary_summary.items():
        print(f"  [KNN-6] {k:24s}: I={v['global_moran_I']:+.4f} (p2t={v['global_p_2t']:.4f}) | LISA raw={v['lisa_raw_sig_n']}, FDR={v['lisa_fdr_sig_n']} (HH={v['lisa_fdr_HH']}, LL={v['lisa_fdr_LL']})")
    return df, tbl5, primary_summary


# =============================================================================
# 7. SPATIAL ECONOMETRICS: VIF < 3.0 PRUNING + OLS vs. UNCONSTRAINED ML-SEM (TABLE 6)
# =============================================================================
def select_low_vif_predictors(df: pd.DataFrame) -> Tuple[List[str], dict]:
    """
    Audit pairwise collinearity between GHSL Building Height and GHSL Population Density,
    then enforce strict VIF < 3.0 across all retained econometric predictors.
    """
    r_ht_pop, p_ht_pop = stats.pearsonr(df["ghsl_bldg_height_m"], df["ghsl_pop_density_sqkm"])
    r_ht_cov, _ = stats.pearsonr(df["ghsl_bldg_height_m"], df["ghsl_built_fraction"])

    # Candidate pool before pruning
    full_candidates = [
        "ghsl_bldg_height_m",
        "ghsl_pop_density_sqkm",
        "ghsl_built_fraction",
        "ndvi",
        "albedo",
        "morph_intersec_density",
        "true_ped_shed_ratio",
        "elevation_m",
    ]

    def calc_vifs(cols: List[str]) -> Dict[str, float]:
        X = df[cols].to_numpy(dtype=float)
        X_z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)
        X_c = sm.add_constant(X_z)
        return {cols[i]: float(variance_inflation_factor(X_c, i + 1)) for i in range(len(cols))}

    vifs_before = calc_vifs(full_candidates)

    # Explicitly drop ghsl_pop_density_sqkm first if collinear with ghsl_bldg_height_m (both GHSL-derived)
    retained = list(full_candidates)
    dropped = []
    if abs(r_ht_pop) >= 0.70 or vifs_before["ghsl_pop_density_sqkm"] >= MAX_ALLOWED_VIF:
        retained.remove("ghsl_pop_density_sqkm")
        dropped.append(
            {
                "variable": "ghsl_pop_density_sqkm",
                "reason": f"Collinear with GHSL building height (r={r_ht_pop:.3f}, VIF_before={vifs_before['ghsl_pop_density_sqkm']:.2f})",
            }
        )

    # Iteratively prune any remaining predictor with VIF >= MAX_ALLOWED_VIF (3.0)
    while True:
        vifs_now = calc_vifs(retained)
        worst_var = max(vifs_now, key=vifs_now.get)
        if vifs_now[worst_var] < MAX_ALLOWED_VIF or len(retained) <= 3:
            break
        retained.remove(worst_var)
        dropped.append({"variable": worst_var, "reason": f"VIF={vifs_now[worst_var]:.2f} >= {MAX_ALLOWED_VIF}"})

    vifs_after = calc_vifs(retained)
    max_vif_after = max(vifs_after.values())
    assert max_vif_after < MAX_ALLOWED_VIF, f"Failed to achieve VIF < {MAX_ALLOWED_VIF} (max={max_vif_after:.2f})"

    audit = {
        "r_ghsl_height_vs_pop": round(float(r_ht_pop), 4),
        "p_ghsl_height_vs_pop": float(p_ht_pop),
        "r_ghsl_height_vs_built_frac": round(float(r_ht_cov), 4),
        "vifs_before_pruning": {k: round(v, 3) for k, v in vifs_before.items()},
        "dropped_predictors": dropped,
        "retained_predictors": retained,
        "vifs_after_pruning": {k: round(v, 3) for k, v in vifs_after.items()},
        "max_vif_after_pruning": round(float(max_vif_after), 3),
    }
    return retained, audit


def fit_unconstrained_ml_sem(
    y: np.ndarray, X_z: np.ndarray, w: libpysal.weights.W, predictor_names: List[str]
) -> dict:
    """
    Fit unconstrained Maximum-Likelihood Spatial Error Model (ML-SEM):
        y = X*beta + u,   u = lambda * W * u + eps,   eps ~ N(0, sigma^2 I)
    Uses spreg.ML_Error when available; otherwise exact concentrated log-likelihood ML
    (Anselin, 1988) over lambda in (-0.99, 0.99) with NO artificial 0.80 cap.
    """
    n, k = X_z.shape
    X_with_const = np.column_stack([np.ones(n), X_z])
    p_total = k + 1

    # OLS baseline
    ols = sm.OLS(y, X_with_const).fit()
    ols_ll = float(ols.llf)
    ols_aic = float(ols.aic)
    ols_r2 = float(ols.rsquared)
    ols_adj_r2 = float(ols.rsquared_adj)
    np.random.seed(RANDOM_SEED)
    ols_resid_mi = Moran(ols.resid, w, permutations=1999)

    W_dense = w.full()[0]
    I_n = np.eye(n)

    if HAS_SPREG:
        sem = spreg.ML_Error(
            y.reshape(-1, 1),
            X_z,
            w=w,
            name_x=predictor_names,
            method="full",
        )
        betas = sem.betas.flatten()  # [const, b1..bk, lam]
        ses = sem.std_err.flatten()
        z_stats = np.array([z[0] for z in sem.z_stat])
        p_vals = np.array([z[1] for z in sem.z_stat])
        lam = float(sem.lam)
        lam_se = float(ses[-1])
        lam_z = float(z_stats[-1])
        lam_p = float(p_vals[-1])
        sem_ll = float(sem.logll)
        sem_aic = float(sem.aic)
        sem_pr2 = float(sem.pr2)
        e_filt = sem.e_filtered.flatten()
        engine = "spreg.ML_Error (full)"
    else:
        # Exact concentrated ML-SEM (Anselin 1988, unconstrained lambda in (-0.99, 0.99))
        eigs = np.linalg.eigvals(W_dense).real
        lam_min = max(-0.99, 1.0 / float(np.min(eigs)) + 1e-4) if np.min(eigs) < 0 else -0.99
        lam_max = min(0.99, 1.0 / float(np.max(eigs)) - 1e-4) if np.max(eigs) > 0 else 0.99

        def neg_conc_ll(lam_val: float) -> float:
            A = I_n - lam_val * W_dense
            sign, logdet = np.linalg.slogdet(A)
            if sign <= 0:
                return 1e12
            Ay = A @ y
            AX = A @ X_with_const
            b_hat, _, _, _ = np.linalg.lstsq(AX, Ay, rcond=None)
            e_hat = Ay - AX @ b_hat
            s2 = float(np.dot(e_hat, e_hat)) / n
            if s2 <= 0:
                return 1e12
            ll = -0.5 * n * (math.log(2.0 * math.pi) + 1.0 + math.log(s2)) + logdet
            return -ll

        res = optimize.minimize_scalar(neg_conc_ll, bounds=(lam_min, lam_max), method="bounded")
        lam = float(res.x)
        A = I_n - lam * W_dense
        Ay = A @ y
        AX = A @ X_with_const
        b_hat, _, _, _ = np.linalg.lstsq(AX, Ay, rcond=None)
        e_filt = Ay - AX @ b_hat
        s2 = float(np.dot(e_filt, e_filt)) / n
        _, logdet = np.linalg.slogdet(A)
        sem_ll = -0.5 * n * (math.log(2.0 * math.pi) + 1.0 + math.log(s2)) + logdet
        # k + 1 betas + sigma^2 + lambda = k + 3 parameters (matches spreg AIC = -2*ll + 2*(k+2) convention)
        sem_aic = -2.0 * sem_ll + 2.0 * (p_total + 1)

        # Exact asymptotic covariance matrix for (beta, sigma^2, lambda)
        cov_beta = s2 * np.linalg.inv(AX.T @ AX)
        se_beta = np.sqrt(np.diag(cov_beta))

        B = W_dense @ np.linalg.inv(A)
        tr_B = float(np.trace(B))
        tr_BB = float(np.trace(B @ B))
        tr_BtB = float(np.trace(B.T @ B))
        info_s2_lam = np.array(
            [
                [n / (2.0 * s2**2), tr_B / s2],
                [tr_B / s2, tr_BB + tr_BtB],
            ]
        )
        cov_s2_lam = np.linalg.inv(info_s2_lam)
        lam_se = float(math.sqrt(max(cov_s2_lam[1, 1], 1e-12)))
        lam_z = lam / lam_se
        lam_p = float(2.0 * (1.0 - stats.norm.cdf(abs(lam_z))))

        betas = np.append(b_hat, lam)
        ses = np.append(se_beta, lam_se)
        z_stats = betas / ses
        p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats)))
        y_pred = X_with_const @ b_hat
        sem_pr2 = float(np.corrcoef(y, y_pred)[0, 1] ** 2)
        engine = "Exact_Concentrated_ML_SEM (scipy)"

    lr_stat = float(max(0.0, 2.0 * (sem_ll - ols_ll)))
    lr_3d = round_half_up(lr_stat, 3)
    daic_spreg = round_half_up(-lr_3d, 2)
    daic_pen = round_half_up(-lr_3d + 2.0, 2)
    lr_p = float(1.0 - stats.chi2.cdf(lr_stat, df=1))
    np.random.seed(RANDOM_SEED)
    sem_resid_mi = Moran(e_filt, w, permutations=1999)

    return {
        "engine": engine,
        "ols_params": ols.params,
        "ols_bse": ols.bse,
        "ols_pvalues": ols.pvalues,
        "ols_r2": ols_r2,
        "ols_adj_r2": ols_adj_r2,
        "ols_ll": ols_ll,
        "ols_aic": ols_aic,
        "ols_resid_moran_I": float(ols_resid_mi.I),
        "ols_resid_moran_p2t": float(min(1.0, 2.0 * ols_resid_mi.p_sim)),
        "sem_betas": betas[:-1],
        "sem_ses": ses[:-1],
        "sem_z": z_stats[:-1],
        "sem_p": p_vals[:-1],
        "sem_lambda": lam,
        "sem_lambda_se": lam_se,
        "sem_lambda_z": lam_z,
        "sem_lambda_p": lam_p,
        "sem_ll": sem_ll,
        "sem_aic": sem_aic,
        "delta_aic_sem_minus_ols": daic_spreg,
        "delta_aic_penalized": daic_pen,
        "sem_pr2": sem_pr2,
        "lr_stat": lr_3d,
        "lr_p": lr_p,
        "sem_resid_moran_I": float(sem_resid_mi.I),
        "sem_resid_moran_p2t": float(min(1.0, 2.0 * sem_resid_mi.p_sim)),
    }


def run_diurnal_spatial_econometrics(
    df: pd.DataFrame, w_dict: Dict[str, libpysal.weights.W]
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("\n[AUDIT 4/5] Running VIF < 3.0 check & Diurnal OLS vs. Unconstrained ML-SEM...")
    predictors, vif_audit = select_low_vif_predictors(df)
    print(f"  GHSL Height vs Pop r = {vif_audit['r_ghsl_height_vs_pop']:.4f}")
    print(f"  Retained predictors (max VIF = {vif_audit['max_vif_after_pruning']:.2f} < 3.0): {predictors}")

    X_raw = df[predictors].to_numpy(dtype=float)
    X_z = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0, ddof=0)

    regimes = [
        ("lst_landsat_morning_c", "Morning_Landsat_30m_1030LT"),
        ("lst_aqua_afternoon_c", "Afternoon_MODIS_1km_1330LT"),
        ("lst_aqua_night_c", "Night_MODIS_1km_0130LT"),
    ]

    rows = []
    econ_summary = {"vif_audit": vif_audit, "models_knn6": {}, "weight_sensitivity": {}, "subset_sensitivity_knn6": {}}

    for y_col, reg_label in regimes:
        y = df[y_col].to_numpy(dtype=float)
        for w_name in ["KNN-6", "KNN-4", "KNN-8"]:
            res = fit_unconstrained_ml_sem(y, X_z, w_dict[w_name], predictors)

            if w_name == "KNN-6":
                econ_summary["models_knn6"][reg_label] = {
                    "engine": res["engine"],
                    "ols_r2": round(res["ols_r2"], 4),
                    "ols_adj_r2": round(res["ols_adj_r2"], 4),
                    "ols_aic": round(res["ols_aic"], 2),
                    "ols_resid_moran_I": round(res["ols_resid_moran_I"], 4),
                    "ols_resid_moran_p2t": round(res["ols_resid_moran_p2t"], 4),
                    "sem_lambda": round(res["sem_lambda"], 4),
                    "sem_lambda_se": round(res["sem_lambda_se"], 4),
                    "sem_lambda_p": float(res["sem_lambda_p"]),
                    "sem_aic": round(res["sem_aic"], 2),
                    "delta_aic": round(res["delta_aic_sem_minus_ols"], 2),
                    "delta_aic_penalized": round(res["delta_aic_penalized"], 2),
                    "lr_stat": round(res["lr_stat"], 3),
                    "lr_p": float(res["lr_p"]),
                    "sem_resid_moran_I": round(res["sem_resid_moran_I"], 4),
                    "sem_resid_moran_p2t": round(res["sem_resid_moran_p2t"], 4),
                    "sem_betas_std": {
                        predictors[i]: {
                            "beta": round(float(res["sem_betas"][i + 1]), 4),
                            "se": round(float(res["sem_ses"][i + 1]), 4),
                            "p": float(float(res["sem_p"][i + 1])),
                        }
                        for i in range(len(predictors))
                    },
                }
                print(
                    f"  [{reg_label} | KNN-6] OLS R2={res['ols_r2']:.3f} (AIC={res['ols_aic']:.1f}, resid I={res['ols_resid_moran_I']:+.3f}) "
                    f"-> SEM lam={res['sem_lambda']:.3f} (p={res['sem_lambda_p']:.2e}, dAIC={res['delta_aic_sem_minus_ols']:+.1f}, dAIC_pen={res['delta_aic_penalized']:+.1f}, resid I={res['sem_resid_moran_I']:+.3f})"
                )

            econ_summary["weight_sensitivity"][f"{reg_label}__{w_name}"] = {
                "sem_lambda": round(res["sem_lambda"], 4),
                "sem_aic": round(res["sem_aic"], 2),
                "delta_aic_penalized": round(res["delta_aic_penalized"], 2),
                "lr_stat": round(res["lr_stat"], 3),
            }

            # Store full coefficient rows for KNN-6 and summary rows for KNN-4/8
            term_names = ["Intercept"] + predictors
            for idx, term in enumerate(term_names):
                rows.append(
                    {
                        "Thermal_Regime": reg_label,
                        "Weight_Matrix": w_name,
                        "Predictor": term,
                        "VIF": vif_audit["vifs_after_pruning"].get(term, np.nan),
                        "OLS_Beta_Std": round(float(res["ols_params"][idx]), 4),
                        "OLS_SE": round(float(res["ols_bse"][idx]), 4),
                        "OLS_p": round(float(res["ols_pvalues"][idx]), 5),
                        "SEM_Beta_Std": round(float(res["sem_betas"][idx]), 4),
                        "SEM_SE": round(float(res["sem_ses"][idx]), 4),
                        "SEM_z": round(float(res["sem_z"][idx]), 4),
                        "SEM_p": round(float(res["sem_p"][idx]), 5),
                        "SEM_Lambda": round(res["sem_lambda"], 4),
                        "SEM_Lambda_p": round(res["sem_lambda_p"], 6),
                        "OLS_R2": round(res["ols_r2"], 4),
                        "OLS_AIC": round(res["ols_aic"], 2),
                        "SEM_AIC": round(res["sem_aic"], 2),
                        "Delta_AIC": round(res["delta_aic_sem_minus_ols"], 2),
                        "Delta_AIC_Penalized": round(res["delta_aic_penalized"], 2),
                        "LR_Chi2": round(res["lr_stat"], 3),
                        "LR_p": round(res["lr_p"], 6),
                        "OLS_Resid_MoranI": round(res["ols_resid_moran_I"], 4),
                        "SEM_Resid_MoranI": round(res["sem_resid_moran_I"], 4),
                    }
                )

    # ---- Subset Sensitivity Audit (M1): N=83 vs N=80 (No Airports) vs N=79 (No Airports, No KAFD) ----
    print("\n  [SUBSET SENSITIVITY] Auditing ML-SEM across N=83, N=80 (no airports), and N=79 (no airports, no KAFD)...")
    subset_defs = [
        ("N83_All_Stations", df.copy()),
        ("N80_No_Airport_Enclaves", df[~df["station_id"].isin(AIRPORT_IDS)].copy().reset_index(drop=True)),
        ("N79_No_Airports_No_KAFD", df[~df["station_id"].isin(AIRPORT_IDS + ["RUH_53"])].copy().reset_index(drop=True)),
    ]
    sub_rows = []
    for sub_tag, sub_df in subset_defs:
        coords_sub = sub_df[["x_utm", "y_utm"]].to_numpy(dtype=float)
        w_sub = libpysal.weights.KNN.from_array(coords_sub, k=6)
        w_sub.transform = "r"
        Xs_raw = sub_df[predictors].to_numpy(dtype=float)
        Xs_z = (Xs_raw - Xs_raw.mean(axis=0)) / Xs_raw.std(axis=0, ddof=0)
        Xs_c = sm.add_constant(Xs_z)
        sub_vifs = {predictors[i]: round(float(variance_inflation_factor(Xs_c, i + 1)), 3) for i in range(len(predictors))}
        max_sub_vif = max(sub_vifs.values())
        econ_summary["subset_sensitivity_knn6"][sub_tag] = {"n": len(sub_df), "max_vif": max_sub_vif, "regimes": {}}

        for y_col, reg_label in regimes:
            ys = sub_df[y_col].to_numpy(dtype=float)
            res_s = fit_unconstrained_ml_sem(ys, Xs_z, w_sub, predictors)
            econ_summary["subset_sensitivity_knn6"][sub_tag]["regimes"][reg_label] = {
                "ols_r2": round(res_s["ols_r2"], 4),
                "sem_lambda": round(res_s["sem_lambda"], 4),
                "sem_lambda_p": float(res_s["sem_lambda_p"]),
                "delta_aic_spreg": round(res_s["delta_aic_sem_minus_ols"], 2),
                "delta_aic_penalized": round(res_s["delta_aic_penalized"], 2),
                "lr_stat": round(res_s["lr_stat"], 3),
                "lr_p": float(res_s["lr_p"]),
                "sem_resid_moran_I": round(res_s["sem_resid_moran_I"], 4),
                "sem_resid_moran_p2t": round(res_s["sem_resid_moran_p2t"], 4),
                "sem_betas_std": {
                    predictors[i]: {
                        "beta": round(float(res_s["sem_betas"][i + 1]), 4),
                        "se": round(float(res_s["sem_ses"][i + 1]), 4),
                        "p": round(float(res_s["sem_p"][i + 1]), 5),
                    }
                    for i in range(len(predictors))
                },
            }
            term_names = ["Intercept"] + predictors
            for idx, term in enumerate(term_names):
                sub_rows.append(
                    {
                        "Sample_Subset": sub_tag,
                        "N": len(sub_df),
                        "Thermal_Regime": reg_label,
                        "Predictor": term,
                        "Subset_VIF": sub_vifs.get(term, np.nan),
                        "SEM_Beta_Std": round(float(res_s["sem_betas"][idx]), 4),
                        "SEM_SE": round(float(res_s["sem_ses"][idx]), 4),
                        "SEM_z": round(float(res_s["sem_z"][idx]), 4),
                        "SEM_p": round(float(res_s["sem_p"][idx]), 5),
                        "SEM_Lambda": round(res_s["sem_lambda"], 4),
                        "SEM_Lambda_p": round(res_s["sem_lambda_p"], 6),
                        "OLS_R2": round(res_s["ols_r2"], 4),
                        "Delta_AIC_spreg": round(res_s["delta_aic_sem_minus_ols"], 2),
                        "Delta_AIC_Penalized": round(res_s["delta_aic_penalized"], 2),
                        "LR_Chi2": round(res_s["lr_stat"], 3),
                        "LR_p": round(res_s["lr_p"], 6),
                        "SEM_Resid_MoranI": round(res_s["sem_resid_moran_I"], 4),
                        "SEM_Resid_Moran_p2t": round(res_s["sem_resid_moran_p2t"], 4),
                    }
                )

    return pd.DataFrame(rows), pd.DataFrame(sub_rows), econ_summary


# =============================================================================
# 8. COMPLETE PER-COLUMN DATA DICTIONARY (ZERO DUPLICATE PLACEHOLDERS!)
# =============================================================================
def build_complete_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    meta_map = {
        "station_id": ("Identifier", "Code (RUH_01-RUH_83)", "RCRC / OSM v3", "Unique deterministic station complex identifier."),
        "station_name": ("Identifier", "Text", "RCRC Official Roster", "Official English name of the operational Riyadh Metro station complex."),
        "lines_served": ("Identifier", "Semicolon-delimited", "RCRC Official Roster", "Operational Riyadh Metro lines intersecting the station complex (L1-L6)."),
        "lon": ("Geometry", "Decimal degrees (WGS84)", "OSM / RCRC Verified", "Station complex longitude in EPSG:4326."),
        "lat": ("Geometry", "Decimal degrees (WGS84)", "OSM / RCRC Verified", "Station complex latitude in EPSG:4326."),
        "x_utm": ("Geometry", "Meters (EPSG:32638)", "Projected UTM 38N", "Station Easting in WGS84 / UTM Zone 38N."),
        "y_utm": ("Geometry", "Meters (EPSG:32638)", "Projected UTM 38N", "Station Northing in WGS84 / UTM Zone 38N."),
        "exclusive_area_sqkm": ("Geometry", "km^2", "OSM Network Voronoi v3", "Exclusive non-overlapping 800 m network Voronoi catchment area (0% pairwise overlap, <=800 m cap)."),
        "indep_800m_area_sqkm": ("Geometry", "km^2", "OSM Walkshed v3", "Independent 800 m pedestrian walkshed area prior to Voronoi partitioning."),
        "max_radial_extent_m": ("Geometry Audit", "Meters", "Script 01 Audit", "Maximum Euclidean distance from station coordinate to catchment boundary (strictly <=800.0 m)."),
        "station_to_poly_dist_m": ("Geometry Audit", "Meters", "Script 01 Audit", "Distance from station point to catchment polygon (strictly 0.0 m for all 83 stations)."),
        "raw_osm_snap_dist_m": ("Geometry Audit", "Meters", "Script 01 Audit", "Euclidean distance from station entrance to nearest OSM pedestrian node prior to multi-component stitching."),
        "connected_components_n": ("Geometry Audit", "Count", "Script 01 Audit", "Number of distinct pedestrian network components linked within 180 m of station entrance."),
        "access_connectors_n": ("Geometry Audit", "Count", "Script 01 Audit", "Total pedestrian entrance connectors injected from station coordinate to walkable network."),
        "node_lines_count": ("Node", "Count (1-3)", "RCRC Official Roster", "Number of intersecting metro lines served by the station complex."),
        "node_rail_closeness": ("Node", "km^-1", "6-Line Rail Graph", "Distance-weighted closeness centrality across the 83-node Riyadh Metro rail graph."),
        "node_feeder_bus_count": ("Node", "Count", "OSM Bus Stops", "Count of non-rail feeder bus stops strictly within the exclusive Voronoi catchment."),
        "true_ped_shed_ratio": ("Node", "Ratio (0-1)", "OSM Walkshed v3", "Independent 800 m walkable area divided by theoretical 800 m circle area (2.0106 km^2)."),
        "poi_count_raw": ("Place", "Count", "OSM Classified POIs", "Raw count of functional POIs across 6 urban activity categories inside exclusive catchment."),
        "place_poi_density": ("Place", "POIs / km^2", "OSM / Voronoi v3", "Functional POI count divided by exclusive catchment area."),
        "place_landuse_entropy_raw": ("Place", "Index (0-1)", "OSM Classified POIs", "Normalized 6-class Shannon entropy: -sum(p_i * ln(p_i)) / ln(6)."),
        "low_poi_flag_lt5": ("Data Quality Flag", "Binary (0/1)", "Script 01 Audit", "Indicator equal to 1 if station catchment contains fewer than 5 OSM POIs."),
        "morph_intersec_density_raw": ("Morphology Audit", "Intersections / km^2", "OSM Unconsolidated", "Raw unconsolidated pedestrian node (deg>=3) density prior to 15 m intersection merging."),
        "morph_intersec_density": ("Morphology", "Intersections / km^2", "OSM 15m Consolidated", "Topologically consolidated (15 m tolerance, Boeing 2017) street intersection density."),
        "morph_link_node_ratio": ("Morphology", "Ratio", "OSM 15m Consolidated", "Ratio of consolidated walkable street links to consolidated nodes within catchment."),
        "morph_avg_block_len": ("Morphology", "Meters", "OSM 15m Consolidated", "Mean street segment length between consolidated intersections (inverted in TOD index)."),
        "morph_ped_infra_share": ("Morphology", "Fraction (0-1)", "OSM Walk Network", "Share of catchment walkable network length tagged as dedicated footway/pedestrian/sidewalk."),
        "osm_nodes_in_catchment": ("Morphology Audit", "Count", "OSM Walk Network", "Raw OSM pedestrian nodes strictly inside exclusive catchment."),
        "osm_edges_in_catchment": ("Morphology Audit", "Count", "OSM Walk Network", "Raw OSM walkable edges intersecting exclusive catchment."),
        "consolidated_nodes_15m": ("Morphology Audit", "Count", "OSM 15m Consolidated", "Number of topologically merged (15 m) network nodes inside catchment."),
        "consolidated_intersections_15m": ("Morphology Audit", "Count", "OSM 15m Consolidated", "Number of topologically merged (15 m) intersections (degree >=3) inside catchment."),
        "metro_poi_total_audit": ("Audit", "Count", "OSM Riyadh Extent", "Total classified functional POIs extracted across full Riyadh Metro hull."),
        "catchment_poi_total_audit": ("Audit", "Count", "OSM Voronoi Join", "Total classified functional POIs falling inside the 83 exclusive station catchments."),
        "elevation_m": ("Topography", "Meters ASL", "NASA NASADEM 30m", "Mean catchment ground elevation above sea level (30 m)."),
        "ghsl_pop_density_sqkm": ("Place", "Persons / km^2", "GHSL P2023A 100m", "Residential population density from GHS_POP 2020 divided by exact pixel area in km^2."),
        "ghsl_built_fraction": ("Place", "Fraction (0-1)", "GHSL P2023A 100m", "Built-up surface coverage fraction from GHS_BUILT_S 2020 divided by exact pixel area in m^2."),
        "ghsl_bldg_height_m": ("Morphology / 3D", "Meters", "GHSL P2023A 100m", "Mean net building height across catchment from GHS_BUILT_H 2018."),
        "ghsl_bldg_height_built_only_m": ("Morphology / 3D", "Meters", "GHSL P2023A 100m", "Conditional mean building height evaluated strictly over built cells (GHS_BUILT_S > 0)."),
        "lst_landsat_morning_c": ("Microclimate", "degC", "Landsat 8/9 C2 L2 30m", "Summer (JJA 2023-2025) cloud-masked median morning (~10:30 LT) land surface temperature."),
        "landsat_valid_obs": ("Remote Sensing QA", "Count", "Landsat 8/9 C2 L2", "Mean number of valid cloud-free Landsat 8/9 JJA observations per pixel in catchment."),
        "ndvi": ("Microclimate", "Index (-1 to 1)", "Landsat 8/9 C2 L2 30m", "Summer (JJA 2023-2025) median Normalized Difference Vegetation Index."),
        "ndbi": ("Microclimate", "Index (-1 to 1)", "Landsat 8/9 C2 L2 30m", "Summer (JJA 2023-2025) median Normalized Difference Built-up Index."),
        "albedo": ("Microclimate", "Fraction (0-1)", "Landsat 8/9 Liang (2001)", "Summer (JJA 2023-2025) median broadband shortwave surface albedo (Liang 2001)."),
        "lst_aqua_afternoon_c": ("Microclimate", "degC", "MODIS MYD11A2 1km Native", "Summer (JJA 2023-2025) temporal mean of QC-filtered native 1 km afternoon (~13:30 LT) 8-day LST composites without resampling."),
        "lst_aqua_night_c": ("Microclimate", "degC", "MODIS MYD11A2 1km Native", "Summer (JJA 2023-2025) temporal mean of QC-filtered native 1 km nocturnal (~01:30 LT) 8-day LST composites without resampling."),
        "lst_diurnal_range_c": ("Microclimate", "degC", "MODIS MYD11A2 1km Native", "Diurnal surface temperature range: Afternoon LST minus Night LST."),
        "modis_day_valid_obs": ("Remote Sensing QA", "Count", "MODIS MYD11A2 v061", "Mean valid QC-passing daytime 8-day MODIS composites (JJA 2023-2025)."),
        "modis_night_valid_obs": ("Remote Sensing QA", "Count", "MODIS MYD11A2 v061", "Mean valid QC-passing nocturnal 8-day MODIS composites (JJA 2023-2025)."),
        "modis_centroid_fallback_flag": ("Remote Sensing QA", "Binary (0/1)", "Script 02 GEE", "Flag = 1 if catchment area was smaller than 1 km MODIS pixel grid and centroid native pixel was sampled."),
        "ref_desert_morning_c": ("Desert Baseline", "degC", "15-25 km Desert Ring", "Mean morning Landsat LST (100 m reduction) of elevation-matched (557-698 m ASL), bare-soil (WorldCover 60, GHS_BUILT_S=0, NDVI<0.12) desert reference annulus."),
        "ref_desert_afternoon_c": ("Desert Baseline", "degC", "15-25 km Desert Ring", "Mean afternoon MODIS LST (native 1 km) of elevation-matched (557-698 m ASL), barren (MCD12Q1=16, GHS_BUILT_S=0, NDVI<0.12) desert reference annulus."),
        "ref_desert_night_c": ("Desert Baseline", "degC", "15-25 km Desert Ring", "Mean nocturnal MODIS LST (native 1 km) of elevation-matched (557-698 m ASL), barren (MCD12Q1=16, GHS_BUILT_S=0, NDVI<0.12) desert reference annulus."),
        "suhi_morning_c": ("Microclimate", "degC (Delta)", "Station - Desert Ref", "Morning Surface Urban Heat Island intensity (Landsat 30 m, negative indicates cool island)."),
        "suhi_afternoon_c": ("Microclimate", "degC (Delta)", "Station - Desert Ref", "Afternoon Surface Urban Heat Island intensity (MODIS 1 km)."),
        "suhi_night_c": ("Microclimate", "degC (Delta)", "Station - Desert Ref", "Nocturnal Surface Urban Heat Island intensity (MODIS 1 km, positive indicates nighttime heat retention)."),
        "lst_morning_inner_0_400m_c": ("Radial Physics", "degC", "Landsat 30m Inner Ring", "Mean morning Landsat LST within 0-400 m exclusive core ring."),
        "lst_morning_outer_400_800m_c": ("Radial Physics", "degC", "Landsat 30m Outer Ring", "Mean morning Landsat LST within 400-800 m exclusive peripheral ring (NaN if network <400 m)."),
        "clim_lst_core_grad_c": ("Radial Physics", "degC (Delta)", "Inner - Outer Ring", "Core-to-periphery morning LST gradient (0-400m minus 400-800m; N=81 valid pairs)."),
        "ndvi_inner_0_400m": ("Radial Physics", "Index (-1 to 1)", "Landsat 30m Inner Ring", "Mean summer NDVI within 0-400 m exclusive core ring."),
        "ndvi_outer_400_800m": ("Radial Physics", "Index (-1 to 1)", "Landsat 30m Outer Ring", "Mean summer NDVI within 400-800 m exclusive peripheral ring."),
        "clim_ndvi_core_grad": ("Radial Physics", "Delta NDVI", "Inner - Outer Ring", "Core-to-periphery NDVI gradient (0-400m minus 400-800m)."),
        "score_node": ("Composite Sub-Index", "Score (0-1)", "CRITIC Node Sub-Score", "Normalized CRITIC-weighted Node sub-dimension score (4 indicators)."),
        "score_place": ("Composite Sub-Index", "Score (0-1)", "CRITIC Place Sub-Score", "Normalized CRITIC-weighted Place sub-dimension score (4 indicators)."),
        "score_morphology": ("Composite Sub-Index", "Score (0-1)", "CRITIC Morph Sub-Score", "Normalized CRITIC-weighted Morphology sub-dimension score (4 indicators)."),
        "score_microclimate": ("Composite Sub-Index", "Score (0-1)", "CRITIC Climate Sub-Score", "Normalized CRITIC-weighted Microclimate suitability sub-score (4 indicators, external to NPM)."),
        "NPM_Readiness": ("Primary Index", "Score (0-1)", "CRITIC 12-Ind Structural", "Thermally independent structural TOD readiness index across Node, Place, and Morphology (12 non-thermal indicators)."),
        "NPM_EqualWeight": ("Sensitivity Index", "Score (0-1)", "Equal-Weight 12-Ind", "Equal-weighted thermally independent structural NPM readiness index for weighting convergence audit."),
        "NPM_Rank": ("Primary Index", "Rank (1-83)", "Descending NPM_Readiness", "Station rank by thermally independent structural NPM_Readiness (1 = highest readiness)."),
        "ATOPI_Descriptive": ("Descriptive Index", "Score (0-1)", "CRITIC 16-Ind (4D)", "Descriptive 4-dimension Arid TOD Performance Index (not used as a predictor of LST to avoid definitional tautology)."),
        "ATOPI_EqualWeight": ("Sensitivity Index", "Score (0-1)", "Equal-Weight 16-Ind", "Equal-weighted 4-dimension descriptive ATOPI score."),
        "ATOPI_Rank": ("Descriptive Index", "Rank (1-83)", "Descending ATOPI_Descriptive", "Station rank by descriptive 4D ATOPI composite (1 = highest)."),
        "thermal_stress_index": ("External Outcome", "Score (0-1)", "Equal-Weight Diurnal Heat", "External diurnal heat exposure index combining Morning/Afternoon/Night LST (+) and NDVI (-)."),
        "policy_quadrant": ("Primary Typology", "Category (4 classes)", "Median Split (NPM x Heat)", "Seed-invariant 2x2 operational policy quadrant crossing structural NPM_Readiness vs thermal_stress_index."),
        "is_airport_enclave": ("Sensitivity Flag", "Binary (0/1)", "RUH_06/07/08 Flag", "Indicator equal to 1 for the 3 King Khalid International Airport terminal stations."),
        "kmeans_all83_cluster": ("Secondary Typology", "Cluster ID", "K-Means (n_init=100, N=83)", "Unsupervised K-means cluster assignment on all 83 stations (ordered by descending NPM_Readiness)."),
        "kmeans_urban80_plus_airport": ("Secondary Typology", "Cluster ID", "K-Means (N=80 + Enclave)", "Unsupervised K-means on 80 urban stations with 3 airport stations explicitly isolated as Airport_Enclave."),
    }

    records = []
    for col in df.columns:
        if col in meta_map:
            domain, unit, src, desc = meta_map[col]
        elif col.startswith("lisa_"):
            parts = col.split("_")
            metric_suffix = parts[-1]
            var_base = "_".join(parts[1:-1])
            domain = "Spatial Autocorrelation (KNN-6)"
            src = "PySAL esda.Moran_Local (9999 perm)"
            if metric_suffix == "I":
                unit, desc = "Local Moran's I", f"Local Moran's I statistic for {var_base} under row-standardized KNN-6 weights."
            elif metric_suffix == "p2t":
                unit, desc = "p-value (floor 0.0002)", f"Two-tailed conditional permutation pseudo-p for {var_base} (9,999 permutations)."
            elif metric_suffix == "qFDR":
                unit, desc = "q-value (BH-FDR)", f"Benjamini-Hochberg FDR-adjusted q-value for {var_base} LISA."
            elif metric_suffix == "raw":
                unit, desc = "Category (HH/LL/HL/LH/NS)", f"Unadjusted (p<0.05) LISA cluster classification for {var_base}."
            else:
                unit, desc = "Category (HH/LL/HL/LH/NS)", f"BH-FDR adjusted (q<0.05) LISA cluster classification for {var_base}."
        else:
            domain, unit, src, desc = ("Derived", "Numeric", "Script 03 Pipeline", f"Computed analytical column: {col}")

        records.append(
            {
                "Column_Name": col,
                "Domain": domain,
                "Unit_or_Scale": unit,
                "Data_Source": src,
                "Definition_and_Formula": desc,
                "Non_Null_Count": int(df[col].notna().sum()),
                "Dtype": str(df[col].dtype),
            }
        )

    dd = pd.DataFrame(records)
    # Assert zero duplicate placeholder descriptions
    assert dd["Definition_and_Formula"].nunique() == len(dd), "Duplicate definitions found in data dictionary!"
    return dd


# =============================================================================
# 9. MAIN PIPELINE EXECUTION
# =============================================================================
def main() -> None:
    print("=" * 80)
    print("RIYADH METRO v3 PIPELINE -- SCRIPT 03: CRITIC, TYPOLOGY, LISA-FDR & ML-SEM")
    print("=" * 80)

    df, rings, vor = load_and_merge_v3_datasets()
    physics_audit = run_data_integrity_and_physics_audit(df)

    # ---- Step 1: Dimension sub-scores & Thermally Independent NPM vs. Descriptive ATOPI ----
    tbl2_npm, npm_score, npm_eq, npm_meta = compute_critic_weights(df, NPM_INDICATORS, "NPM_Readiness_12Ind")
    tbl2_atopi, atopi_score, atopi_eq, atopi_meta = compute_critic_weights(df, ALL_ATOPI_INDICATORS, "ATOPI_Descriptive_16Ind")

    # Compute individual dimension sub-scores (0-1 scaled CRITIC within each dimension)
    Z_all = minmax_normalize(df, ALL_ATOPI_INDICATORS)
    for dim, col_out in [
        ("Node", "score_node"),
        ("Place", "score_place"),
        ("Morphology", "score_morphology"),
        ("Microclimate", "score_microclimate"),
    ]:
        sub_spec = [s for s in ALL_ATOPI_INDICATORS if s[1] == dim]
        sub_cols = [s[0] for s in sub_spec]
        sub_w = tbl2_atopi.set_index("Indicator").loc[sub_cols, "CRITIC_Weight"].to_numpy()
        sub_w = sub_w / sub_w.sum()
        df[col_out] = np.round(Z_all[sub_cols].to_numpy() @ sub_w, 5)

    df["NPM_Readiness"] = np.round(npm_score, 5)
    df["NPM_EqualWeight"] = np.round(npm_eq, 5)
    df["NPM_Rank"] = df["NPM_Readiness"].rank(ascending=False, method="min").astype(int)

    df["ATOPI_Descriptive"] = np.round(atopi_score, 5)
    df["ATOPI_EqualWeight"] = np.round(atopi_eq, 5)
    df["ATOPI_Rank"] = df["ATOPI_Descriptive"].rank(ascending=False, method="min").astype(int)

    # Non-circularity verification: Structural NPM_Readiness vs External Thermal variables
    non_circ = {}
    for t_var in ["lst_landsat_morning_c", "lst_aqua_afternoon_c", "lst_aqua_night_c", "ndvi", "albedo"]:
        rho, p = stats.spearmanr(df["NPM_Readiness"], df[t_var])
        non_circ[f"NPM_vs_{t_var}"] = {"spearman_rho": round(float(rho), 4), "p": float(p)}
    print("\n[NON-CIRCULARITY CHECK] Structural NPM_Readiness (3D) vs External Thermal Variables:")
    for k, v in non_circ.items():
        print(f"  {k:32s}: rho = {v['spearman_rho']:+.4f} (p = {v['p']:.4f})")

    # ---- Step 2: Weighting Sensitivity (Table 3) ----
    tbl3_npm, sens_npm = run_weighting_sensitivity(df, NPM_INDICATORS, npm_score, "NPM_Readiness_12Ind")
    tbl3_atopi, sens_atopi = run_weighting_sensitivity(df, ALL_ATOPI_INDICATORS, atopi_score, "ATOPI_Descriptive_16Ind")
    tbl3 = pd.concat([tbl3_npm, tbl3_atopi], ignore_index=True)

    # ---- Step 3: Policy Quadrant & K-Means Audit (Table 4) ----
    df, tbl4, typology_audit = run_typology_and_clustering_audit(df)

    # ---- Step 4: Spatial Autocorrelation (Table 5) ----
    w_dict = build_spatial_weights(df)
    df, tbl5, lisa_audit = run_spatial_autocorrelation(df, w_dict)

    # ---- Step 5: Diurnal Spatial Econometrics & Subset Sensitivity (Tables 6 & 7) ----
    tbl6, tbl7_sub, econ_audit = run_diurnal_spatial_econometrics(df, w_dict)

    # ---- Step 6: Table 1 (Descriptive Stats) & Table 8 (Top 10 / Bottom 10 Stations) ----
    desc_cols = [c for c, _, _, _ in ALL_ATOPI_INDICATORS] + [
        "lst_aqua_afternoon_c", "lst_diurnal_range_c", "suhi_morning_c",
        "suhi_afternoon_c", "suhi_night_c", "clim_lst_core_grad_c",
        "ghsl_bldg_height_m", "elevation_m", "NPM_Readiness", "ATOPI_Descriptive", "thermal_stress_index",
    ]
    t1_rows = []
    for c in desc_cols:
        s = df[c].dropna()
        t1_rows.append(
            {
                "Variable": c,
                "N": int(len(s)),
                "Mean": round(float(s.mean()), 4),
                "SD": round(float(s.std(ddof=1)), 4),
                "Min": round(float(s.min()), 4),
                "P25": round(float(s.quantile(0.25)), 4),
                "Median": round(float(s.median()), 4),
                "P75": round(float(s.quantile(0.75)), 4),
                "Max": round(float(s.max()), 4),
            }
        )
    tbl1 = pd.DataFrame(t1_rows)
    tbl2 = pd.concat([tbl2_npm, tbl2_atopi], ignore_index=True)

    t8_cols = [
        "NPM_Rank", "ATOPI_Rank", "station_id", "station_name", "lines_served",
        "NPM_Readiness", "ATOPI_Descriptive", "thermal_stress_index",
        "score_node", "score_place", "score_morphology", "score_microclimate",
        "lst_landsat_morning_c", "lst_aqua_night_c", "ndvi", "policy_quadrant",
    ]
    top10 = df.nsmallest(10, "NPM_Rank")[t8_cols].assign(Tier="Top_10_NPM")
    bot10 = df.nlargest(10, "NPM_Rank").sort_values("NPM_Rank")[t8_cols].assign(Tier="Bottom_10_NPM")
    tbl8 = pd.concat([top10, bot10], ignore_index=True)

    # KAFD face-validity check
    kafd = df[df["station_id"] == "RUH_53"].iloc[0]
    print(f"\n[FACE VALIDITY] KAFD (RUH_53): NPM_Rank=#{int(kafd['NPM_Rank'])}/83 (score={kafd['NPM_Readiness']:.4f}) | ATOPI_Rank=#{int(kafd['ATOPI_Rank'])}/83 | Quadrant={kafd['policy_quadrant']}")

    # ---- Step 7: Complete Data Dictionary & Verified JSON Single Source of Truth ----
    print("\n[AUDIT 5/5] Exporting all 8 tables, Excel workbook, Data Dictionary & Verified JSON...")
    dd_df = build_complete_data_dictionary(df)

    # Save master CSV + GeoJSON (enriched for Script 04 mapping)
    master_csv = OUT_DIR / "riyadh_tod_83_replication_v3.csv"
    df.to_csv(master_csv, index=False, encoding="utf-8-sig")
    vor_enriched = vor[["station_id", "geometry"]].merge(df, on="station_id", how="inner")
    vor_enriched.to_file(OUT_DIR / "riyadh_tod_83_enriched_utm38n_v3.geojson", driver="GeoJSON")

    # Save all 8 tables as individual CSVs (Table 7 = Subset SEM Sensitivity; Table 8 = Top 10 / Bottom 10)
    tables = {
        "Table_1_Descriptive_Stats_v3": tbl1,
        "Table_2_CRITIC_Weights_and_Variance_Shares_v3": tbl2,
        "Table_3_Weighting_Sensitivity_Dirichlet_LOO_v3": tbl3,
        "Table_4_Typology_Quadrant_and_Cluster_Audit_v3": tbl4,
        "Table_5_Global_Moran_and_LISA_FDR_Sensitivity_v3": tbl5,
        "Table_6_Diurnal_OLS_vs_ML_SEM_v3": tbl6,
        "Table_7_Subset_SEM_Sensitivity_N83_N80_N79_v3": tbl7_sub,
        "Table_8_Top10_Bottom10_Stations_v3": tbl8,
    }
    for name, tdf in tables.items():
        tdf.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")

    dd_df.to_csv(OUT_DIR / "data_dictionary_v3.csv", index=False, encoding="utf-8-sig")

    # Consolidated Excel Workbook
    xlsx_path = OUT_DIR / "Riyadh_Metro_TOD_All_Tables_v3.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        tbl1.to_excel(writer, sheet_name="T1_Descriptive", index=False)
        tbl2.to_excel(writer, sheet_name="T2_CRITIC_Weights", index=False)
        tbl3.to_excel(writer, sheet_name="T3_Sensitivity", index=False)
        tbl4.to_excel(writer, sheet_name="T4_Typology", index=False)
        tbl5.to_excel(writer, sheet_name="T5_Moran_LISA_FDR", index=False)
        tbl6.to_excel(writer, sheet_name="T6_Diurnal_SEM", index=False)
        tbl7_sub.to_excel(writer, sheet_name="T7_Subset_SEM_N80_N79", index=False)
        tbl8.to_excel(writer, sheet_name="T8_Top_Bottom_10", index=False)
        dd_df.to_excel(writer, sheet_name="Data_Dictionary", index=False)
        df.to_excel(writer, sheet_name="Master_83_Stations", index=False)

    # Elevation > 698m audit (M4) & KAFD LOO rank audit (M3)
    elev_gt_698 = (
        df[df["elevation_m"] > 698.0][["station_id", "station_name", "lines_served", "elevation_m"]]
        .sort_values("elevation_m", ascending=False)
        .assign(elevation_m=lambda d: d["elevation_m"].round(2))
        .to_dict(orient="records")
    )
    Z_npm_mat = minmax_normalize(df, NPM_INDICATORS).to_numpy(dtype=float)
    kafd_idx = int(df.index[df["station_id"] == "RUH_53"][0])
    kafd_loo = {}
    for drop_i, (col_n, _, _, _) in enumerate(NPM_INDICATORS):
        keep_i = [j for j in range(len(NPM_INDICATORS)) if j != drop_i]
        Zs = Z_npm_mat[:, keep_i]
        cj_s = np.std(Zs, axis=0, ddof=1) * np.sum(1.0 - np.corrcoef(Zs, rowvar=False), axis=1)
        ws_s = cj_s / np.sum(cj_s)
        sc_s = Zs @ ws_s
        rk_s = int(pd.Series(sc_s).rank(ascending=False, method="min").iloc[kafd_idx])
        kafd_loo[col_n] = {"rank": rk_s, "score": round(float(sc_s[kafd_idx]), 4)}

    # Single-Source-of-Truth Verified Numbers JSON
    verified_json = {
        "sample_size": 83,
        "valid_radial_ring_pairs": int(df["clim_lst_core_grad_c"].notna().sum()),
        "elevation_stations_above_698m_desert_cap": elev_gt_698,
        "physics_and_integrity_audit": physics_audit,
        "critic_npm_meta": npm_meta,
        "critic_atopi_meta": atopi_meta,
        "non_circularity_correlations": non_circ,
        "sensitivity_npm": sens_npm,
        "sensitivity_atopi": sens_atopi,
        "typology_audit": typology_audit,
        "spatial_autocorrelation_knn6": lisa_audit,
        "econometrics_audit": econ_audit,
        "benchmark_stations": {
            "KAFD_RUH_53": {
                "NPM_Rank": int(kafd["NPM_Rank"]),
                "NPM_EqualWeight_Rank": int(df["NPM_EqualWeight"].rank(ascending=False, method="min").iloc[kafd_idx]),
                "NPM_Readiness": float(kafd["NPM_Readiness"]),
                "ATOPI_Rank": int(kafd["ATOPI_Rank"]),
                "ATOPI_Descriptive": float(kafd["ATOPI_Descriptive"]),
                "exclusive_area_sqkm": float(kafd["exclusive_area_sqkm"]),
                "true_ped_shed_ratio": float(kafd["true_ped_shed_ratio"]),
                "morph_intersec_density": float(kafd["morph_intersec_density"]),
                "morph_ped_infra_share": float(kafd["morph_ped_infra_share"]),
                "albedo": float(kafd["albedo"]),
                "lst_landsat_morning_c": float(kafd["lst_landsat_morning_c"]),
                "policy_quadrant": str(kafd["policy_quadrant"]),
                "loo_rank_when_dropped": kafd_loo,
            },
            "Top_3_NPM": df.nsmallest(3, "NPM_Rank")[["station_id", "station_name", "NPM_Readiness", "NPM_Rank"]].to_dict(orient="records"),
            "Bottom_3_NPM": df.nlargest(3, "NPM_Rank")[["station_id", "station_name", "NPM_Readiness", "NPM_Rank"]].to_dict(orient="records"),
        },
    }
    json_path = OUT_DIR / "manuscript_verified_numbers_v3.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(verified_json, f, indent=2)

    print("\n[SUCCESS] Script 03 completed. All 8 tables, workbook, dictionary & JSON saved in:", OUT_DIR)


if __name__ == "__main__":
    main()
