# Riyadh Metro Arid TOD Readiness & Diurnal Thermal Exposure — Replication Archive (N = 83)

**Target Journal:** *Sustainable Cities and Society* (Elsevier)  
**Anonymized Peer-Review Repository:** https://anonymous.4open.science/r/Riyadh-Metro-TOD-v3-8BCC/  
**Operational Network Baseline:** 31 May 2026 (following the RCRC staged six-line public launch in December 2024–January 2025 and subsequent staged station openings through Western Station [RUH_83] on 15 May 2026; `N = 83` operational public complexes; distinct from the JJA 2023–2025 summer satellite thermal observation epoch)  
**Coordinate Reference Systems:** `EPSG:32638` (WGS 84 / UTM Zone 38N, metric analysis) & `EPSG:4326` (WGS 84, GEE asset ingestion)  
**Deterministic Random Seed:** `42` (10,000 Dirichlet draws; 200 bootstrap resamples; 9,999 LISA permutations)

---

## 1. Verified Software Environment

| Component | Verified Version | Purpose |
| :--- | :--- | :--- |
| **OS** | Windows 11 Pro (64-bit) | Execution host |
| **Python** | `3.13.13` (Conda environment) | Primary runtime |
| **numpy / scipy** | `2.3.5` / `1.16.3` | Matrix algebra, non-parametric tests, optimization |
| **pandas / openpyxl** | `3.0.0` / `3.1.5` | Tabular synthesis & multi-sheet Excel export |
| **geopandas / networkx** | `1.2.0` / `3.6` | Vector Voronoi topology, 15 m node consolidation, rail MST |
| **scikit-learn** | `1.9.1` | Multi-seed & bootstrap K-means / ARI / Silhouette audits |
| **statsmodels** | `0.14.6` | VIF pruning (`< 3.0`), OLS baseline, Benjamini–Hochberg FDR |
| **libpysal / esda / spreg** | `4.15.1` / `2.10.0` / `1.9.2` | Spatial weights (`KNN-4/6/8`, `IDW-3500m`), LISA, `ML_Error` |
| **matplotlib / python-docx** | `3.10.8` / `1.2.0` | `6.6-in` 300 DPI PNG + TrueType (`pdf.fonttype=42`) PDF figures |
| **Google Earth Engine** | Cloud API (`<YOUR_GEE_PROJECT>`) | Native-projection GHSL P2023A, Landsat 8/9 C2 L2, MODIS MYD11A2 |

---

## 2. Exact Pipeline Execution Order

1. **`01_osm_network_voronoi_pipeline.py`** — Builds the multi-component walkable street graph (`>= 3` nodes, `45 m` crosswalk bridges, `180 m` station entrance connectors), computes independent `800 m` walksheds, constructs mutually exclusive `0–800 m` network Voronoi catchments (`0.00%` overlap, `0.0 m` station offset, `800.0 m` cap) and `164` concentric rings (`83` inner `0–400 m` + `81` outer `400–800 m`), and exports `geometry_audit_report.json` and `excluded_stations_audit.csv` (documenting the 31 May 2026 operational cutoff through Western Station `RUH_83`, the 94-record to 83-unique-complex RCRC open-data deduplication, alias mapping `PNU 2 = Governmental Complex` and `SAB Bank = northern As Sahafah terminus`, and exclusion of the 13 closed-campus PNU-APM stops).
2. **`01b_consolidate_and_pack_gee.py`** — Applies `15 m` topological street intersection consolidation (Boeing, 2017), writes `riyadh_osm_network.csv`, and packages WGS84 shapefiles for GEE Asset upload.
3. **`02_gee_diurnal_physics_extraction_CLEAN.js`** — Run in the Google Earth Engine Code Editor after uploading `outputs/gee_upload/riyadh_voronoi_83.zip` and `riyadh_rings_164.zip` as `projects/<YOUR_GEE_PROJECT>/assets/riyadh_voronoi_83` and `projects/<YOUR_GEE_PROJECT>/assets/riyadh_rings_164`; reduces JRC GHSL P2023A natively in 100 m Mollweide equal-area projection, extracts JJA 2023–2025 cloud-masked Landsat 8/9 C2 L2 pixel-wise medians (30 m morning LST, NDVI, NDBI, Liang 2001 albedo) and native 1 km Sinusoidal MODIS Aqua `MYD11A2 v061` pixel-wise means (afternoon & night LST, zero resampling) plus the elevation-matched (`557–698 m` ASL from 30 m pixel-level `[p5 - 25, p95 + 25]`, `NDVI < 0.12`, WorldCover class `60` / MCD12Q1 class `16`) 15–25 km desert reference annulus, exporting `riyadh_gee_catchments_83.csv`, `riyadh_gee_rings_164.csv`, and `riyadh_gee_desert_reference_audit.csv`.
4. **`03_critic_clustering_fdr_lisa_sem.py`** — Runs anti-corruption physics checks, computes thermally independent 12-indicator `NPM_Readiness` and 16-indicator `ATOPI_Descriptive` CRITIC weights + variance-covariance shares, runs 10,000-draw Dirichlet and LOO audits, builds the deterministic 2×2 Policy Quadrant + K-means (`N=83` and `N=80`) audit, runs 9,999-permutation two-tailed BH-FDR LISA across 4 W-matrices, estimates VIF-pruned (`< 3.0`) unconstrained `spreg.ML_Error` diurnal models across `N=83`, `N=80` (no airports), and `N=79` (no airports and no KAFD) with half-up aligned `Delta_AIC` and `Delta_AIC_Penalized`, and exports sequential `Table_1..Table_8` CSVs (`Table 7` = Subset ML-SEM Sensitivity; `Table 8` = Top 10 / Bottom 10 Stations), `Riyadh_Metro_TOD_All_Tables.xlsx` (`T1`–`T8`), `data_dictionary.csv`, and `manuscript_verified_numbers.json`.
5. **`04_generate_figures.py`** — Generates `Fig1`–`Fig4` calibrated to `<= 6.60 in` printable column width (`0.95 in` margins on US Letter, `>= 8.2 pt` effective legibility, zoom insets, color-blind-safe Okabe–Ito palettes) in 300 DPI PNG and TrueType vector PDF (`pdf.fonttype = 42`).
6. **`05_audit_references_and_package.py`** — Verifies all 74 DOIs against Crossref, scans PDFs for Type 3 fonts, and audits DOCX and bundle files (pass optional comma-separated tokens via environment variable `BLIND_TOKENS` during local pre-submission checks so zero PII is stored in code).

---

## 3. Repository Contents and Inputs

| File | Description |
| :--- | :--- |
| `riyadh_station_roster.csv` | Input roster of the 83 operational station complexes (ID, name, lines, WGS 84 coordinates) read by Script 01 |
| `riyadh_osm_network.csv` | Station-level OSM network, morphology, and place metrics (Scripts 01 and 01b) |
| `riyadh_gee_catchments_83.csv`, `riyadh_gee_rings_164.csv`, `riyadh_gee_desert_reference_audit.csv` | Google Earth Engine exports (Script 02) |
| `riyadh_tod_83_replication.csv`, `riyadh_tod_83_enriched_utm38n.geojson` | Final merged station-level analysis dataset (Script 03) |
| `riyadh_voronoi_83_catchments_*.geojson`, `riyadh_rings_0_400_800_*.geojson` | Catchment and ring geometries (EPSG:32638 and EPSG:4326) |
| `data_dictionary.csv`, `manuscript_verified_numbers.json`, `excluded_stations_audit.csv`, `geometry_audit_report.json` | Column definitions, verified numbers, station reconciliation, and geometry audit |

The scripts write to an `outputs/` folder next to them and read their inputs from either `outputs/` or the script folder, so the files above can be used from the repository root without moving them.
