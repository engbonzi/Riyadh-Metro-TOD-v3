#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 01b: Topological Intersection Consolidation (15 m, Boeing 2020) &
GEE-Safe Shapefile ZIP Packaging (v3)
"""

from pathlib import Path
import math
import zipfile

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs_v3"
CACHE_GRAPH = OUT_DIR / "cache" / "riyadh_walk_network_utm38n_v3.graphml"
VOR_UTM_PATH = OUT_DIR / "riyadh_voronoi_83_catchments_utm38n_v3.geojson"
VOR_WGS_PATH = OUT_DIR / "riyadh_voronoi_83_catchments_wgs84_v3.geojson"
RINGS_WGS_PATH = OUT_DIR / "riyadh_rings_0_400_800_wgs84_v3.geojson"
OSM_CSV_PATH = OUT_DIR / "riyadh_osm_network_v3.csv"
GEE_DIR = OUT_DIR / "gee_upload"

CONSOLIDATION_TOL_M = 15.0  # Intersection merge tolerance (Boeing, 2020)


def consolidate_intersections() -> pd.DataFrame:
    print("[1/2] Consolidating micro-nodes (15 m tolerance)...")
    vor = gpd.read_file(VOR_UTM_PATH)
    df = pd.read_csv(OSM_CSV_PATH)
    G_proj = ox.load_graphml(CACHE_GRAPH)
    G_u = ox.convert.to_undirected(G_proj)

    nodes = list(G_u.nodes())
    xy = np.array(
        [[float(G_u.nodes[n]["x"]), float(G_u.nodes[n]["y"])] for n in nodes]
    )
    tree = cKDTree(xy)
    parent = list(range(len(nodes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in tree.query_pairs(r=CONSOLIDATION_TOL_M):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    node_to_cid = {nodes[i]: find(i) for i in range(len(nodes))}

    cid_pts: dict[int, list[np.ndarray]] = {}
    for i, n in enumerate(nodes):
        cid_pts.setdefault(node_to_cid[n], []).append(xy[i])

    Gc = nx.Graph()
    for cid, pts in cid_pts.items():
        mean_xy = np.mean(pts, axis=0)
        Gc.add_node(cid, x=float(mean_xy[0]), y=float(mean_xy[1]))

    for u, v, d in G_u.edges(data=True):
        cu, cv = node_to_cid[u], node_to_cid[v]
        if cu == cv:
            continue
        length = float(d.get("length", 0.0))
        if length <= 0.0:
            dx = Gc.nodes[cu]["x"] - Gc.nodes[cv]["x"]
            dy = Gc.nodes[cu]["y"] - Gc.nodes[cv]["y"]
            length = float(math.hypot(dx, dy))
        if Gc.has_edge(cu, cv):
            if length < Gc[cu][cv]["length"]:
                Gc[cu][cv]["length"] = length
        else:
            Gc.add_edge(cu, cv, length=length)

    c_node_recs = [
        {
            "cid": c,
            "deg": Gc.degree(c),
            "geometry": Point(d["x"], d["y"]),
        }
        for c, d in Gc.nodes(data=True)
    ]
    c_nodes_gdf = gpd.GeoDataFrame(c_node_recs, crs=vor.crs)
    joined = gpd.sjoin(
        c_nodes_gdf,
        vor[["station_id", "geometry"]],
        how="inner",
        predicate="within",
    )

    if "morph_intersec_density_raw" in df.columns:
        raw_col = "morph_intersec_density_raw"
    else:
        raw_col = "morph_intersec_density"
    raw_map = dict(zip(df["station_id"], df[raw_col]))

    rows = []
    for _, r in vor.iterrows():
        sid = r["station_id"]
        area = float(r["exclusive_area_sqkm"])
        sub = joined[joined["station_id"] == sid]
        cids = set(sub["cid"])
        n_c = len(cids)
        n_int = int((sub["deg"] >= 3).sum())

        subG = Gc.subgraph(cids)
        e_lens = [d["length"] for _, _, d in subG.edges(data=True)]
        n_e = len(e_lens)

        int_dens = round(n_int / area, 4) if area > 0 else 0.0
        ln_ratio = round(n_e / n_c, 4) if n_c > 0 else 0.0
        blk_len = round(float(np.mean(e_lens)), 4) if n_e > 0 else 0.0

        rows.append(
            {
                "station_id": sid,
                "morph_intersec_density_raw": round(float(raw_map[sid]), 4),
                "morph_intersec_density": int_dens,
                "morph_link_node_ratio": ln_ratio,
                "morph_avg_block_len": blk_len,
                "consolidated_nodes_15m": n_c,
                "consolidated_intersections_15m": n_int,
            }
        )

    fix = pd.DataFrame(rows)
    target_cols = [
        "morph_intersec_density_raw",
        "morph_intersec_density",
        "morph_link_node_ratio",
        "morph_avg_block_len",
        "consolidated_nodes_15m",
        "consolidated_intersections_15m",
    ]
    drop_cols = [c for c in target_cols if c in df.columns]
    df_out = df.drop(columns=drop_cols).merge(fix, on="station_id", how="left")
    df_out.to_csv(OSM_CSV_PATH, index=False, encoding="utf-8-sig")
    return df_out


def pack_gee_shapefiles() -> None:
    print("\n[2/2] Packing GEE-safe Shapefile ZIPs (fields <= 10 chars)...")
    GEE_DIR.mkdir(parents=True, exist_ok=True)

    v_cols = ["station_id", "exclusive_area_sqkm", "geometry"]
    v = gpd.read_file(VOR_WGS_PATH)[v_cols].rename(
        columns={"exclusive_area_sqkm": "area_sqkm"}
    )
    v.to_file(GEE_DIR / "riyadh_voronoi_83_v3.shp")

    r_cols = ["ring_id", "station_id", "ring", "ring_area_sqkm", "geometry"]
    r = gpd.read_file(RINGS_WGS_PATH)[r_cols].rename(
        columns={"ring_area_sqkm": "area_sqkm"}
    )
    r.to_file(GEE_DIR / "riyadh_rings_164_v3.shp")

    for stem in ["riyadh_voronoi_83_v3", "riyadh_rings_164_v3"]:
        zip_path = GEE_DIR / f"{stem}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in GEE_DIR.glob(f"{stem}.*"):
                if f.suffix.lower() != ".zip":
                    zf.write(f, f.name)
        print(f"  [READY] {zip_path}")


def main() -> None:
    df = consolidate_intersections()
    pack_gee_shapefiles()

    ids = [
        "RUH_06", "RUH_07", "RUH_08", "RUH_37",
        "RUH_53", "RUH_71", "RUH_76", "RUH_77", "RUH_83",
    ]
    cols = [
        "station_id",
        "station_name",
        "morph_intersec_density_raw",
        "morph_intersec_density",
        "morph_link_node_ratio",
        "morph_avg_block_len",
    ]

    print("\n=== BENCHMARK STATIONS (15m CONSOLIDATION) ===")
    bench = df[df["station_id"].isin(ids)][cols]
    print(bench.to_string(index=False))

    print("\n=== TOP 5 INTERSECTION DENSITY (15m) ===")
    top5 = df.nlargest(5, "morph_intersec_density")[cols]
    print(top5.to_string(index=False))

    print("\n=== SUMMARY (min / median / max) ===")
    s_cols = [
        "morph_intersec_density",
        "morph_link_node_ratio",
        "morph_avg_block_len",
    ]
    print(df[s_cols].agg(["min", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
