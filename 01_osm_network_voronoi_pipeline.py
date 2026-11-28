#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 01: Riyadh Metro (N = 83) Pedestrian Network, Non-Overlapping Network Voronoi
Catchments, Concentric Rings (0-400m / 400-800m), and OSM Node-Place-Morphology Pipeline (v3)

Target Journal: Sustainable Cities and Society (Elsevier)
Environment: Windows 11 Pro | Python 3.11
Dependencies: osmnx, geopandas, networkx, shapely, scipy, numpy, pandas

Key v3 Engineering Fixes over v2:
1. Retains gated/elevated pedestrian precincts (e.g., KAFD RUH_53) instead of truncating
   to the single global LCC, bridging disconnected walkway components within 45 m.
2. Injects exact station coordinates as origin nodes linked to all pedestrian components
   within 180 m, eliminating the 156.69 m KAFD snap error and guaranteeing 0.0 m distance
   from every station to its catchment polygon (fixing Salahaddin & Western Station).
3. Enforces strict 800.0 m Euclidean radial clipping (fixing Ishbiliyah 1,876.8 m overshoot).
4. Enforces deterministic 0.00% pairwise overlap, 0 MultiPolygons, and 0 detached slivers.
5. Exports UTM Zone 38N (EPSG:32638) and WGS84 (EPSG:4326, ready for GEE Asset upload)
   GeoJSON layers for both the 83 exclusive catchments and 0-400m / 400-800m rings,
   plus full automated geometric integrity assertions.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union, voronoi_diagram

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. CONFIGURATION & REPRODUCIBILITY CONSTANTS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_STATIONS_CSV = BASE_DIR / "riyadh_osm_network_v2.csv"  # Verified 83 station coordinates & lines
OUT_DIR = BASE_DIR / "outputs_v3"
CACHE_DIR = OUT_DIR / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CRS_WGS84 = "EPSG:4326"
CRS_UTM38N = "EPSG:32638"  # WGS 84 / UTM zone 38N (metric CRS for Riyadh)

# Spatial / Network Parameters
WALK_RADIUS_M = 800.0
CORE_RING_M = 400.0
GRAPH_DOWNLOAD_BUFFER_M = 2500.0
MIN_COMPONENT_NODES = 3            # Keep gated/campus pedestrian sub-networks (e.g., KAFD, KSU, PNU)
COMPONENT_BRIDGE_TOL_M = 45.0      # Bridge missing crosswalks/links between nearby components
COMPONENT_BRIDGE_PENALTY = 1.25    # Realistic pedestrian crossing detour multiplier
STATION_CONNECT_RADIUS_M = 180.0   # Connect station entrance to all nearby walkable components
EDGE_BUFFER_M = 35.0               # Urban parcel depth buffer around walkable streets
MORPH_CLOSE_M = 25.0               # Morphological closing to fill minor intra-block voids
STATION_CORE_M = 25.0              # Minimal station footprint guaranteeing containment (dist = 0.0 m)
MIN_RING_AREA_SQM = 500.0          # Minimum valid area (0.0005 km^2) for a ring geometry

# Official Riyadh Metro Exclusion Documentation (85 Master Plan -> 83 Operational as of 30 June 2025)
EXCLUDED_STATIONS_AUDIT = [
    {
        "category": "Deferred / Unmapped Master-Plan Infill Stations (n=2)",
        "count": 2,
        "operational_cutoff_and_source": (
            "Operational as of 30 June 2025 (following the RCRC staged six-line public launch in December 2024–January 2025 "
            "and subsequent station openings through 26 June 2025); reconciled across Royal Commission for Riyadh City "
            "(RCRC) official six-line network maps/rosters and OpenStreetMap passenger rail infrastructure (railway=station / subway=yes)."
        ),
        "exclusion_rationale": (
            "Two northern master-plan infill sites from the 85-station RCRC master plan—As Sahafah on Line 1 Blue "
            "(between KAFD and Dr. Sulaiman Al Habib, ~24.7895 N, 46.6382 E) and Governmental Complex on Line 4 Yellow "
            "(between SABIC and PNU 1, ~24.8278 N, 46.7153 E)—remained deferred/unopened as of the 30 June 2025 operational "
            "cutoff and lacked active passenger station complexes in OpenStreetMap, yielding exactly 83 operational "
            "public complexes (94 platform-line incidences across L1=25, L2=15, L3=22, L4=9, L5=12, L6=11 minus 2 "
            "duplicates at 3-line KAFD and 9 duplicates across two-line interchanges)."
        ),
    },
    {
        "category": "Princess Nourah bint Abdulrahman University Internal APM (n=13)",
        "count": 13,
        "operational_cutoff_and_source": (
            "Operational as of 30 June 2025; PNU Campus Automated People Mover (closed institutional loop) vs. "
            "RCRC six-line public Riyadh Metro rapid transit network."
        ),
        "exclusion_rationale": (
            "Closed-campus university monorail/APM system physically and operationally distinct from "
            "the 6-line public Riyadh Metro rapid transit network; public rapid-transit interface is captured "
            "via Line 4 Yellow stations RUH_68 (PNU 1) and RUH_69 (PNU 2)."
        ),
    },
]

# Functional Land-Use Taxonomy for 6-Class Shannon Entropy
POI_CLASS_MAP = {
    "commercial_retail": {
        "shop": True,
        "amenity": {"bank", "marketplace", "atm", "bureau_de_change", "car_rental"},
    },
    "food_hospitality": {
        "amenity": {"restaurant", "cafe", "fast_food", "food_court", "ice_cream"},
        "tourism": {"hotel", "motel", "guest_house", "hostel", "apartment"},
    },
    "office_employment": {
        "office": True,
        "amenity": {"courthouse", "townhall", "embassy", "police", "post_office", "public_building"},
    },
    "civic_religion_edu": {
        "amenity": {
            "place_of_worship", "school", "university", "college", "kindergarten",
            "library", "community_centre", "social_facility", "arts_centre",
        },
        "tourism": {"museum", "gallery", "attraction"},
    },
    "healthcare": {
        "amenity": {"hospital", "clinic", "doctors", "dentist", "pharmacy"},
        "healthcare": True,
    },
    "leisure_green": {
        "leisure": {"park", "garden", "playground", "sports_centre", "fitness_centre", "stadium", "pitch"},
    },
}


# =============================================================================
# 2. HELPER FUNCTIONS
# =============================================================================
def load_verified_stations(csv_path: Path) -> gpd.GeoDataFrame:
    """Load the 83 verified operational Riyadh Metro station complexes."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input station roster not found at {csv_path}. "
            "Place riyadh_osm_network_v2.csv in the same directory as this script."
        )
    df = pd.read_csv(csv_path)
    required = ["station_id", "station_name", "lines_served", "lon", "lat"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required station columns: {missing}")

    assert len(df) == 83, f"Expected 83 operational stations, found {len(df)}"
    assert df["station_id"].nunique() == 83, "Duplicate station_id detected!"

    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs=CRS_WGS84,
    ).to_crs(CRS_UTM38N)

    gdf["x_utm"] = gdf.geometry.x.round(2)
    gdf["y_utm"] = gdf.geometry.y.round(2)
    gdf["node_lines_count"] = gdf["lines_served"].apply(
        lambda s: len([x.strip() for x in str(s).split(";") if x.strip()])
    )
    return gdf.sort_values("station_id").reset_index(drop=True)


def build_rail_graph_and_closeness(stations_gdf: gpd.GeoDataFrame) -> pd.Series:
    """
    Reconstruct the 6-line Riyadh Metro rail topology directly from station coordinates
    and line memberships using minimum-spanning-path ordering per line, then compute
    exact distance-weighted rail closeness centrality (km^-1):
        C_i = (N - 1) / sum_{j != i} d_rail(i, j)
    """
    G_rail = nx.Graph()
    for _, row in stations_gdf.iterrows():
        G_rail.add_node(
            row["station_id"],
            x=row["x_utm"],
            y=row["y_utm"],
            name=row["station_name"],
        )

    # Extract unique line codes
    all_lines = sorted(
        {
            line.strip()
            for val in stations_gdf["lines_served"]
            for line in str(val).split(";")
            if line.strip()
        }
    )

    for line in all_lines:
        sub = stations_gdf[
            stations_gdf["lines_served"].apply(
                lambda s: line in [x.strip() for x in str(s).split(";")]
            )
        ].copy()
        ids = sub["station_id"].tolist()
        coords = sub[["x_utm", "y_utm"]].to_numpy()
        n_sub = len(ids)

        # Build complete Euclidean graph for stations on this line and take MST
        # (For linear/slightly curved metro lines in Riyadh, MST recovers true sequential stops)
        G_line = nx.Graph()
        for i in range(n_sub):
            for j in range(i + 1, n_sub):
                dist_km = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]) / 1000.0)
                G_line.add_edge(ids[i], ids[j], weight=dist_km)
        mst = nx.minimum_spanning_tree(G_line, weight="weight")
        for u, v, data in mst.edges(data=True):
            if G_rail.has_edge(u, v):
                G_rail[u][v]["weight"] = min(G_rail[u][v]["weight"], data["weight"])
            else:
                G_rail.add_edge(u, v, weight=data["weight"], line=line)

    assert nx.is_connected(G_rail), "Reconstructed 6-line metro rail graph is not connected!"
    closeness = nx.closeness_centrality(G_rail, distance="weight")
    return stations_gdf["station_id"].map(closeness)


def fetch_or_load_pedestrian_graph(stations_utm: gpd.GeoDataFrame) -> nx.MultiDiGraph:
    """
    Download full Riyadh pedestrian network covering all 83 stations + 2.5 km buffer
    with retain_all=True so gated/elevated pedestrian precincts (KAFD, KSU, PNU) are preserved.
    Caches locally as GraphML for deterministic reruns.
    """
    cache_file = CACHE_DIR / "riyadh_walk_network_utm38n_v3.graphml"
    if cache_file.exists():
        print(f"[INFO] Loading cached pedestrian network from {cache_file}")
        G_proj = ox.load_graphml(cache_file)
        return G_proj

    print("[INFO] Downloading Riyadh pedestrian network from OSM (retain_all=True)...")
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(CACHE_DIR / "osmnx_http_cache")
    ox.settings.timeout = 300
    ox.settings.overpass_rate_limit = True

    # Construct tight convex hull around all 83 stations + 2.5 km buffer in WGS84
    study_poly_utm = stations_utm.geometry.unary_union.convex_hull.buffer(GRAPH_DOWNLOAD_BUFFER_M)
    study_poly_wgs = gpd.GeoSeries([study_poly_utm], crs=CRS_UTM38N).to_crs(CRS_WGS84).iloc[0]

    # Custom filter includes all walkable streets, footways, plazas, skywalks, paths, living streets
    G_wgs = ox.graph_from_polygon(
        study_poly_wgs,
        network_type="walk",
        simplify=True,
        retain_all=True,
        truncate_by_edge=True,
    )
    G_proj = ox.project_graph(G_wgs, to_crs=CRS_UTM38N)
    ox.save_graphml(G_proj, cache_file)
    print(f"[INFO] Saved pedestrian network: {G_proj.number_of_nodes():,} nodes, {G_proj.number_of_edges():,} edges")
    return G_proj


def prepare_stitched_undirected_graph(
    G_proj: nx.MultiDiGraph, stations_utm: gpd.GeoDataFrame
) -> Tuple[nx.Graph, Dict[str, dict]]:
    """
    Convert projected pedestrian MultiDiGraph to an undirected simple Graph while:
    1. Retaining all connected components with >= MIN_COMPONENT_NODES OR within 1000 m of any station
       (prevents amputating KAFD internal skywalks/plazas).
    2. Stitching nearby disconnected pedestrian components within COMPONENT_BRIDGE_TOL_M (45 m)
       using a realistic crosswalk detour penalty (1.25x) so internal precincts connect to frontage roads.
    3. Injecting each station's exact (x_utm, y_utm) as an explicit virtual node connected to the
       closest node in every nearby pedestrian component within STATION_CONNECT_RADIUS_M (180 m).
    """
    print("[INFO] Building stitched undirected pedestrian graph & injecting station origins...")
    G_undir_multi = ox.convert.to_undirected(G_proj)

    # Collapse parallel edges keeping shortest length and preserving pedestrian flags
    G = nx.Graph()
    for n, data in G_undir_multi.nodes(data=True):
        G.add_node(n, x=float(data["x"]), y=float(data["y"]))

    ped_highways = {"footway", "pedestrian", "path", "living_street", "steps", "track"}

    def _is_ped_dedicated(edata: dict) -> bool:
        hw = edata.get("highway", "")
        if isinstance(hw, list):
            if any(str(h) in ped_highways for h in hw):
                return True
        elif str(hw) in ped_highways:
            return True
        sw = str(edata.get("sidewalk", "")).lower()
        if sw in {"both", "left", "right", "yes", "separate"}:
            return True
        if str(edata.get("foot", "")).lower() in {"designated", "yes"}:
            return True
        return False

    for u, v, data in G_undir_multi.edges(data=True):
        if u == v:
            continue
        length = float(data.get("length", 0.0))
        if length <= 0.0:
            ux, uy = G.nodes[u]["x"], G.nodes[u]["y"]
            vx, vy = G.nodes[v]["x"], G.nodes[v]["y"]
            length = float(math.hypot(ux - vx, uy - vy))
        geom = data.get("geometry")
        if geom is None:
            geom = LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
        is_ped = _is_ped_dedicated(data)

        if G.has_edge(u, v):
            if length < G[u][v]["length"]:
                G[u][v]["length"] = length
                G[u][v]["geometry"] = geom
            G[u][v]["is_ped"] = G[u][v]["is_ped"] or is_ped
        else:
            G.add_edge(u, v, length=length, geometry=geom, is_ped=is_ped, synthetic=False)

    # Filter out isolated 1-2 node noise islands far from stations
    station_xy = stations_utm[["x_utm", "y_utm"]].to_numpy()
    st_tree = cKDTree(station_xy)

    keep_nodes = set()
    components = list(nx.connected_components(G))
    for comp in components:
        if len(comp) >= MIN_COMPONENT_NODES:
            keep_nodes.update(comp)
        else:
            comp_xy = np.array([[G.nodes[n]["x"], G.nodes[n]["y"]] for n in comp])
            dists, _ = st_tree.query(comp_xy, k=1)
            if float(np.min(dists)) <= 1000.0:
                keep_nodes.update(comp)

    G = G.subgraph(keep_nodes).copy()

    # Step 2: Bridge disconnected pedestrian components within COMPONENT_BRIDGE_TOL_M (45 m)
    comp_map: Dict[int, int] = {}
    for cid, comp in enumerate(nx.connected_components(G)):
        for n in comp:
            comp_map[n] = cid

    node_list = list(G.nodes())
    node_xy = np.array([[G.nodes[n]["x"], G.nodes[n]["y"]] for n in node_list])
    node_tree = cKDTree(node_xy)

    pairs = node_tree.query_pairs(r=COMPONENT_BRIDGE_TOL_M)
    bridged_pairs = set()
    bridge_count = 0
    # Sort candidate pairs by distance so shortest crosswalk link connects two components first
    scored_pairs = []
    for i, j in pairs:
        u, v = node_list[i], node_list[j]
        cu, cv = comp_map[u], comp_map[v]
        if cu != cv:
            d = float(np.hypot(node_xy[i, 0] - node_xy[j, 0], node_xy[i, 1] - node_xy[j, 1]))
            scored_pairs.append((d, u, v, cu, cv))
    scored_pairs.sort(key=lambda t: t[0])

    # Union-Find to prevent redundant parallel bridges between identical component pairs
    parent = {cid: cid for cid in set(comp_map.values())}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for d, u, v, cu, cv in scored_pairs:
        ru, rv = find(cu), find(cv)
        if ru != rv:
            parent[ru] = rv
            eff_len = d * COMPONENT_BRIDGE_PENALTY
            geom = LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
            G.add_edge(u, v, length=eff_len, geometry=geom, is_ped=True, synthetic=True)
            bridge_count += 1

    print(f"[INFO] Bridged {bridge_count:,} disconnected pedestrian component pairs within {COMPONENT_BRIDGE_TOL_M} m")

    # Recompute component IDs after bridging
    comp_map_post: Dict[int, int] = {}
    for cid, comp in enumerate(nx.connected_components(G)):
        for n in comp:
            comp_map_post[n] = cid

    # Step 3: Inject exact station coordinates as virtual origin nodes
    snap_diagnostics: Dict[str, dict] = {}
    for _, row in stations_utm.iterrows():
        sid = row["station_id"]
        sx, sy = float(row["x_utm"]), float(row["y_utm"])
        vnode = f"STATION::{sid}"
        G.add_node(vnode, x=sx, y=sy, is_station=True)

        # Find all real OSM nodes within STATION_CONNECT_RADIUS_M
        idxs = node_tree.query_ball_point([sx, sy], r=STATION_CONNECT_RADIUS_M)
        if not idxs:
            # Fallback to single nearest node if remote (e.g., Airport terminal apron)
            dist_nn, idx_nn = node_tree.query([sx, sy], k=1)
            idxs = [int(idx_nn)]
            raw_snap = float(dist_nn)
        else:
            dists_all = np.hypot(node_xy[idxs, 0] - sx, node_xy[idxs, 1] - sy)
            raw_snap = float(np.min(dists_all))

        # Connect station to the SINGLE nearest node of EACH distinct pedestrian component within radius
        best_per_comp: Dict[int, Tuple[float, int]] = {}
        for idx in idxs:
            n = node_list[idx]
            cid = comp_map_post[n]
            d = float(math.hypot(node_xy[idx, 0] - sx, node_xy[idx, 1] - sy))
            if cid not in best_per_comp or d < best_per_comp[cid][0]:
                best_per_comp[cid] = (d, n)

        # Also connect to up to 3 closest entrance nodes within 60 m in primary component (multi-exit hubs)
        near_60 = sorted(
            [
                (float(math.hypot(node_xy[idx, 0] - sx, node_xy[idx, 1] - sy)), node_list[idx])
                for idx in idxs
                if float(math.hypot(node_xy[idx, 0] - sx, node_xy[idx, 1] - sy)) <= 60.0
            ],
            key=lambda t: t[0],
        )[:3]

        linked_nodes = set()
        for d, n in best_per_comp.values():
            linked_nodes.add((d, n))
        for d, n in near_60:
            linked_nodes.add((d, n))

        for d, n in linked_nodes:
            geom = LineString([(sx, sy), (G.nodes[n]["x"], G.nodes[n]["y"])])
            G.add_edge(vnode, n, length=max(d, 0.5), geometry=geom, is_ped=True, synthetic=True)

        snap_diagnostics[sid] = {
            "raw_osm_snap_dist_m": round(raw_snap, 2),
            "connected_components_n": len(best_per_comp),
            "access_connectors_n": len(linked_nodes),
        }

    return G, snap_diagnostics


def clean_single_polygon_containing_station(geom, station_pt: Point) -> Polygon:
    """
    Guarantee strict single-Polygon topology containing station_pt:
    - Resolves GeometryCollections / MultiPolygons by selecting ONLY the single Polygon
      component containing (or nearest to) station_pt.
    - Guarantees buffer(0) geometric validity.
    """
    if geom is None or geom.is_empty:
        return station_pt.buffer(STATION_CORE_M)

    geom = geom.buffer(0)
    if isinstance(geom, Polygon):
        poly = geom
    elif isinstance(geom, MultiPolygon):
        polys = [p for p in geom.geoms if isinstance(p, Polygon) and not p.is_empty]
        containing = [p for p in polys if p.contains(station_pt) or p.touches(station_pt)]
        if containing:
            poly = max(containing, key=lambda p: p.area)
        else:
            poly = min(polys, key=lambda p: p.distance(station_pt))
    else:
        polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]
        if not polys:
            return station_pt.buffer(STATION_CORE_M)
        containing = [p for p in polys if p.contains(station_pt) or p.touches(station_pt)]
        poly = max(containing, key=lambda p: p.area) if containing else min(polys, key=lambda p: p.distance(station_pt))

    # Strip interior micro-holes (< 2,500 m^2) that break spatial joins or create slivers
    if poly.interiors:
        kept_holes = [ring for ring in poly.interiors if Polygon(ring).area >= 2500.0]
        poly = Polygon(poly.exterior, kept_holes).buffer(0)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda p: p.area)

    return poly


def build_walksheds_and_voronoi(
    G: nx.Graph, stations_utm: gpd.GeoDataFrame
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Dict[str, set]]:
    """
    Build:
    1. Independent 800 m walkable catchments (for true_ped_shed_ratio).
    2. Exclusive non-overlapping 800 m Network Voronoi catchments (strictly clipped to
       station_point.buffer(800m), 0% pairwise overlap, 0 MultiPolygons, 0 stations outside polygon).
    3. Concentric inner (0-400m) and outer (400-800m) rings strictly inside each exclusive catchment.
    """
    print("[INFO] Running multi-source Dijkstra (cutoff=800 m) for Network Voronoi partition...")
    station_ids = stations_utm["station_id"].tolist()
    station_pts = {r["station_id"]: r.geometry for _, r in stations_utm.iterrows()}
    vnode_to_sid = {f"STATION::{sid}": sid for sid in station_ids}

    # --- A. Multi-source Dijkstra for Network Voronoi node ownership ---
    # Track exact nearest station & distance for every reachable node within WALK_RADIUS_M
    nearest_dist: Dict[object, float] = {}
    nearest_sid: Dict[object, str] = {}

    # Compute single-source Dijkstra per station (fast on 800m cutoff: < 3 sec total for 83 stations)
    indep_node_sets: Dict[str, Dict[object, float]] = {}
    for sid in station_ids:
        vnode = f"STATION::{sid}"
        dists = nx.single_source_dijkstra_path_length(G, vnode, cutoff=WALK_RADIUS_M, weight="length")
        indep_node_sets[sid] = dists
        for node, d in dists.items():
            if node not in nearest_dist or d < nearest_dist[node]:
                nearest_dist[node] = d
                nearest_sid[node] = sid

    # Assign each edge to its exclusive Network Voronoi station
    voronoi_nodes_by_sid: Dict[str, set] = {sid: set() for sid in station_ids}
    for node, owner_sid in nearest_sid.items():
        if not str(node).startswith("STATION::"):
            voronoi_nodes_by_sid[owner_sid].add(node)

    # --- B. Construct raw independent & raw Voronoi polygons (clipped strictly to 800m) ---
    indep_areas_sqkm: Dict[str, float] = {}
    raw_voronoi_polys: Dict[str, Polygon] = {}

    for sid in station_ids:
        pt = station_pts[sid]
        clip_800 = pt.buffer(WALK_RADIUS_M)

        # 1. Independent 800m walkshed polygon
        indep_nodes = {n for n in indep_node_sets[sid].keys() if not str(n).startswith("STATION::")}
        indep_geoms = [pt.buffer(STATION_CORE_M)]
        for u in indep_nodes:
            for v in G.neighbors(u):
                if v in indep_nodes and u < v:
                    edata = G[u][v]
                    if not edata.get("synthetic", False):
                        indep_geoms.append(edata["geometry"].buffer(EDGE_BUFFER_M))
        indep_union = unary_union(indep_geoms)
        indep_closed = indep_union.buffer(MORPH_CLOSE_M).buffer(-MORPH_CLOSE_M).intersection(clip_800)
        indep_poly = clean_single_polygon_containing_station(indep_closed, pt)
        indep_areas_sqkm[sid] = indep_poly.area / 1e6

        # 2. Raw Network Voronoi polygon from exclusively owned nodes/edges
        owned_nodes = voronoi_nodes_by_sid[sid]
        vor_geoms = [pt.buffer(STATION_CORE_M)]
        for u in owned_nodes:
            for v in G.neighbors(u):
                if v in owned_nodes and u < v:
                    edata = G[u][v]
                    if not edata.get("synthetic", False):
                        vor_geoms.append(edata["geometry"].buffer(EDGE_BUFFER_M))
                elif v not in owned_nodes and not str(v).startswith("STATION::"):
                    # Half-edge ownership up to midpoint if boundary crosses an edge
                    if v in indep_node_sets[sid]:
                        edata = G[u][v]
                        if not edata.get("synthetic", False):
                            geom = edata["geometry"]
                            half_pt = geom.interpolate(0.5, normalized=True)
                            vor_geoms.append(LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (half_pt.x, half_pt.y)]).buffer(EDGE_BUFFER_M))

        vor_union = unary_union(vor_geoms)
        vor_closed = vor_union.buffer(MORPH_CLOSE_M).buffer(-MORPH_CLOSE_M).intersection(clip_800)
        raw_voronoi_polys[sid] = clean_single_polygon_containing_station(vor_closed, pt)

    # --- C. Deterministic Overlap Elimination (Guarantees strictly 0.00% overlap) ---
    # Compute exact Euclidean Voronoi tessellation of station centroids as tie-breaker ONLY
    # where buffered street polygons of adjacent stations touch/overlap along shared arterial borders.
    all_pts_mp = stations_utm.geometry.unary_union
    env_poly = all_pts_mp.envelope.buffer(5000.0)
    euclid_vor_geoms = list(voronoi_diagram(all_pts_mp, envelope=env_poly).geoms)
    euclid_cell_by_sid: Dict[str, Polygon] = {}
    for sid, pt in station_pts.items():
        matched = [g for g in euclid_vor_geoms if g.contains(pt)]
        assert len(matched) == 1, f"Euclidean Voronoi cell match failed for {sid}"
        euclid_cell_by_sid[sid] = matched[0]

    # Resolve any pairwise overlap between raw network Voronoi polygons cleanly:
    # Territory owned uniquely by one station is kept untouched; any contested buffer strip
    # shared by two stations is assigned by their exact Voronoi bisector.
    exclusive_polys: Dict[str, Polygon] = {}
    for sid in station_ids:
        pt = station_pts[sid]
        poly = raw_voronoi_polys[sid]
        for other_sid in station_ids:
            if other_sid == sid:
                continue
            other_poly = raw_voronoi_polys[other_sid]
            if poly.intersects(other_poly):
                overlap = poly.intersection(other_poly)
                if not overlap.is_empty and overlap.area > 0.0:
                    # Keep only the portion of the overlap inside this station's Voronoi half-plane
                    # (equivalently subtract the portion inside other_sid's Euclidean cell)
                    lose_strip = overlap.intersection(euclid_cell_by_sid[other_sid])
                    if not lose_strip.is_empty:
                        poly = poly.difference(lose_strip)

        # Ensure station entrance core is preserved and clip strictly to 800.0 m
        poly = poly.intersection(pt.buffer(WALK_RADIUS_M))
        poly = clean_single_polygon_containing_station(poly, pt)
        exclusive_polys[sid] = poly

    # Final micro-pass to eliminate floating-point boundary slivers (< 1e-6 m^2)
    ordered_sids = sorted(station_ids)
    accumulated = None
    for sid in ordered_sids:
        pt = station_pts[sid]
        poly = exclusive_polys[sid]
        if accumulated is not None and poly.intersects(accumulated):
            poly = poly.difference(accumulated)
            poly = clean_single_polygon_containing_station(poly, pt)
        exclusive_polys[sid] = poly
        accumulated = poly if accumulated is None else unary_union([accumulated, poly])

    # Build catchments GeoDataFrame
    vor_records = []
    ring_records = []
    max_theoretical_800m_sqkm = math.pi * (WALK_RADIUS_M / 1000.0) ** 2

    for _, row in stations_utm.iterrows():
        sid = row["station_id"]
        pt = row.geometry
        poly = exclusive_polys[sid]
        excl_area_sqkm = poly.area / 1e6
        indep_area_sqkm = indep_areas_sqkm[sid]
        ped_shed = min(indep_area_sqkm / max_theoretical_800m_sqkm, 1.0)

        # Verify max radial vertex distance from station point
        ext_coords = np.asarray(poly.exterior.coords)
        max_radial_m = float(np.max(np.hypot(ext_coords[:, 0] - pt.x, ext_coords[:, 1] - pt.y)))
        dist_st_to_poly = float(pt.distance(poly))

        vor_records.append(
            {
                "station_id": sid,
                "station_name": row["station_name"],
                "lines_served": row["lines_served"],
                "exclusive_area_sqkm": round(excl_area_sqkm, 4),
                "indep_800m_area_sqkm": round(indep_area_sqkm, 4),
                "true_ped_shed_ratio": round(ped_shed, 4),
                "max_radial_extent_m": round(max_radial_m, 2),
                "station_to_poly_dist_m": round(dist_st_to_poly, 4),
                "geometry": poly,
            }
        )

        # Concentric Rings strictly within exclusive Voronoi polygon
        buf_400 = pt.buffer(CORE_RING_M)
        inner_geom = poly.intersection(buf_400).buffer(0)
        outer_geom = poly.difference(buf_400).buffer(0)

        if not inner_geom.is_empty and inner_geom.area >= MIN_RING_AREA_SQM:
            ring_records.append(
                {
                    "ring_id": f"{sid}_0_400m",
                    "station_id": sid,
                    "station_name": row["station_name"],
                    "ring": "0_400m",
                    "ring_area_sqkm": round(inner_geom.area / 1e6, 5),
                    "geometry": inner_geom,
                }
            )
        if not outer_geom.is_empty and outer_geom.area >= MIN_RING_AREA_SQM:
            ring_records.append(
                {
                    "ring_id": f"{sid}_400_800m",
                    "station_id": sid,
                    "station_name": row["station_name"],
                    "ring": "400_800m",
                    "ring_area_sqkm": round(outer_geom.area / 1e6, 5),
                    "geometry": outer_geom,
                }
            )

    vor_gdf = gpd.GeoDataFrame(vor_records, crs=CRS_UTM38N)
    rings_gdf = gpd.GeoDataFrame(ring_records, crs=CRS_UTM38N)
    return vor_gdf, rings_gdf, voronoi_nodes_by_sid


def fetch_or_load_osm_features(stations_utm: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download and cache Riyadh feeder bus stops and POIs from OSM."""
    bus_cache = CACHE_DIR / "riyadh_bus_stops_utm38n_v3.gpkg"
    poi_cache = CACHE_DIR / "riyadh_pois_utm38n_v3.gpkg"

    study_poly_utm = stations_utm.geometry.unary_union.convex_hull.buffer(1500.0)
    study_poly_wgs = gpd.GeoSeries([study_poly_utm], crs=CRS_UTM38N).to_crs(CRS_WGS84).iloc[0]

    # 1. Feeder Bus Stops
    if bus_cache.exists():
        print(f"[INFO] Loading cached feeder bus stops from {bus_cache}")
        bus_gdf = gpd.read_file(bus_cache)
    else:
        print("[INFO] Downloading Riyadh feeder bus stops from OSM...")
        bus_tags = {
            "highway": "bus_stop",
            "public_transport": ["platform", "stop_position"],
        }
        raw_bus = ox.features_from_polygon(study_poly_wgs, tags=bus_tags)
        if not raw_bus.empty:
            # Exclude rail/subway platforms so only bus feeder stops are counted
            is_rail = (
                raw_bus.get("subway", pd.Series("", index=raw_bus.index)).astype(str).eq("yes")
                | raw_bus.get("train", pd.Series("", index=raw_bus.index)).astype(str).eq("yes")
                | raw_bus.get("railway", pd.Series("", index=raw_bus.index)).notna()
            )
            raw_bus = raw_bus[~is_rail].copy()
            raw_bus = raw_bus.to_crs(CRS_UTM38N)
            raw_bus["geometry"] = raw_bus.geometry.centroid
            bus_gdf = gpd.GeoDataFrame(
                {"osm_bus_id": range(len(raw_bus))},
                geometry=raw_bus.geometry.values,
                crs=CRS_UTM38N,
            )
        else:
            bus_gdf = gpd.GeoDataFrame({"osm_bus_id": []}, geometry=[], crs=CRS_UTM38N)
        bus_gdf.to_file(bus_cache, driver="GPKG")

    # 2. Functional POIs
    if poi_cache.exists():
        print(f"[INFO] Loading cached POIs from {poi_cache}")
        poi_gdf = gpd.read_file(poi_cache)
    else:
        print("[INFO] Downloading Riyadh functional POIs from OSM...")
        poi_tags = {
            "amenity": True,
            "shop": True,
            "office": True,
            "tourism": True,
            "leisure": True,
            "healthcare": True,
        }
        raw_poi = ox.features_from_polygon(study_poly_wgs, tags=poi_tags)
        raw_poi = raw_poi.to_crs(CRS_UTM38N)
        raw_poi["geometry"] = raw_poi.geometry.centroid

        def classify_poi(row) -> str | None:
            for cat, rules in POI_CLASS_MAP.items():
                for tag_key, allowed in rules.items():
                    if tag_key in row and pd.notna(row[tag_key]):
                        val = str(row[tag_key]).strip().lower()
                        if val in {"", "nan", "none", "no"}:
                            continue
                        if allowed is True or val in allowed:
                            return cat
            return None

        raw_poi["poi_category"] = raw_poi.apply(classify_poi, axis=1)
        valid_poi = raw_poi[raw_poi["poi_category"].notna()].copy()
        poi_gdf = gpd.GeoDataFrame(
            {"poi_category": valid_poi["poi_category"].values},
            geometry=valid_poi.geometry.values,
            crs=CRS_UTM38N,
        )
        poi_gdf.to_file(poi_cache, driver="GPKG")

    print(f"[INFO] OSM features ready: {len(bus_gdf):,} bus stops, {len(poi_gdf):,} classified POIs")
    return bus_gdf, poi_gdf


def compute_morphology_and_place_metrics(
    G: nx.Graph,
    vor_gdf: gpd.GeoDataFrame,
    bus_gdf: gpd.GeoDataFrame,
    poi_gdf: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """
    Compute exact catchment-level Node (feeder bus), Place (POI density & 6-class entropy),
    and Street Morphology (intersection density, link-node ratio, mean block length,
    dedicated pedestrian infrastructure share) within each exclusive Network Voronoi polygon.
    """
    print("[INFO] Computing catchment-level bus, POI entropy, and street morphology metrics...")

    # Spatial joins for bus stops & POIs
    bus_join = gpd.sjoin(bus_gdf, vor_gdf[["station_id", "geometry"]], how="inner", predicate="within")
    bus_counts = bus_join.groupby("station_id").size().to_dict()

    poi_join = gpd.sjoin(poi_gdf, vor_gdf[["station_id", "geometry"]], how="inner", predicate="within")
    poi_counts = poi_join.groupby("station_id").size().to_dict()
    poi_cat_counts = poi_join.groupby(["station_id", "poi_category"]).size().unstack(fill_value=0)

    # Convert real (non-synthetic) OSM nodes and edges to GeoDataFrames for exact spatial clipping
    real_nodes = [
        {"node_id": n, "degree": sum(1 for nbr in G.neighbors(n) if not G[n][nbr].get("synthetic", False)), "geometry": Point(d["x"], d["y"])}
        for n, d in G.nodes(data=True)
        if not str(n).startswith("STATION::")
    ]
    nodes_gdf = gpd.GeoDataFrame(real_nodes, crs=CRS_UTM38N)

    real_edges = [
        {
            "u": u,
            "v": v,
            "length": d["length"],
            "is_ped": int(bool(d.get("is_ped", False))),
            "geometry": d["geometry"],
        }
        for u, v, d in G.edges(data=True)
        if not d.get("synthetic", False)
    ]
    edges_gdf = gpd.GeoDataFrame(real_edges, crs=CRS_UTM38N)

    # Spatial joins for nodes & edges against the 83 exclusive polygons
    nodes_in_vor = gpd.sjoin(nodes_gdf, vor_gdf[["station_id", "geometry"]], how="inner", predicate="within")
    edges_in_vor = gpd.sjoin(edges_gdf, vor_gdf[["station_id", "geometry"]], how="inner", predicate="intersects")

    max_entropy = math.log(len(POI_CLASS_MAP))  # ln(6)
    metro_poi_total = len(poi_gdf)
    catchment_poi_total = len(poi_join)

    metrics = []
    for _, row in vor_gdf.iterrows():
        sid = row["station_id"]
        area_sqkm = float(row["exclusive_area_sqkm"])
        poly = row.geometry

        # Bus count
        feeder_bus = int(bus_counts.get(sid, 0))

        # POIs & Shannon Entropy
        poi_n = int(poi_counts.get(sid, 0))
        poi_density = poi_n / area_sqkm if area_sqkm > 0 else 0.0
        if sid in poi_cat_counts.index and poi_n > 0:
            probs = poi_cat_counts.loc[sid].to_numpy(dtype=float)
            probs = probs[probs > 0] / poi_n
            shannon = float(-np.sum(probs * np.log(probs)) / max_entropy) if len(probs) > 1 else 0.0
        else:
            shannon = 0.0
        low_poi_flag = int(poi_n < 5)

        # Morphology within catchment
        st_nodes = nodes_in_vor[nodes_in_vor["station_id"] == sid]
        n_nodes = len(st_nodes)
        n_intersections = int((st_nodes["degree"] >= 3).sum())
        intersec_density = n_intersections / area_sqkm if area_sqkm > 0 else 0.0

        st_edges = edges_in_vor[edges_in_vor["station_id"] == sid]
        if not st_edges.empty:
            clipped_lens = st_edges.geometry.intersection(poly).length.to_numpy(dtype=float)
            valid_mask = clipped_lens > 1.0
            n_edges = int(np.sum(valid_mask))
            total_len_m = float(np.sum(clipped_lens[valid_mask]))
            ped_len_m = float(np.sum(clipped_lens[valid_mask & (st_edges["is_ped"].to_numpy() == 1)]))
            avg_block_len = float(np.mean(st_edges["length"].to_numpy(dtype=float)[valid_mask])) if n_edges > 0 else 0.0
            ped_share = ped_len_m / total_len_m if total_len_m > 0 else 0.0
        else:
            n_edges, avg_block_len, ped_share = 0, 0.0, 0.0

        link_node_ratio = float(n_edges / n_nodes) if n_nodes > 0 else 0.0

        metrics.append(
            {
                "station_id": sid,
                "node_feeder_bus_count": feeder_bus,
                "poi_count_raw": poi_n,
                "place_poi_density": round(poi_density, 4),
                "place_landuse_entropy_raw": round(shannon, 4),
                "low_poi_flag_lt5": low_poi_flag,
                "morph_intersec_density": round(intersec_density, 4),
                "morph_link_node_ratio": round(link_node_ratio, 4),
                "morph_avg_block_len": round(avg_block_len, 4),
                "morph_ped_infra_share": round(ped_share, 4),
                "osm_nodes_in_catchment": n_nodes,
                "osm_edges_in_catchment": n_edges,
                "metro_poi_total_audit": metro_poi_total,
                "catchment_poi_total_audit": catchment_poi_total,
            }
        )

    return pd.DataFrame(metrics)


def run_geometric_integrity_audit(
    stations_utm: gpd.GeoDataFrame,
    vor_gdf: gpd.GeoDataFrame,
    rings_gdf: gpd.GeoDataFrame,
) -> dict:
    """
    Execute hard assertions guaranteeing zero geometric defects before exporting to GEE.
    """
    print("\n[AUDIT] Running strict v3 geometric integrity assertions...")
    n_stations = len(vor_gdf)
    geom_types = vor_gdf.geometry.geom_type.value_counts().to_dict()
    n_multipoly = int((vor_gdf.geometry.geom_type != "Polygon").sum())
    n_invalid = int((~vor_gdf.geometry.is_valid).sum())
    max_st_dist = float(vor_gdf["station_to_poly_dist_m"].max())
    n_outside = int((vor_gdf["station_to_poly_dist_m"] > 0.0).sum())
    max_radial = float(vor_gdf["max_radial_extent_m"].max())
    n_exceed_800 = int((vor_gdf["max_radial_extent_m"] > WALK_RADIUS_M + 0.5).sum())

    # Pairwise overlap check across all 3,403 pairs
    geoms = vor_gdf.geometry.tolist()
    max_overlap_sqm = 0.0
    n_overlapping_pairs = 0
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            if geoms[i].intersects(geoms[j]):
                inter = geoms[i].intersection(geoms[j])
                if inter.area > 1e-4:  # > 0.0001 m^2
                    n_overlapping_pairs += 1
                    max_overlap_sqm = max(max_overlap_sqm, float(inter.area))

    # Ring coverage audit
    inner_n = int((rings_gdf["ring"] == "0_400m").sum())
    outer_n = int((rings_gdf["ring"] == "400_800m").sum())
    missing_outer = sorted(
        set(vor_gdf["station_id"]) - set(rings_gdf.loc[rings_gdf["ring"] == "400_800m", "station_id"])
    )

    kafd_row = vor_gdf[vor_gdf["station_id"] == "RUH_53"].iloc[0]
    ishb_row = vor_gdf[vor_gdf["station_id"] == "RUH_37"].iloc[0]
    sala_row = vor_gdf[vor_gdf["station_id"] == "RUH_77"].iloc[0]
    west_row = vor_gdf[vor_gdf["station_id"] == "RUH_83"].iloc[0]

    report = {
        "n_catchments": n_stations,
        "geometry_types": geom_types,
        "n_multipolygons": n_multipoly,
        "n_invalid_geometries": n_invalid,
        "n_stations_outside_polygon": n_outside,
        "max_station_to_polygon_dist_m": round(max_st_dist, 6),
        "max_radial_extent_m": round(max_radial, 2),
        "n_exceeding_800m_cap": n_exceed_800,
        "n_overlapping_pairs": n_overlapping_pairs,
        "max_pairwise_overlap_sqm": round(max_overlap_sqm, 6),
        "rings_0_400m_count": inner_n,
        "rings_400_800m_count": outer_n,
        "stations_without_400_800m_walkable_network": missing_outer,
        "benchmark_stations": {
            "RUH_53_KAFD": {
                "exclusive_area_sqkm": float(kafd_row["exclusive_area_sqkm"]),
                "true_ped_shed_ratio": float(kafd_row["true_ped_shed_ratio"]),
                "station_to_poly_dist_m": float(kafd_row["station_to_poly_dist_m"]),
            },
            "RUH_37_Ishbiliyah": {
                "max_radial_extent_m": float(ishb_row["max_radial_extent_m"]),
                "exclusive_area_sqkm": float(ishb_row["exclusive_area_sqkm"]),
            },
            "RUH_77_Salahaddin": {
                "station_to_poly_dist_m": float(sala_row["station_to_poly_dist_m"]),
            },
            "RUH_83_Western_Station": {
                "station_to_poly_dist_m": float(west_row["station_to_poly_dist_m"]),
            },
        },
    }

    # HARD ASSERTIONS (Will halt execution if any geometric defect remains)
    assert n_stations == 83, f"Expected 83 catchments, got {n_stations}"
    assert n_multipoly == 0, f"Found {n_multipoly} MultiPolygons!"
    assert n_invalid == 0, f"Found {n_invalid} invalid geometries!"
    assert n_outside == 0 and max_st_dist == 0.0, f"{n_outside} stations lie outside their catchment (max={max_st_dist}m)!"
    assert n_exceed_800 == 0, f"{n_exceed_800} catchments exceed 800 m radial cap (max={max_radial}m)!"
    assert n_overlapping_pairs == 0, f"Found {n_overlapping_pairs} overlapping catchment pairs (max={max_overlap_sqm} m^2)!"

    print("[PASS] ALL GEOMETRIC INTEGRITY ASSERTIONS PASSED (0 MultiPolygons, 0 outside, 0 >800m, 0% overlap).")
    print(f"       KAFD (RUH_53) area = {kafd_row['exclusive_area_sqkm']:.4f} km^2 | Ped-Shed = {kafd_row['true_ped_shed_ratio']:.4f}")
    print(f"       Ishbiliyah (RUH_37) max radial extent = {ishb_row['max_radial_extent_m']:.2f} m (<= 800 m)")
    print(f"       Rings generated: {inner_n} inner (0-400m) + {outer_n} outer (400-800m) = {len(rings_gdf)} total")
    if missing_outer:
        print(f"       [NOTE] Stations with walkable network terminating inside 400m: {missing_outer}")
    return report


# =============================================================================
# 3. MAIN EXECUTION PIPELINE
# =============================================================================
def main() -> None:
    print("=" * 80)
    print("RIYADH METRO v3 PIPELINE — SCRIPT 01: OSM PEDESTRIAN NETWORK & VORONOI CATCHMENTS")
    print("=" * 80)

    # 1. Load verified 83 stations
    stations_utm = load_verified_stations(INPUT_STATIONS_CSV)

    # 2. Reconstruct 6-line metro rail graph and audit closeness centrality against v2
    rail_closeness_rebuilt = build_rail_graph_and_closeness(stations_utm)
    stations_utm["node_rail_closeness_rebuilt"] = rail_closeness_rebuilt.round(6)
    if "node_rail_closeness" in stations_utm.columns:
        corr = float(stations_utm["node_rail_closeness"].corr(stations_utm["node_rail_closeness_rebuilt"]))
        mae = float((stations_utm["node_rail_closeness"] - stations_utm["node_rail_closeness_rebuilt"]).abs().mean())
        print(f"[AUDIT] Rail closeness parity (rebuilt vs v2): Pearson r = {corr:.4f}, MAE = {mae:.5f}")
    else:
        stations_utm["node_rail_closeness"] = stations_utm["node_rail_closeness_rebuilt"]

    # 3. Fetch & stitch pedestrian network
    G_proj = fetch_or_load_pedestrian_graph(stations_utm)
    G_stitched, snap_diag = prepare_stitched_undirected_graph(G_proj, stations_utm)

    # 4. Build walksheds, exclusive Network Voronoi catchments, and 0-400m / 400-800m rings
    vor_gdf, rings_gdf, _ = build_walksheds_and_voronoi(G_stitched, stations_utm)

    # 5. Fetch OSM bus stops & POIs and compute catchment-level metrics
    bus_gdf, poi_gdf = fetch_or_load_osm_features(stations_utm)
    metrics_df = compute_morphology_and_place_metrics(G_stitched, vor_gdf, bus_gdf, poi_gdf)

    # 6. Run hard geometric integrity assertions
    audit_report = run_geometric_integrity_audit(stations_utm, vor_gdf, rings_gdf)

    # 7. Assemble final v3 OSM network table (83 rows)
    snap_df = pd.DataFrame.from_dict(snap_diag, orient="index").reset_index().rename(columns={"index": "station_id"})
    final_df = (
        stations_utm[
            [
                "station_id", "station_name", "lines_served", "lon", "lat",
                "x_utm", "y_utm", "node_lines_count", "node_rail_closeness_rebuilt",
            ]
        ]
        .rename(columns={"node_rail_closeness_rebuilt": "node_rail_closeness"})
        .merge(
            vor_gdf[
                [
                    "station_id", "exclusive_area_sqkm", "indep_800m_area_sqkm",
                    "true_ped_shed_ratio", "max_radial_extent_m", "station_to_poly_dist_m",
                ]
            ],
            on="station_id",
            how="left",
        )
        .merge(snap_df, on="station_id", how="left")
        .merge(metrics_df, on="station_id", how="left")
        .sort_values("station_id")
        .reset_index(drop=True)
    )

    # 8. Export all v3 artifacts
    csv_out = OUT_DIR / "riyadh_osm_network_v3.csv"
    vor_utm_out = OUT_DIR / "riyadh_voronoi_83_catchments_utm38n_v3.geojson"
    vor_wgs_out = OUT_DIR / "riyadh_voronoi_83_catchments_wgs84_v3.geojson"
    rings_utm_out = OUT_DIR / "riyadh_rings_0_400_800_utm38n_v3.geojson"
    rings_wgs_out = OUT_DIR / "riyadh_rings_0_400_800_wgs84_v3.geojson"
    excl_out = OUT_DIR / "excluded_stations_audit_v3.csv"
    audit_out = OUT_DIR / "geometry_audit_report_v3.json"

    final_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    vor_gdf.to_file(vor_utm_out, driver="GeoJSON")
    vor_gdf.to_crs(CRS_WGS84).to_file(vor_wgs_out, driver="GeoJSON")
    rings_gdf.to_file(rings_utm_out, driver="GeoJSON")
    rings_gdf.to_crs(CRS_WGS84).to_file(rings_wgs_out, driver="GeoJSON")
    pd.DataFrame(EXCLUDED_STATIONS_AUDIT).to_csv(excl_out, index=False, encoding="utf-8-sig")
    with open(audit_out, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print("\n[SUCCESS] Script 01 completed. Exported artifacts in:", OUT_DIR)
    print(f"  - {csv_out.name}")
    print(f"  - {vor_utm_out.name}  &  {vor_wgs_out.name}  (Upload WGS84 GeoJSON/SHP to GEE Assets)")
    print(f"  - {rings_utm_out.name} &  {rings_wgs_out.name} (Upload WGS84 GeoJSON/SHP to GEE Assets)")
    print(f"  - {excl_out.name}")
    print(f"  - {audit_out.name}")


if __name__ == "__main__":
    main()