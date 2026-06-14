"""
Zone-based Zaliapin–Ben-Zion clustering for the IMO interactive explorer.

Reuses the Flab clustering implementation (zb_best_parents, build_topology, GMM c-fit).
"""

from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from catalog_io import load_imo_catalog
from zb_clustering import (
    build_topology,
    fit_gmm2_logtr,
    times_to_year_float,
    zb_best_parents,
)


DEFAULT_ZB = {
    "b": 1.2,
    "d_f": 1.6,
    "q": 0.5,
    "t_cutoff": 5.0,
    "use_numba": True,
    "c_hist_bins": 120,
    "c_em_max_iter": 200,
}


@dataclass
class ZoneLinks:
    """Parent-link arrays for a time-sorted zone catalog (independent of c)."""

    parent_idx: np.ndarray
    r_ij: np.ndarray
    t_ij: np.ndarray
    tr: np.ndarray
    logtr: np.ndarray
    gmm_params: dict[str, float]
    c_auto: float


@dataclass
class ZoneAnalysis:
    tabular: pd.DataFrame
    links: ZoneLinks
    c_value: float
    stats: dict[str, Any] = field(default_factory=dict)


def load_catalog(csv_path: Path) -> pd.DataFrame:
    """Load raw or partially processed IMO catalog into a clean event table."""
    return load_imo_catalog(csv_path)


def subsample_for_display(df: pd.DataFrame, max_points: int = 40_000) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    step = max(1, len(df) // max_points)
    return df.iloc[::step].copy()


def parse_plotly_polygon(shape: dict) -> list[tuple[float, float]] | None:
    """Extract (lon, lat) vertices from a Plotly shape (path, rect, or x/y lists)."""
    if not shape:
        return None

    if shape.get("type") == "rect" or all(k in shape for k in ("x0", "x1", "y0", "y1")):
        try:
            x0, x1 = float(shape["x0"]), float(shape["x1"])
            y0, y1 = float(shape["y0"]), float(shape["y1"])
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        except (KeyError, TypeError, ValueError):
            pass

    path = shape.get("path")
    if path:
        pairs = re.findall(r"[-+]?\d*\.?\d+,[-+]?\d*\.?\d+", str(path))
        if len(pairs) >= 3:
            verts = []
            for pair in pairs:
                x_s, y_s = pair.split(",", 1)
                verts.append((float(x_s), float(y_s)))
            return verts

    xs = shape.get("x")
    ys = shape.get("y")
    if xs is not None and ys is not None:
        if isinstance(xs, (list, tuple)) and isinstance(ys, (list, tuple)):
            if len(xs) >= 3 and len(xs) == len(ys):
                return list(zip([float(x) for x in xs], [float(y) for y in ys]))
    return None


def merge_relayout_shapes(fig: dict, relayout: dict | None) -> dict:
    """Merge incremental Plotly relayout keys into figure layout.shapes."""
    fig = fig or {}
    layout = dict(fig.get("layout") or {})
    shapes = list(layout.get("shapes") or [])
    if isinstance(shapes, dict):
        shapes = [shapes]

    if relayout:
        if "shapes" in relayout:
            raw = relayout["shapes"]
            shapes = raw if isinstance(raw, list) else [raw]
        for key, val in relayout.items():
            if key.startswith("shapes[") and "]" in key:
                idx = int(key.split("[")[1].split("]")[0])
                field = key.split("].", 1)[-1] if "]." in key else key.split("]", 1)[-1].lstrip(".")
                while len(shapes) <= idx:
                    shapes.append({})
                if field:
                    shapes[idx][field] = val

    layout["shapes"] = shapes
    return {**fig, "layout": layout}


def polygon_from_figure(fig: dict, relayout: dict | None = None) -> list[tuple[float, float]] | None:
    """Read the most recent closed polygon from a Plotly figure dict."""
    fig = merge_relayout_shapes(fig, relayout) if relayout else (fig or {})
    if not fig:
        return None
    shapes = fig.get("layout", {}).get("shapes") or []
    if isinstance(shapes, dict):
        shapes = [shapes]
    for shape in reversed(shapes):
        poly = parse_plotly_polygon(shape)
        if poly:
            return poly
    return None


def zone_indices_from_figure(
    catalog: pd.DataFrame, fig: dict, relayout: dict | None = None
) -> np.ndarray:
    poly = polygon_from_figure(fig, relayout)
    if not poly:
        return np.array([], dtype=np.int64)
    return indices_in_polygon(catalog, poly)


def indices_in_polygon(df: pd.DataFrame, polygon_lonlat: list[tuple[float, float]]) -> np.ndarray:
    """Return row indices whose (lon, lat) fall inside the polygon."""
    if len(polygon_lonlat) < 3:
        return np.array([], dtype=np.int64)
    poly = MplPath(np.asarray(polygon_lonlat, dtype=float))
    pts = np.column_stack([df["lon"].to_numpy(float), df["lat"].to_numpy(float)])
    return np.where(poly.contains_points(pts))[0]


def indices_from_bbox(
    df: pd.DataFrame,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
) -> np.ndarray:
    """Return indices inside a lat/lon bounding box."""
    lo, hi = min(lon_min, lon_max), max(lon_min, lon_max)
    la, hb = min(lat_min, lat_max), max(lat_min, lat_max)
    mask = (
        (df["lon"].to_numpy(float) >= lo)
        & (df["lon"].to_numpy(float) <= hi)
        & (df["lat"].to_numpy(float) >= la)
        & (df["lat"].to_numpy(float) <= hb)
    )
    return np.where(mask)[0]


def indices_from_lasso(selected_points: list[dict], df_display: pd.DataFrame) -> np.ndarray:
    """Map Plotly lasso/box selected customdata indices back to catalog rows."""
    if not selected_points:
        return np.array([], dtype=np.int64)
    out: list[int] = []
    for pt in selected_points:
        custom = pt.get("customdata")
        if custom is None:
            continue
        if isinstance(custom, (list, tuple, np.ndarray)):
            out.append(int(custom[0]))
        else:
            out.append(int(custom))
    if not out:
        return np.array([], dtype=np.int64)
    return np.unique(np.asarray(out, dtype=np.int64))


def compute_parent_links(df_zone: pd.DataFrame, zb_params: dict | None = None) -> ZoneLinks:
    """Run ZB nearest-neighbor parent search on a time-sorted zone catalog."""
    p = {**DEFAULT_ZB, **(zb_params or {})}
    if len(df_zone) < 3:
        raise ValueError("Need at least 3 events in the selected zone.")

    df = df_zone.sort_values("otime").reset_index(drop=True)
    lat = df["lat"].to_numpy(dtype=np.float64)
    lon = df["lon"].to_numpy(dtype=np.float64)
    mag = df["mag"].to_numpy(dtype=np.float64)
    otime = df["otime"].to_numpy(dtype="datetime64[ns]")
    t_year = times_to_year_float(otime)

    parent_idx, r_ij, t_ij, tr = zb_best_parents(
        lat,
        lon,
        mag,
        t_year,
        float(p["t_cutoff"]),
        float(p["b"]),
        float(p["d_f"]),
        float(p["q"]),
        bool(p["use_numba"]),
    )

    finite_tr = tr[np.isfinite(tr) & (tr > 0)]
    if finite_tr.size < 20:
        raise ValueError("Too few valid TR links in zone to estimate c (need ≥ 20).")

    logtr = np.log10(finite_tr)
    c_auto, gmm_params = fit_gmm2_logtr(logtr, max_iter=int(p["c_em_max_iter"]))

    return ZoneLinks(
        parent_idx=parent_idx,
        r_ij=r_ij,
        t_ij=t_ij,
        tr=tr,
        logtr=logtr,
        gmm_params=gmm_params,
        c_auto=float(c_auto),
    )


def build_tabular_output(df_zone: pd.DataFrame, links: ZoneLinks, c_value: float) -> pd.DataFrame:
    """Build clustered CSV matching other volcanic-site tabular format."""
    df = df_zone.sort_values("otime").reset_index(drop=True)
    root, clust, _, _, mean_leaf_root = build_topology(links.parent_idx, links.tr, float(c_value))

    n = len(df)
    idx = np.arange(n, dtype=np.int64)
    parent_out = np.where(links.parent_idx < 0, -999, links.parent_idx).astype(np.int64)
    parent_out[0] = -999
    root[0] = True

    r_str, t_str, mean_leaf_out = [], [], []
    for i in range(n):
        if i == 0 or int(parent_out[i]) == -999 or not np.isfinite(links.r_ij[i]):
            r_str.append("")
            t_str.append("")
        else:
            r_str.append(repr(float(links.r_ij[i])))
            t_str.append(repr(float(links.t_ij[i])))

        if root[i]:
            v = mean_leaf_root[i]
            mean_leaf_out.append("" if not np.isfinite(v) else repr(float(v)))
        else:
            mean_leaf_out.append("")

    out = pd.DataFrame(
        {
            "otime": pd.to_datetime(df["otime"]).dt.strftime("%Y-%m-%d %H:%M:%S.%f"),
            "lat": df["lat"].to_numpy(float),
            "lon": df["lon"].to_numpy(float),
            "dep": df["dep"].to_numpy(float),
            "mag": df["mag"].to_numpy(float),
            "event_id": df["event_id"].astype(str) if "event_id" in df.columns else idx.astype(str),
            "originating_system": (
                df["originating_system"].astype(str) if "originating_system" in df.columns else ""
            ),
            "R_ij": r_str,
            "T_ij": t_str,
            "parent_idx": parent_out.astype(int),
            "idx": idx.astype(int),
            "Root": np.where(root, "TRUE", "FALSE"),
            "Mean_leaf_depth": mean_leaf_out,
            "clust_id": clust.astype(int),
        }
    )
    return out


def summarize_zone(tabular: pd.DataFrame) -> dict[str, Any]:
    ot = pd.to_datetime(tabular["otime"], errors="coerce", utc=True)
    clust = pd.to_numeric(tabular["clust_id"], errors="coerce").fillna(-1).astype(int)
    n_events = int(len(tabular))
    n_clusters = int(clust.nunique()) if n_events else 0

    tmin = ot.min()
    tmax = ot.max()
    dur_days = (tmax - tmin).total_seconds() / 86400.0 if pd.notna(tmin) and pd.notna(tmax) else float("nan")

    sizes = clust.value_counts().sort_values(ascending=False)
    top3 = []
    for rank, (cid, size) in enumerate(sizes.head(3).items(), start=1):
        mask = clust.to_numpy() == int(cid)
        times = ot[mask].dropna()
        top3.append(
            {
                "rank": rank,
                "clust_id": int(cid),
                "n_events": int(size),
                "start": times.min(),
                "end": times.max(),
            }
        )

    big = top3[0] if top3 else None
    return {
        "n_events": n_events,
        "n_clusters": n_clusters,
        "start": tmin,
        "end": tmax,
        "duration_days": dur_days,
        "biggest_cluster_id": big["clust_id"] if big else None,
        "biggest_cluster_n_events": big["n_events"] if big else 0,
        "biggest_cluster_start": big["start"] if big else None,
        "biggest_cluster_end": big["end"] if big else None,
        "top3": top3,
    }


def analyze_zone(
    df_zone: pd.DataFrame,
    c_value: float | None = None,
    links: ZoneLinks | None = None,
    zb_params: dict | None = None,
) -> ZoneAnalysis:
    """Full zone analysis: parent links (once) + topology at chosen c."""
    df = df_zone.sort_values("otime").reset_index(drop=True)
    zone_links = links or compute_parent_links(df, zb_params=zb_params)
    c_used = float(zone_links.c_auto if c_value is None else c_value)
    tabular = build_tabular_output(df, zone_links, c_used)
    stats = summarize_zone(tabular)
    stats["c_value"] = c_used
    stats["c_auto"] = zone_links.c_auto
    return ZoneAnalysis(tabular=tabular, links=zone_links, c_value=c_used, stats=stats)


def stats_for_store(stats: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe copy for dcc.Store (timestamps → ISO strings)."""
    out: dict[str, Any] = {}
    for key, val in stats.items():
        if key == "top3":
            out[key] = [
                {
                    **item,
                    "start": None if pd.isna(item.get("start")) else pd.Timestamp(item["start"]).isoformat(),
                    "end": None if pd.isna(item.get("end")) else pd.Timestamp(item["end"]).isoformat(),
                }
                for item in val
            ]
        elif isinstance(val, (pd.Timestamp,)):
            out[key] = None if pd.isna(val) else val.isoformat()
        else:
            out[key] = val
    return out


def norm_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-9)
    z = (x - float(mu)) / sigma
    return np.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))
