"""
PyGMT spatial maps for the IMO interactive explorer.

Style matches v09_diffusion_v05style/plot_centroid_gmt.py (relief + coast + mag-scaled events).
"""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pygmt

MAP_EVENT_MAG_SCALE = 0.018
MAP_EVENT_SIZE_MIN = 0.012
MAP_EVENT_SIZE_MAX = 0.07

MAP_W_CM = 16.0
MAP_H_CM = 12.0
# Plot every event on the catalog map (no subsampling cap).
MAX_ZONE_MAP_EVENTS = 200_000

CLUSTER_GMT_COLORS = ("#E74C3C", "#3498DB", "#27AE60")
ZONE_OUTLINE = "2.5p,#DC143C"
ZONE_FILL = "#DC143C@15"


def _fill_relief_nans(grid):
    arr = np.asarray(grid.values, dtype=float)
    finite = arr[np.isfinite(arr)]
    fill_val = float(np.nanmedian(finite)) if finite.size else 0.0
    try:
        return pygmt.grdfill(grid, constant=fill_val)
    except Exception:
        return grid


def _make_relief_cpt(grid):
    arr = np.asarray(grid.values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        gmin, gmax = 0.0, 2000.0
    else:
        gmin = float(np.percentile(finite, 3))
        gmax = float(np.percentile(finite, 97))
        if gmax - gmin < 80:
            gmax = gmin + 500.0
    inc = max((gmax - gmin) / 80.0, 5.0)
    pygmt.makecpt(cmap="geo", series=[gmin, gmax, inc], continuous=True)


def compute_region(df: pd.DataFrame, pad_frac: float = 0.04, min_pad: float = 0.05) -> list[float]:
    lon = pd.to_numeric(df["lon"], errors="coerce").dropna()
    lat = pd.to_numeric(df["lat"], errors="coerce").dropna()
    if lon.empty or lat.empty:
        return [-20.0, -15.0, 63.0, 67.0]
    lon_min, lon_max = float(lon.min()), float(lon.max())
    lat_min, lat_max = float(lat.min()), float(lat.max())
    dx = max(lon_max - lon_min, 1e-6)
    dy = max(lat_max - lat_min, 1e-6)
    pad_lon = max(dx * pad_frac, min_pad)
    pad_lat = max(dy * pad_frac, min_pad)
    return [lon_min - pad_lon, lon_max + pad_lon, lat_min - pad_lat, lat_max + pad_lat]


def _size_from_mag(mag_array) -> np.ndarray:
    mag = np.asarray(mag_array, dtype=float)
    mag = np.where(np.isfinite(mag), mag, 0.5)
    sizes = MAP_EVENT_MAG_SCALE * (10.0 ** (mag / 2.0))
    return np.clip(sizes, MAP_EVENT_SIZE_MIN, MAP_EVENT_SIZE_MAX)


def _subsample_events(df: pd.DataFrame, max_n: int) -> pd.DataFrame:
    if len(df) <= max_n:
        return df
    return df.sample(n=max_n, random_state=42).copy()


def _prepare_plot_df(df: pd.DataFrame, *, cap: int | None = None) -> pd.DataFrame:
    """Prepare events for GMT plotting. cap=None plots every event."""
    out = df.dropna(subset=["lon", "lat"]).copy()
    out["_mag"] = pd.to_numeric(out["mag"], errors="coerce").fillna(0.5)
    if cap is not None and len(out) > cap:
        print(f"  [gmt] subsampling {len(out):,} → {cap:,} events for map")
        out = _subsample_events(out, cap)
    return out


def _plot_red_events(fig, ev: pd.DataFrame, *, size_scale: float = 1.0) -> None:
    if ev.empty:
        return
    lon = ev["lon"].to_numpy(float)
    lat = ev["lat"].to_numpy(float)
    mag = ev["_mag"].to_numpy(float)
    sizes = MAP_EVENT_MAG_SCALE * size_scale * (10.0 ** (mag / 2.0))
    sizes = np.clip(sizes, MAP_EVENT_SIZE_MIN * size_scale, MAP_EVENT_SIZE_MAX * size_scale)
    # Chunk very large layers so GMT stays responsive
    chunk = 150_000
    for start in range(0, len(lon), chunk):
        sl = slice(start, start + chunk)
        fig.plot(
            x=lon[sl],
            y=lat[sl],
            size=sizes[sl],
            style="cc",
            fill="#E74C3C",
            pen="0.05p,#8B0000",
            transparency=35,
        )


def _load_relief(region: list[float], resolution: str = "15s"):
    grid = pygmt.datasets.load_earth_relief(resolution=resolution, region=region)
    return _fill_relief_nans(grid), resolution


def _plot_colored_events(fig, ev: pd.DataFrame, color: str) -> None:
    if ev.empty:
        return
    lon = ev["lon"].to_numpy(float)
    lat = ev["lat"].to_numpy(float)
    sizes = _size_from_mag(ev["_mag"].to_numpy(float))
    fig.plot(
        x=lon,
        y=lat,
        size=sizes,
        style="cc",
        fill=color,
        pen="0.1p,black",
        transparency=28,
    )


def _draw_polygon(fig, polygon: Sequence[tuple[float, float]] | None) -> None:
    if not polygon or len(polygon) < 3:
        return
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    fig.plot(x=xs + [xs[0]], y=ys + [ys[0]], pen=ZONE_OUTLINE, close=True)
    fig.plot(
        x=xs + [xs[0]],
        y=ys + [ys[0]],
        fill=ZONE_FILL,
        pen=ZONE_OUTLINE,
        close=True,
    )


def _fig_to_b64(fig: pygmt.Figure, dpi: int = 200) -> str:
    """Save GMT figure to PNG and return base64 (PyGMT needs a file path)."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        out = Path(tmp.name)
    try:
        fig.savefig(out, dpi=dpi, crop=True, transparent=False)
        return base64.b64encode(out.read_bytes()).decode("ascii")
    finally:
        out.unlink(missing_ok=True)


def render_catalog_map(
    df: pd.DataFrame,
    *,
    title: str = "IMO catalog — all events",
    region: list[float] | None = None,
    polygon: Sequence[tuple[float, float]] | None = None,
    highlight: pd.DataFrame | None = None,
    relief: str = "15s",
    n_total: int | None = None,
) -> tuple[str, list[float]]:
    """GMT map of catalog events; returns (base64 PNG, region)."""
    region = region or compute_region(df)
    n_catalog = n_total if n_total is not None else len(df)
    ev = _prepare_plot_df(df, cap=None)
    n_plot = len(ev)
    # Smaller symbols when plotting the full catalog
    size_scale = 0.35 if n_plot > 200_000 else (0.55 if n_plot > 50_000 else 1.0)
    grid, res_used = _load_relief(region, relief)

    map_title = f"{title} — {n_plot:,} events"

    fig = pygmt.Figure()
    fig.basemap(region=region, projection=f"M{MAP_W_CM}c", frame=["af", f"+t{map_title}"])
    _make_relief_cpt(grid)
    fig.grdimage(grid=grid, cmap=True, shading="+a-45+nt1", transparency=40)
    fig.coast(shorelines="0.35p,black", borders=["2/0.25p,gray40,--"], resolution="i")
    print(f"  [gmt] plotting {n_plot:,} red events …")
    _plot_red_events(fig, ev, size_scale=size_scale)
    _draw_polygon(fig, polygon)
    if highlight is not None and len(highlight):
        _plot_colored_events(fig, _prepare_plot_df(highlight), "#E74C3C")
    print(f"  [gmt] catalog map ({res_used}, plotted={len(ev):,}, catalog={n_catalog:,})")
    return _fig_to_b64(fig), region


def render_zone_map(
    df_zone: pd.DataFrame,
    *,
    title: str,
    region: list[float] | None = None,
    polygon: Sequence[tuple[float, float]] | None = None,
    relief: str = "15s",
) -> str:
    """GMT map zoomed to zone events."""
    region = region or compute_region(df_zone, pad_frac=0.08, min_pad=0.02)
    ev = _prepare_plot_df(df_zone, cap=MAX_ZONE_MAP_EVENTS)
    grid, _ = _load_relief(region, relief)

    fig = pygmt.Figure()
    fig.basemap(region=region, projection=f"M{MAP_W_CM}c", frame=["af", f"+t{title}"])
    _make_relief_cpt(grid)
    fig.grdimage(grid=grid, cmap=True, shading="+a-45+nt1", transparency=35)
    fig.coast(shorelines="0.35p,black", borders=["2/0.25p,gray40,--"], resolution="i")
    _draw_polygon(fig, polygon)
    _plot_colored_events(fig, ev, "#E74C3C")
    return _fig_to_b64(fig)


def render_top3_map(
    tabular: pd.DataFrame,
    top3: list[dict],
    *,
    title: str = "Top 3 largest clusters",
    region: list[float] | None = None,
    relief: str = "15s",
) -> str:
    """GMT map with top-3 clusters color-coded."""
    if not top3:
        fig = pygmt.Figure()
        fig.basemap(region=[-1, 1, -1, 1], projection="M10c", frame=True)
        fig.text(x=0, y=0, text="No clusters", font="14p,Helvetica-Bold")
        return _fig_to_b64(fig)

    region = region or compute_region(tabular, pad_frac=0.06, min_pad=0.02)
    grid, _ = _load_relief(region, relief)

    fig = pygmt.Figure()
    fig.basemap(region=region, projection=f"M{MAP_W_CM}c", frame=["af", f"+t{title}"])
    _make_relief_cpt(grid)
    fig.grdimage(grid=grid, cmap=True, shading="+a-45+nt1", transparency=35)
    fig.coast(shorelines="0.35p,black", borders=["2/0.25p,gray40,--"], resolution="i")

    clust = tabular["clust_id"].astype(int)
    for i, info in enumerate(top3[:3]):
        cid = int(info["clust_id"])
        sub = tabular[clust == cid].copy()
        sub["_mag"] = pd.to_numeric(sub["mag"], errors="coerce").fillna(0.5)
        color = CLUSTER_GMT_COLORS[i % len(CLUSTER_GMT_COLORS)]
        _plot_colored_events(fig, sub, color)
        # cluster label at centroid
        if len(sub):
            fig.text(
                x=float(sub["lon"].mean()),
                y=float(sub["lat"].mean()),
                text=f"#{info['rank']} (n={info['n_events']})",
                font="9p,Helvetica-Bold,black",
                justify="CM",
                fill="white@40",
                pen="0.2p,black",
            )

    return _fig_to_b64(fig)
