#!/usr/bin/env python3
"""
Interactive IMO zone explorer — Dash web app with PyGMT spatial maps.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback, ctx, dcc, html, no_update

from cluster_core import (
    ZoneLinks,
    analyze_zone,
    compute_parent_links,
    indices_from_bbox,
    indices_in_polygon,
    load_catalog,
    merge_relayout_shapes,
    norm_pdf,
    polygon_from_figure,
    stats_for_store,
    subsample_for_display,
    zone_indices_from_figure,
)
from gmt_maps import (
    compute_region,
    render_catalog_map,
    render_top3_map,
    render_zone_map,
)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DEFAULT_CATALOG = DATA_DIR / "sample_imo.csv"
# Optional: set env IMO_CATALOG_PATH to full 665k-event CSV on your machine
FULL_CATALOG_ENV = "IMO_CATALOG_PATH"
PILOT_CATALOG = DATA_DIR / "sample_imo.csv"
DEFAULT_EXPORT_DIR = HERE / "exports"

C_MIN = -12.0
C_MAX = -2.0

DRAWER_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "modeBarButtonsToAdd": ["drawclosedpath", "drawrect", "eraseshape"],
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

TABLE_STYLE = {"width": "100%", "borderCollapse": "collapse", "marginTop": "8px", "fontSize": "14px"}
TH_STYLE = {"border": "1px solid #ccc", "padding": "8px", "background": "#f0f4f8", "textAlign": "left"}
TD_STYLE = {"border": "1px solid #ddd", "padding": "8px"}


def _fmt_dt(ts) -> str:
    if ts is None or (isinstance(ts, float) and np.isnan(ts)):
        return "—"
    try:
        if pd.isna(ts):
            return "—"
    except (TypeError, ValueError):
        pass
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")


def _img_src(b64: str | None) -> str:
    return f"data:image/png;base64,{b64}" if b64 else ""


def _json_floats(d: dict) -> dict:
    return {k: float(v) for k, v in d.items()}


def catalog_banner(n_total: int, tmin, tmax, n_selected: int | None) -> html.Div:
    span = f"{_fmt_dt(tmin)} → {_fmt_dt(tmax)}"
    if n_selected is None:
        sel = "Selected in zone: draw a polygon below (or use bounding box), then click Analyze zone"
    elif n_selected == 0:
        sel = "Selected in zone: 0 events"
    else:
        sel = f"Selected in zone: {n_selected:,} events ({100.0 * n_selected / max(n_total, 1):.2f}%)"
    return html.Div(
        [
            html.Div(
                [
                    html.Strong(f"Total catalog events: {n_total:,}", style={"fontSize": "16px"}),
                    html.Span(f"  |  Time span: {span}", style={"marginLeft": "12px"}),
                ]
            ),
            html.Div(sel, style={"marginTop": "6px", "fontSize": "15px"}),
        ],
        style={
            "padding": "12px 16px",
            "background": "#e8f0fe",
            "border": "1px solid #b8d0f0",
            "borderRadius": "6px",
            "marginBottom": "12px",
        },
    )


def make_drawer_figure(
    region: list[float],
    display_df: pd.DataFrame,
    n_total: int,
    n_selected: int | None = None,
    shapes: list | None = None,
) -> go.Figure:
    """Plotly zone selector with legend showing captured events."""
    lon0, lon1, lat0, lat1 = region
    mag = display_df["mag"].to_numpy(float)
    size = np.clip(3.0 + mag * 1.5, 2.0, 10.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=display_df["lon"],
            y=display_df["lat"],
            mode="markers",
            marker=dict(size=size, color="rgba(231,76,60,0.4)", line=dict(width=0)),
            name="catalog (subsampled view)",
            hovertemplate="lon=%{x:.4f}<br>lat=%{y:.4f}<extra></extra>",
        )
    )

    if n_selected is None:
        legend = f"Catalog total: {n_total:,} events — draw polygon/rectangle to select zone"
    else:
        pct = 100.0 * n_selected / max(n_total, 1)
        legend = f"Zone captured: {n_selected:,} / {n_total:,} events ({pct:.2f}%)"

    fig.update_layout(
        title="Zone selector — draw closed polygon or rectangle (toolbar)",
        annotations=[
            dict(
                text=legend,
                xref="paper",
                yref="paper",
                x=0.01,
                y=0.99,
                xanchor="left",
                yanchor="top",
                showarrow=False,
                font=dict(size=13, color="#111"),
                bgcolor="rgba(255,255,255,0.92)",
                bordercolor="#DC143C",
                borderwidth=2,
                borderpad=6,
            )
        ],
        xaxis=dict(range=[lon0, lon1], title="Longitude", showgrid=True, gridcolor="rgba(0,0,0,0.08)"),
        yaxis=dict(
            range=[lat0, lat1],
            scaleanchor="x",
            scaleratio=1,
            title="Latitude",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.08)",
        ),
        dragmode="drawclosedpath",
        newshape=dict(line_color="#DC143C", fillcolor="rgba(220,20,60,0.15)", line_width=2),
        height=500,
        margin=dict(l=50, r=20, t=50, b=50),
        uirevision="drawer",
        shapes=shapes or [],
    )
    return fig


def make_logtr_figure(logtr: np.ndarray, gmm: dict, c_value: float, bins: int = 120) -> go.Figure:
    xmin, xmax = float(np.min(logtr)), float(np.max(logtr))
    xs = np.linspace(xmin, xmax, 400)
    p1 = gmm["w1"] * norm_pdf(xs, gmm["mu1"], gmm["sigma1"])
    p2 = gmm["w2"] * norm_pdf(xs, gmm["mu2"], gmm["sigma2"])
    pm = p1 + p2

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=logtr, histnorm="probability density", nbinsx=bins, opacity=0.45))
    fig.add_trace(go.Scatter(x=xs, y=p1, mode="lines", name="Gaussian 1", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=p2, mode="lines", name="Gaussian 2", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=pm, mode="lines", name="Mixture", line=dict(width=2)))
    fig.add_vline(x=c_value, line_color="crimson", line_width=3, annotation_text=f"c = {c_value:.3f}")
    fig.update_layout(
        title=f"log10(TR) density histogram (n={len(logtr):,} links)",
        xaxis_title="log10(R_ij × T_ij)",
        yaxis_title="Density",
        height=420,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    return fig


def make_rt_figure(r_ij: np.ndarray, t_ij: np.ndarray, c_value: float, bins: int = 100) -> go.Figure:
    valid = np.isfinite(r_ij) & np.isfinite(t_ij) & (r_ij > 0) & (t_ij > 0)
    log_r = np.log10(r_ij[valid])
    log_t = np.log10(t_ij[valid])
    if log_r.size < 5:
        return go.Figure().update_layout(title="RT plot — too few valid links in zone", height=420)

    fig = go.Figure(
        data=go.Histogram2d(
            x=log_t, y=log_r, nbinsx=bins, nbinsy=bins, colorscale="Viridis", colorbar=dict(title="Density")
        )
    )
    xs = np.linspace(float(np.min(log_t)), float(np.max(log_t)), 200)
    fig.add_trace(
        go.Scatter(x=xs, y=c_value - xs, mode="lines", line=dict(color="crimson", width=2.5), name=f"c={c_value:.3f}")
    )
    fig.update_layout(
        title=f"RT density (n links = {int(valid.sum()):,})",
        xaxis_title="log10(T_ij) [years]",
        yaxis_title="log10(R_ij)",
        height=420,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    return fig


def summary_table(stats: dict, n_total: int) -> html.Div:
    n_sel = int(stats.get("n_events", 0))
    rows = [
        ("Total catalog events", f"{n_total:,}"),
        ("Events in selected zone", f"{n_sel:,} ({100.0 * n_sel / max(n_total, 1):.2f}%)"),
        ("Clusters formed", f"{stats.get('n_clusters', 0):,}"),
        ("Zone start", _fmt_dt(stats.get("start"))),
        ("Zone end", _fmt_dt(stats.get("end"))),
        ("c (auto GMM)", f"{stats.get('c_auto', float('nan')):.4f}"),
        ("c (applied)", f"{stats.get('c_value', float('nan')):.4f}"),
        ("Largest cluster ID", str(stats.get("biggest_cluster_id", "—"))),
        ("Largest cluster events", f"{stats.get('biggest_cluster_n_events', 0):,}"),
        ("Largest cluster start", _fmt_dt(stats.get("biggest_cluster_start"))),
        ("Largest cluster end", _fmt_dt(stats.get("biggest_cluster_end"))),
    ]
    for t in stats.get("top3", []):
        rows.append(
            (f"Top #{t['rank']} (id {t['clust_id']})", f"{t['n_events']:,} — {_fmt_dt(t['start'])} → {_fmt_dt(t['end'])}")
        )
    return html.Div(
        [
            html.H4("Zone analysis summary"),
            html.Table(
                [html.Tbody([html.Tr([html.Th(k, style=TH_STYLE), html.Td(v, style=TD_STYLE)]) for k, v in rows])],
                style=TABLE_STYLE,
            ),
        ],
        style={"margin": "16px 0", "padding": "12px", "background": "#fafafa", "border": "1px solid #ddd"},
    )


def _links_payload(links: ZoneLinks) -> dict:
    return {
        "parent_idx": links.parent_idx.tolist(),
        "r_ij": [None if not np.isfinite(v) else float(v) for v in links.r_ij],
        "t_ij": [None if not np.isfinite(v) else float(v) for v in links.t_ij],
        "tr": [None if not np.isfinite(v) else float(v) for v in links.tr],
        "logtr": links.logtr.tolist(),
    }


def _links_from_json(links_json: dict, gmm_json: dict) -> ZoneLinks:
    def _arr(key, dtype=float):
        raw = links_json[key]
        if dtype is float:
            return np.array([np.nan if v is None else v for v in raw], dtype=float)
        return np.array(raw, dtype=dtype)

    gmm = {k: v for k, v in gmm_json.items() if k != "c_auto"}
    return ZoneLinks(
        parent_idx=_arr("parent_idx", dtype=np.int64),
        r_ij=_arr("r_ij"),
        t_ij=_arr("t_ij"),
        tr=_arr("tr"),
        logtr=np.array(links_json["logtr"], dtype=float),
        gmm_params=gmm,
        c_auto=float(gmm_json.get("c_auto", -6.0)),
    )


def _resolve_zone_indices(catalog, figure, relayout, zone_indices, bbox):
    """Stored selection → bbox inputs → polygon from figure."""
    if zone_indices:
        idx = np.asarray(zone_indices, dtype=np.int64)
        if idx.size > 0:
            return idx, "stored"

    if bbox and all(v is not None for v in bbox.values()):
        idx = indices_from_bbox(
            catalog, float(bbox["lon_min"]), float(bbox["lon_max"]), float(bbox["lat_min"]), float(bbox["lat_max"])
        )
        if idx.size > 0:
            return idx, "bbox"

    fig = merge_relayout_shapes(figure, relayout)
    idx = zone_indices_from_figure(catalog, fig, relayout)
    if idx.size > 0:
        return idx, "polygon"

    return np.array([], dtype=np.int64), "none"


def create_app(catalog_path: Path, export_dir: Path) -> Dash:
    print(f"Loading catalog: {catalog_path}")
    catalog = load_catalog(catalog_path)
    n_total = len(catalog)
    tmin = pd.to_datetime(catalog["otime"], utc=True).min()
    tmax = pd.to_datetime(catalog["otime"], utc=True).max()
    print(f"Catalog: {n_total:,} events | {_fmt_dt(tmin)} → {_fmt_dt(tmax)}")

    display_df = subsample_for_display(catalog, max_points=25_000)
    region = compute_region(catalog)

    print("Rendering GMT catalog map (1–3 min for full catalog) …")
    title = f"IMO Iceland {int(tmin.year)}–{int(tmax.year)}"
    gmt_b64, region = render_catalog_map(catalog, title=title, region=region, n_total=n_total)
    print("GMT map ready.")

    app = Dash(__name__, suppress_callback_exceptions=True)
    app.title = "IMO Zone Explorer"

    app.layout = html.Div(
        [
            html.H2("IMO interactive zone clustering"),
            html.P(
                "Full raw IMO catalog on a PyGMT map (red dots). "
                "Draw a polygon on the selector map below, or enter a bounding box, then Analyze zone."
            ),
            html.Div([html.B("Catalog file: "), html.Code(str(catalog_path))]),
            html.Div(id="event-count-banner", children=catalog_banner(n_total, tmin, tmax, None)),
            html.H4("GMT catalog map"),
            html.Img(id="gmt-catalog-img", src=_img_src(gmt_b64), style={"width": "100%", "maxWidth": "1200px", "border": "1px solid #ccc"}),
            html.P(
                f"GMT map plots all {n_total:,} events as red dots (may take a few minutes on first load). "
                "Analysis uses every event inside your zone.",
                style={"fontSize": "0.9em", "color": "#555"},
            ),
            dcc.Store(id="catalog-meta", data={"n_total": n_total, "region": region, "tmin": str(tmin), "tmax": str(tmax)}),
            dcc.Store(id="zone-indices"),
            dcc.Store(id="zone-polygon"),
            dcc.Store(id="last-relayout"),
            dcc.Store(id="links-json"),
            dcc.Store(id="gmm-json"),
            dcc.Store(id="analysis-stats"),
            dcc.Store(id="tabular-json"),
            dcc.Store(id="pending-gmt"),
            dcc.Graph(
                id="zone-drawer",
                figure=make_drawer_figure(region, display_df, n_total),
                config=DRAWER_CONFIG,
            ),
            html.Div(
                [
                    html.Label("Or bounding box: "),
                    dcc.Input(id="bbox-lon-min", type="number", placeholder="lon min", style={"width": "100px"}),
                    dcc.Input(id="bbox-lon-max", type="number", placeholder="lon max", style={"width": "100px", "marginLeft": "6px"}),
                    dcc.Input(id="bbox-lat-min", type="number", placeholder="lat min", style={"width": "100px", "marginLeft": "6px"}),
                    dcc.Input(id="bbox-lat-max", type="number", placeholder="lat max", style={"width": "100px", "marginLeft": "6px"}),
                    html.Button("Apply bounding box", id="btn-bbox", n_clicks=0, style={"marginLeft": "10px"}),
                ],
                style={"margin": "8px 0"},
            ),
            html.Div(
                [
                    html.Button("Analyze zone", id="btn-analyze", n_clicks=0, style={"fontWeight": "600", "fontSize": "15px"}),
                    html.Button("Clear polygon", id="btn-clear", n_clicks=0, style={"marginLeft": "10px"}),
                    html.Span(id="zone-status", style={"marginLeft": "16px", "fontStyle": "italic"}),
                ],
                style={"margin": "12px 0"},
            ),
            dcc.Loading(id="loading-plots", type="default", children=html.Div(id="summary-panel")),
            html.Div(
                [
                    html.Div(
                        [
                            dcc.Graph(
                                id="logtr-plot",
                                figure=go.Figure().update_layout(
                                    title="log10(TR) histogram — appears after Analyze zone", height=420
                                ),
                            ),
                            html.Label("c value (drag slider after analysis)", style={"fontWeight": "600"}),
                            dcc.Slider(
                                id="c-slider", min=C_MIN, max=C_MAX, step=0.01, value=-6.2,
                                tooltip={"always_visible": True},
                            ),
                        ],
                        style={"width": "49%", "display": "inline-block", "verticalAlign": "top"},
                    ),
                    html.Div(
                        [
                            dcc.Graph(
                                id="rt-plot",
                                figure=go.Figure().update_layout(
                                    title="RT density plot — appears after Analyze zone", height=420
                                ),
                            )
                        ],
                        style={"width": "49%", "display": "inline-block", "verticalAlign": "top"},
                    ),
                ]
            ),
            dcc.Loading(
                id="loading-gmt",
                type="default",
                children=html.Div(
                    [
                        html.H4("Zone events (GMT)"),
                        html.Img(id="gmt-zone-img", style={"width": "100%", "maxWidth": "1100px", "border": "1px solid #ccc"}),
                        html.H4("Top 3 clusters (GMT)"),
                        html.Img(id="gmt-top3-img", style={"width": "100%", "maxWidth": "1100px", "border": "1px solid #ccc"}),
                    ]
                ),
            ),
            html.Div(
                [
                    dcc.Input(id="export-stem", type="text", value="imo_zone_export", style={"width": "240px"}),
                    html.Button("Save zone CSV", id="btn-save", n_clicks=0, style={"marginLeft": "10px"}),
                    html.Span(id="save-status", style={"marginLeft": "12px"}),
                ],
                style={"margin": "20px 0"},
            ),
        ],
        style={"maxWidth": "1400px", "margin": "0 auto", "padding": "16px", "fontFamily": "system-ui, sans-serif"},
    )

    @callback(
        Output("last-relayout", "data"),
        Input("zone-drawer", "relayoutData"),
        prevent_initial_call=True,
    )
    def store_relayout(relayout):
        return relayout

    @callback(
        Output("zone-indices", "data"),
        Output("zone-polygon", "data"),
        Output("zone-drawer", "figure", allow_duplicate=True),
        Output("event-count-banner", "children", allow_duplicate=True),
        Output("zone-status", "children", allow_duplicate=True),
        Input("zone-drawer", "relayoutData"),
        Input("btn-clear", "n_clicks"),
        Input("btn-bbox", "n_clicks"),
        State("zone-drawer", "figure"),
        State("bbox-lon-min", "value"),
        State("bbox-lon-max", "value"),
        State("bbox-lat-min", "value"),
        State("bbox-lat-max", "value"),
        prevent_initial_call=True,
    )
    def on_zone_change(relayout, _clear, _bbox, figure, lon_min, lon_max, lat_min, lat_max):
        if ctx.triggered_id == "btn-clear":
            return (
                None,
                None,
                make_drawer_figure(region, display_df, n_total),
                catalog_banner(n_total, tmin, tmax, None),
                "Polygon cleared.",
            )

        if ctx.triggered_id == "btn-bbox":
            if None in (lon_min, lon_max, lat_min, lat_max):
                return no_update, no_update, no_update, no_update, "Enter all four bounding-box values."
            idx = indices_from_bbox(catalog, float(lon_min), float(lon_max), float(lat_min), float(lat_max))
            n_sel = int(len(idx))
            return (
                idx.tolist(),
                None,
                make_drawer_figure(region, display_df, n_total, n_sel),
                catalog_banner(n_total, tmin, tmax, n_sel),
                f"Bounding box: {n_sel:,} events — click Analyze zone.",
            )

        fig = merge_relayout_shapes(figure, relayout)
        poly = polygon_from_figure(fig, relayout)
        if not poly:
            return no_update, no_update, no_update, no_update, no_update

        idx = indices_in_polygon(catalog, poly)
        n_sel = int(len(idx))
        shapes = fig.get("layout", {}).get("shapes") or []
        return (
            idx.tolist(),
            poly,
            make_drawer_figure(region, display_df, n_total, n_sel, shapes=shapes),
            catalog_banner(n_total, tmin, tmax, n_sel),
            f"Polygon: {n_sel:,} events — click Analyze zone.",
        )

    @callback(
        Output("links-json", "data"),
        Output("gmm-json", "data"),
        Output("c-slider", "value"),
        Output("c-slider", "min"),
        Output("c-slider", "max"),
        Output("logtr-plot", "figure"),
        Output("rt-plot", "figure"),
        Output("summary-panel", "children"),
        Output("analysis-stats", "data"),
        Output("tabular-json", "data"),
        Output("pending-gmt", "data"),
        Output("zone-status", "children"),
        Output("event-count-banner", "children", allow_duplicate=True),
        Input("btn-analyze", "n_clicks"),
        State("zone-drawer", "figure"),
        State("last-relayout", "data"),
        State("zone-indices", "data"),
        State("zone-polygon", "data"),
        State("bbox-lon-min", "value"),
        State("bbox-lon-max", "value"),
        State("bbox-lat-min", "value"),
        State("bbox-lat-max", "value"),
        prevent_initial_call=True,
    )
    def run_analysis(_n, figure, relayout, zone_indices, zone_polygon, lon_min, lon_max, lat_min, lat_max):
        bbox = {"lon_min": lon_min, "lon_max": lon_max, "lat_min": lat_min, "lat_max": lat_max}
        idx_arr, method = _resolve_zone_indices(catalog, figure, relayout, zone_indices, bbox)

        if idx_arr.size == 0:
            msg = (
                "No events in zone. Draw a polygon/rectangle on the selector map, "
                "OR enter lon/lat bounds and click Analyze (bbox is read automatically)."
            )
            return (no_update,) * 11 + (msg, catalog_banner(n_total, tmin, tmax, 0))

        poly = zone_polygon or polygon_from_figure(merge_relayout_shapes(figure, relayout), relayout)
        df_zone = catalog.iloc[idx_arr].copy()
        n_sel = len(df_zone)
        print(f"[analyze] method={method} zone_events={n_sel:,}")

        if n_sel > 50_000:
            print(f"[analyze] WARNING: large zone ({n_sel:,} events) — may take several minutes")

        try:
            print("[analyze] computing parent links …")
            links = compute_parent_links(df_zone)
            print(f"[analyze] c_auto={links.c_auto:.4f}")
            analysis = analyze_zone(df_zone, c_value=links.c_auto, links=links)
            stats = analysis.stats
            stats["n_total_catalog"] = n_total
            stats["n_selected"] = n_sel

            logtr_fig = make_logtr_figure(links.logtr, links.gmm_params, analysis.c_value)
            rt_fig = make_rt_figure(links.r_ij, links.t_ij, analysis.c_value)
            gmm_store = {**_json_floats(links.gmm_params), "c_auto": float(links.c_auto)}

            slider_min = float(max(C_MIN, links.c_auto - 2.0))
            slider_max = float(min(C_MAX, links.c_auto + 2.0))
            print(f"[analyze] plots ready — {stats['n_clusters']:,} clusters; GMT maps rendering next …")

            pending = {
                "idx": idx_arr.tolist(),
                "poly": poly,
                "n_sel": n_sel,
                "top3": stats_for_store(stats).get("top3", []),
                "tabular": analysis.tabular.to_json(orient="split", date_format="iso"),
            }

            return (
                _links_payload(links),
                gmm_store,
                analysis.c_value,
                slider_min,
                slider_max,
                logtr_fig,
                rt_fig,
                summary_table(stats, n_total),
                stats_for_store(stats),
                analysis.tabular.to_json(orient="split", date_format="iso"),
                pending,
                f"Plots ready ({method}): {stats['n_clusters']:,} clusters from {n_sel:,} events. GMT maps loading …",
                catalog_banner(n_total, tmin, tmax, n_sel),
            )
        except Exception as exc:
            print(traceback.format_exc())
            err = html.Div([html.H4("Analysis error", style={"color": "crimson"}), html.Pre(str(exc))])
            return (
                no_update, no_update, no_update, no_update, no_update,
                go.Figure().update_layout(title=str(exc), height=420),
                go.Figure().update_layout(title=str(exc), height=420),
                err, no_update, no_update, no_update,
                f"Error: {exc}",
                catalog_banner(n_total, tmin, tmax, n_sel),
            )

    @callback(
        Output("gmt-zone-img", "src"),
        Output("gmt-top3-img", "src"),
        Input("pending-gmt", "data"),
        prevent_initial_call=True,
    )
    def render_gmt_maps(pending):
        if not pending:
            return no_update, no_update
        idx = np.asarray(pending["idx"], dtype=np.int64)
        df_zone = catalog.iloc[idx].copy()
        tabular = pd.read_json(pending["tabular"], orient="split")
        poly = pending.get("poly")
        n_sel = pending.get("n_sel", len(df_zone))
        top3 = pending.get("top3", [])
        print("[gmt] rendering zone + top3 maps …")
        zone_b64 = render_zone_map(df_zone, title=f"Zone: {n_sel:,} of {n_total:,} events", polygon=poly)
        top3_b64 = render_top3_map(tabular, top3)
        return _img_src(zone_b64), _img_src(top3_b64)

    @callback(
        Output("logtr-plot", "figure", allow_duplicate=True),
        Output("rt-plot", "figure", allow_duplicate=True),
        Output("summary-panel", "children", allow_duplicate=True),
        Output("analysis-stats", "data", allow_duplicate=True),
        Output("tabular-json", "data", allow_duplicate=True),
        Output("gmt-top3-img", "src", allow_duplicate=True),
        Input("c-slider", "value"),
        State("zone-indices", "data"),
        State("links-json", "data"),
        State("gmm-json", "data"),
        State("catalog-meta", "data"),
        prevent_initial_call=True,
    )
    def update_c(c_value, zone_indices, links_json, gmm_json, meta):
        if not zone_indices or not links_json or c_value is None:
            return (no_update,) * 6

        idx = np.asarray(zone_indices, dtype=np.int64)
        df_zone = catalog.iloc[idx].copy()
        links = _links_from_json(links_json, gmm_json)
        analysis = analyze_zone(df_zone, c_value=float(c_value), links=links)
        stats = analysis.stats
        n_tot = meta.get("n_total", n_total)
        top3_b64 = render_top3_map(analysis.tabular, stats["top3"], title=f"Top 3 (c={float(c_value):.3f})")
        return (
            make_logtr_figure(links.logtr, links.gmm_params, float(c_value)),
            make_rt_figure(links.r_ij, links.t_ij, float(c_value)),
            summary_table(stats, n_tot),
            stats_for_store(stats),
            analysis.tabular.to_json(orient="split", date_format="iso"),
            _img_src(top3_b64),
        )

    @callback(
        Output("save-status", "children"),
        Input("btn-save", "n_clicks"),
        State("tabular-json", "data"),
        State("export-stem", "value"),
        State("analysis-stats", "data"),
        prevent_initial_call=True,
    )
    def save_csv(_n, tabular_json, stem, stats):
        if not tabular_json:
            return "Run analysis first."
        df = pd.read_json(tabular_json, orient="split")
        export_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w\-]+", "_", (stem or "imo_zone_export").strip())[:80]
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        n_ev = stats.get("n_events", len(df)) if stats else len(df)
        out = export_dir / f"{safe}_{n_ev}ev_{ts}.csv"
        df.to_csv(out, index=False)
        return f"Saved {len(df):,} rows → {out}"

    return app


def main():
    ap = argparse.ArgumentParser(description="IMO interactive zone clustering explorer")
    ap.add_argument("--catalog", type=Path, default=None, help="Catalog CSV path")
    ap.add_argument("--pilot", action="store_true", help="Use small 2015 pilot catalog (testing only)")
    ap.add_argument("--clustered", action="store_true", help="Use pre-clustered imo.csv instead of raw")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    args = ap.parse_args()

    if args.pilot:
        catalog = PILOT_CATALOG
    elif args.clustered:
        catalog = args.catalog or DEFAULT_CATALOG
    elif args.catalog:
        catalog = args.catalog
    elif os.environ.get(FULL_CATALOG_ENV):
        catalog = Path(os.environ[FULL_CATALOG_ENV])
    else:
        catalog = DEFAULT_CATALOG

    if not catalog.exists():
        raise SystemExit(f"Catalog not found: {catalog}")

    print(f"Using catalog: {catalog}")
    if args.pilot:
        print("Using bundled sample catalog (same as default). Use --catalog or IMO_CATALOG_PATH for full data.")

    app = create_app(catalog, args.export_dir)
    print(f"Open http://{args.host}:{args.port}/")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
