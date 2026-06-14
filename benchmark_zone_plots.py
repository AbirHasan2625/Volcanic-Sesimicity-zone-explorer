#!/usr/bin/env python3
"""
Benchmark zone clustering + log10(TR) histogram + RT density plot.

Saves PNGs under benchmark_output/ and prints wall-clock timings.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from cluster_core import (
    analyze_zone,
    compute_parent_links,
    indices_from_bbox,
    indices_in_polygon,
    load_catalog,
    norm_pdf,
)

HERE = Path(__file__).resolve().parent
DEFAULT_CATALOG = Path(__file__).resolve().parent / "data" / "sample_imo.csv"
OUT_DIR = HERE / "benchmark_output"


def _norm_pdf(x, mu, sigma):
    sigma = max(float(sigma), 1e-9)
    z = (x - float(mu)) / sigma
    return np.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def save_logtr_histogram(logtr: np.ndarray, gmm: dict, c_value: float, out_png: Path, bins: int = 120) -> None:
    xmin, xmax = float(np.min(logtr)), float(np.max(logtr))
    xs = np.linspace(xmin, xmax, 400)
    p1 = gmm["w1"] * _norm_pdf(xs, gmm["mu1"], gmm["sigma1"])
    p2 = gmm["w2"] * _norm_pdf(xs, gmm["mu2"], gmm["sigma2"])
    pm = p1 + p2

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(logtr, bins=bins, density=True, alpha=0.45, color="0.4", label="log10(TR)")
    ax.plot(xs, p1, "C0--", lw=2, label="Gaussian 1")
    ax.plot(xs, p2, "C1--", lw=2, label="Gaussian 2")
    ax.plot(xs, pm, "k-", lw=2, label="Mixture")
    ax.axvline(c_value, color="crimson", lw=2, label=f"c = {c_value:.4f}")
    ax.set_xlabel("log10(R_ij × T_ij)")
    ax.set_ylabel("Density")
    ax.set_title(f"log10(TR) histogram (n={len(logtr):,} links)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def save_rt_density(r_ij: np.ndarray, t_ij: np.ndarray, c_value: float, out_png: Path, bins: int = 100) -> None:
    valid = np.isfinite(r_ij) & np.isfinite(t_ij) & (r_ij > 0) & (t_ij > 0)
    log_r = np.log10(r_ij[valid])
    log_t = np.log10(t_ij[valid])
    if log_r.size < 5:
        raise ValueError("Too few valid links for RT plot")

    t_lo, t_hi = float(np.floor(np.min(log_t))), float(np.ceil(np.max(log_t)))
    r_lo, r_hi = float(np.floor(np.min(log_r))), float(np.ceil(np.max(log_r)))
    h, xedges, yedges = np.histogram2d(log_t, log_r, bins=bins, range=[[t_lo, t_hi], [r_lo, r_hi]], density=True)
    h = h.T
    h_plot = np.where(h > 0, h, np.nan)
    vals = h_plot[np.isfinite(h_plot)]
    vmin = float(np.percentile(vals, 5))
    vmax = float(np.percentile(vals, 99.5))
    if vmax <= vmin:
        vmax = vmin * 1.1

    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    im = ax.imshow(
        h_plot,
        origin="lower",
        extent=(xedges[0], xedges[-1], yedges[0], yedges[-1]),
        cmap="viridis",
        aspect="auto",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    xs = np.linspace(xedges[0], xedges[-1], 200)
    ax.plot(xs, c_value - xs, color="crimson", lw=2.5, label=f"log10(TR) = {c_value:.3f}")
    ax.set_xlabel("log10(T_ij) [years]")
    ax.set_ylabel("log10(R_ij)")
    ax.set_title(f"RT density (n links = {int(valid.sum()):,})")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Density")
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--max-zone-events", type=int, default=0, help="Cap zone size (0 = no cap)")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
                    default=[-17.0, -16.5, 64.0, 66.0])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    timings: list[tuple[str, float]] = []
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    catalog = load_catalog(args.catalog)
    timings.append(("load_catalog", time.perf_counter() - t0))
    print(f"Catalog: {len(catalog):,} events")

    lon_min, lon_max, lat_min, lat_max = args.bbox
    t0 = time.perf_counter()
    idx = indices_from_bbox(catalog, lon_min, lon_max, lat_min, lat_max)
    if args.max_zone_events > 0 and len(idx) > args.max_zone_events:
        idx = idx[: args.max_zone_events]
    df_zone = catalog.iloc[idx].copy()
    timings.append(("select_zone", time.perf_counter() - t0))
    print(f"Zone: {len(df_zone):,} events | bbox={args.bbox}")

    t0 = time.perf_counter()
    links = compute_parent_links(df_zone)
    timings.append(("compute_parent_links", time.perf_counter() - t0))

    t0 = time.perf_counter()
    analysis = analyze_zone(df_zone, c_value=links.c_auto, links=links)
    timings.append(("build_topology + stats", time.perf_counter() - t0))

    hist_png = OUT_DIR / f"logtr_hist_{len(df_zone)}ev.png"
    rt_png = OUT_DIR / f"rt_density_{len(df_zone)}ev.png"
    summary_txt = OUT_DIR / f"benchmark_{len(df_zone)}ev.txt"

    t0 = time.perf_counter()
    save_logtr_histogram(links.logtr, links.gmm_params, analysis.c_value, hist_png)
    timings.append(("save_logtr_histogram", time.perf_counter() - t0))

    t0 = time.perf_counter()
    save_rt_density(links.r_ij, links.t_ij, analysis.c_value, rt_png)
    timings.append(("save_rt_density", time.perf_counter() - t0))

    total = time.perf_counter() - t_total
    timings.append(("TOTAL", total))

    lines = [
        "IMO zone plot benchmark",
        f"catalog={args.catalog}",
        f"zone_events={len(df_zone):,}",
        f"bbox={args.bbox}",
        f"clusters={analysis.stats['n_clusters']:,}",
        f"c_auto={links.c_auto:.6f}",
        f"c_applied={analysis.c_value:.6f}",
        "",
        "Wall times (seconds):",
    ]
    for name, sec in timings:
        lines.append(f"  {name:28s} {sec:8.3f}s")
    lines += [
        "",
        f"logtr_histogram={hist_png}",
        f"rt_density={rt_png}",
    ]
    summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nSaved summary → {summary_txt}")


if __name__ == "__main__":
    main()
