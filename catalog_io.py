"""Load IMO-style earthquake catalog CSVs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_imo_catalog(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    col_time = next((c for c in df.columns if c.lower() in {"otime", "time", "datetime"}), None)
    if col_time is None:
        raise ValueError("Catalog must contain otime/time/datetime column.")

    col_lat = next((c for c in df.columns if c.lower() in {"lat", "latitude"}), None)
    col_lon = next((c for c in df.columns if c.lower() in {"lon", "long", "longitude"}), None)
    col_dep = next((c for c in df.columns if c.lower() in {"dep", "depth", "dypi"}), None)
    col_mag = next((c for c in df.columns if c.lower() in {"mag", "magnitude", "ml", "m"}), None)
    if not all([col_lat, col_lon, col_dep]):
        raise ValueError("Catalog must contain lat/lon/depth columns.")

    out = pd.DataFrame(
        {
            "otime": pd.to_datetime(df[col_time], utc=True, errors="coerce"),
            "lat": pd.to_numeric(df[col_lat], errors="coerce"),
            "lon": pd.to_numeric(df[col_lon], errors="coerce"),
            "dep": pd.to_numeric(df[col_dep], errors="coerce"),
            "mag": pd.to_numeric(df[col_mag], errors="coerce") if col_mag else 0.0,
        }
    )
    if "event_id" in df.columns:
        out["event_id"] = df["event_id"].astype(str)
    else:
        out["event_id"] = np.arange(len(df), dtype=int).astype(str)
    if "originating_system" in df.columns:
        out["originating_system"] = df["originating_system"].astype(str)
    else:
        out["originating_system"] = ""

    out = out.dropna(subset=["otime", "lat", "lon", "dep"]).copy()
    out["mag"] = out["mag"].fillna(0.0)
    out = out.sort_values("otime").drop_duplicates(subset=["event_id"], keep="first")
    return out.sort_values("otime").reset_index(drop=True)
