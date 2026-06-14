"""
Zaliapin–Ben-Zion nearest-neighbor clustering (vendored for standalone repo).

Algorithm reference: Zaliapin & Ben-Zion (2013) nearest-neighbor earthquake topology.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


def _norm_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-9)
    z = (x - float(mu)) / sigma
    return np.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def fit_gmm2_logtr(logtr: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> tuple[float, dict[str, float]]:
    """
    Fit a 2-component 1D Gaussian mixture (EM) to log10(TR).
    Returns (c_opt, params), where c_opt is the intersection between components.
    """
    x = np.asarray(logtr, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        raise ValueError("Need at least 20 finite log10(TR) values to estimate c automatically.")

    x = np.sort(x)
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    s0 = max((q75 - q25) / 1.349, np.std(x), 1e-3)

    # Initialize with separated means.
    mu1 = float(q25)
    mu2 = float(q75)
    s1 = float(s0)
    s2 = float(s0)
    w1 = 0.5
    w2 = 0.5
    prev_ll = -np.inf

    for _ in range(max_iter):
        p1 = w1 * _norm_pdf(x, mu1, s1)
        p2 = w2 * _norm_pdf(x, mu2, s2)
        den = np.maximum(p1 + p2, 1e-300)
        r1 = p1 / den
        r2 = p2 / den

        n1 = np.sum(r1)
        n2 = np.sum(r2)
        w1 = float(n1 / x.size)
        w2 = float(n2 / x.size)
        mu1 = float(np.sum(r1 * x) / max(n1, 1e-12))
        mu2 = float(np.sum(r2 * x) / max(n2, 1e-12))
        s1 = float(np.sqrt(np.sum(r1 * (x - mu1) ** 2) / max(n1, 1e-12)))
        s2 = float(np.sqrt(np.sum(r2 * (x - mu2) ** 2) / max(n2, 1e-12)))
        s1 = max(s1, 1e-4)
        s2 = max(s2, 1e-4)

        ll = float(np.sum(np.log(den)))
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    # Order components by mean.
    if mu1 > mu2:
        mu1, mu2 = mu2, mu1
        s1, s2 = s2, s1
        w1, w2 = w2, w1

    # Solve w1*N1(x) = w2*N2(x)
    # a*x^2 + b*x + c0 = 0
    invs1 = 1.0 / (s1 * s1)
    invs2 = 1.0 / (s2 * s2)
    a = -0.5 * invs1 + 0.5 * invs2
    b = mu1 * invs1 - mu2 * invs2
    c0 = (
        -0.5 * mu1 * mu1 * invs1
        + 0.5 * mu2 * mu2 * invs2
        + math.log(max(w1, 1e-300) / max(s1, 1e-12))
        - math.log(max(w2, 1e-300) / max(s2, 1e-12))
    )

    if abs(a) < 1e-12:
        c_opt = -c0 / max(b, 1e-12)
    else:
        disc = b * b - 4.0 * a * c0
        if disc < 0:
            # fallback to midpoint if no real intersection due to numerical issues
            c_opt = 0.5 * (mu1 + mu2)
        else:
            rdisc = math.sqrt(disc)
            x1 = (-b + rdisc) / (2.0 * a)
            x2 = (-b - rdisc) / (2.0 * a)
            lo, hi = mu1, mu2
            between = [z for z in (x1, x2) if lo <= z <= hi]
            if between:
                c_opt = float(between[0])
            else:
                c_opt = float(x1 if abs(x1 - 0.5 * (lo + hi)) < abs(x2 - 0.5 * (lo + hi)) else x2)

    params = {
        "w1": float(w1),
        "w2": float(w2),
        "mu1": float(mu1),
        "mu2": float(mu2),
        "sigma1": float(s1),
        "sigma2": float(s2),
    }
    return float(c_opt), params
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))
def times_to_year_float(otime: np.ndarray) -> np.ndarray:
    """Seconds since epoch / (365.25 d) — differences equal Δt in Julian years."""
    epoch = np.datetime64("1970-01-01T00:00:00", "ns")
    dt_s = (otime.astype("datetime64[ns]") - epoch) / np.timedelta64(1, "s")
    return dt_s.astype(np.float64) / (365.25 * 86400.0)


if _HAS_NUMBA:

    @njit(cache=True)
    def _zb_best_parents_numba(
        lat: np.ndarray,
        lon: np.ndarray,
        mag: np.ndarray,
        t_year: np.ndarray,
        starts: np.ndarray,
        t_cutoff: float,
        b: float,
        d_f: float,
        q: float,
        parent_idx: np.ndarray,
        r_out: np.ndarray,
        t_out: np.ndarray,
        tr_out: np.ndarray,
    ) -> None:
        n = lat.shape[0]
        for j in range(1, n):
            tj = t_year[j]
            best_i = -1
            best_tr = 1e300
            start = int(starts[j])
            if start < 0:
                start = 0
            for i in range(start, j):
                dt = tj - t_year[i]
                if dt <= 0.0 or dt > t_cutoff:
                    continue
                lat_i = lat[i]
                lon_i = lon[i]
                lat_j = lat[j]
                lon_j = lon[j]
                p1 = math.radians(lat_i)
                p2 = math.radians(lat_j)
                dphi = math.radians(lat_j - lat_i)
                dl = math.radians(lon_j - lon_i)
                a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
                r_km = 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))
                T_ij = dt * 10.0 ** (-q * b * mag[i])
                R_ij = (r_km**d_f) * 10.0 ** (-(1.0 - q) * b * mag[i])
                tr = T_ij * R_ij
                if tr < best_tr:
                    best_tr = tr
                    best_i = i
                    r_out[j] = R_ij
                    t_out[j] = T_ij
                    tr_out[j] = tr
            parent_idx[j] = best_i


def zb_best_parents_python(
    lat: np.ndarray,
    lon: np.ndarray,
    mag: np.ndarray,
    t_year: np.ndarray,
    starts: np.ndarray,
    t_cutoff: float,
    b: float,
    d_f: float,
    q: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(lat)
    parent_idx = np.full(n, -1, dtype=np.int64)
    r_out = np.full(n, np.nan)
    t_out = np.full(n, np.nan)
    tr_out = np.full(n, np.nan)
    for j in range(1, n):
        tj = t_year[j]
        best_i = -1
        best_tr = np.inf
        start = int(starts[j])
        for i in range(start, j):
            dt = tj - t_year[i]
            if dt <= 0.0 or dt > t_cutoff:
                continue
            r_km = _haversine_km(lat[i], lon[i], lat[j], lon[j])
            T_ij = dt * 10.0 ** (-q * b * mag[i])
            R_ij = (r_km**d_f) * 10.0 ** (-(1.0 - q) * b * mag[i])
            tr = T_ij * R_ij
            if tr < best_tr:
                best_tr = tr
                best_i = i
                r_out[j] = R_ij
                t_out[j] = T_ij
                tr_out[j] = tr
        parent_idx[j] = best_i
    return parent_idx, r_out, t_out, tr_out


def zb_best_parents(
    lat: np.ndarray,
    lon: np.ndarray,
    mag: np.ndarray,
    t_year: np.ndarray,
    t_cutoff: float,
    b: float,
    d_f: float,
    q: float,
    use_numba: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(lat)
    parent_idx = np.full(n, -1, dtype=np.int64)
    r_out = np.full(n, np.nan)
    t_out = np.full(n, np.nan)
    tr_out = np.full(n, np.nan)
    idx = np.arange(n, dtype=np.int64)
    starts = np.empty(n, dtype=np.int64)
    for j in range(n):
        starts[j] = int(np.searchsorted(t_year, t_year[j] - t_cutoff, side="left"))
    starts = np.maximum(starts, 0)
    starts = np.minimum(starts, np.maximum(idx - 1, 0))
    if use_numba and _HAS_NUMBA:
        _zb_best_parents_numba(
            lat, lon, mag, t_year, starts, t_cutoff, b, d_f, q, parent_idx, r_out, t_out, tr_out
        )
        return parent_idx, r_out, t_out, tr_out
    return zb_best_parents_python(lat, lon, mag, t_year, starts, t_cutoff, b, d_f, q)


def build_topology(
    parent_idx: np.ndarray,
    tr: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns Root (bool), clust_id, leaf_depth, is_leaf (bool), mean_leaf_depth_root (float nan for non-roots).
    First row (idx 0): forced root, parent -999 handled outside.
    """
    n = len(parent_idx)
    root = np.zeros(n, dtype=bool)
    clust = np.full(n, -1, dtype=np.int64)
    leaf_depth = np.zeros(n, dtype=np.int64)
    n_children = np.zeros(n, dtype=np.int64)

    clust_id_next = 0
    root[0] = True
    clust[0] = clust_id_next
    clust_id_next += 1

    for j in range(1, n):
        p = int(parent_idx[j])
        if p < 0:
            root[j] = True
            clust[j] = clust_id_next
            clust_id_next += 1
            leaf_depth[j] = 0
            continue
        tr_j = tr[j]
        # Guard log10: TR can be <= 0 for edge cases (e.g., near-identical hypocenters),
        # and those should be treated as non-linkable/root events in this topology step.
        if (not np.isfinite(tr_j)) or (tr_j <= 0.0):
            root[j] = True
            clust[j] = clust_id_next
            clust_id_next += 1
            leaf_depth[j] = 0
            continue
        if math.log10(tr_j) > c:
            root[j] = True
            clust[j] = clust_id_next
            clust_id_next += 1
            leaf_depth[j] = 0
        else:
            root[j] = False
            leaf_depth[j] = leaf_depth[p] + 1
            n_children[p] += 1
            rj = j
            while not root[rj]:
                rj = int(parent_idx[rj])
            clust[j] = clust[rj]

    is_leaf = n_children == 0
    mean_leaf = np.full(n, np.nan)
    for r in range(n):
        if not root[r]:
            continue
        cid = clust[r]
        depths = leaf_depth[(clust == cid) & is_leaf]
        if len(depths) == 0:
            mean_leaf[r] = np.nan
        else:
            mean_leaf[r] = float(np.mean(depths))

    return root, clust, leaf_depth, is_leaf, mean_leaf
