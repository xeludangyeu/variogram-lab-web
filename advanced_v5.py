# -*- coding: utf-8 -*-
"""VARIOGRAM LAB V5 advanced diagnostics and spatial search helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from variogram_core import fit_all, _metric_coords


def directional_range_summary(directions: dict, weight_mode: str = "Không trọng số") -> dict:
    """Fit each experimental direction and summarize approximate geometric anisotropy.

    Only bounded models provide a finite effective range. The result is a
    diagnostic estimate from the sampled azimuths, not a substitute for a
    jointly fitted anisotropic covariance model.
    """
    rows = []
    for azimuth, table in (directions or {}).items():
        label = f"{float(azimuth):g}°" if isinstance(azimuth, (int, float, np.number)) else str(azimuth)
        try:
            candidates = fit_all(table, weight_mode)
            bounded = [f for f in candidates if f.range_ is not None and
                       f.model in ("Spherical", "Exponential", "Gaussian", "Matern 3/2", "Matern 5/2")]
            if not bounded:
                rows.append({
                    "Direction": label, "Azimuth (°)": float(azimuth) if isinstance(azimuth, (int, float, np.number)) else np.nan,
                    "Selected model": "—", "Effective range": np.nan, "Sill": np.nan,
                    "R²": np.nan, "Objective": np.nan, "Lags": int(table["used_for_fit"].sum()),
                    "Pairs": int(table.loc[table["used_for_fit"], "pairs"].sum()),
                    "Status": "No finite range identified"
                })
                continue
            best = bounded[0]
            rows.append({
                "Direction": label,
                "Azimuth (°)": float(azimuth) if isinstance(azimuth, (int, float, np.number)) else np.nan,
                "Selected model": best.model, "Effective range": best.range_,
                "Sill": best.sill, "R²": best.r2, "Objective": best.objective,
                "Lags": best.n_lags, "Pairs": best.n_pairs,
                "Status": best.warning or "Finite range candidate"
            })
        except Exception as exc:
            rows.append({
                "Direction": label,
                "Azimuth (°)": float(azimuth) if isinstance(azimuth, (int, float, np.number)) else np.nan,
                "Selected model": "—", "Effective range": np.nan, "Sill": np.nan,
                "R²": np.nan, "Objective": np.nan, "Lags": 0, "Pairs": 0,
                "Status": str(exc)
            })

    table = pd.DataFrame(rows)
    horizontal = table[np.isfinite(table["Azimuth (°)"]) & np.isfinite(table["Effective range"])] if len(table) else table
    result = {
        "table": table,
        "major_azimuth": None,
        "major_range": None,
        "minor_range": None,
        "minor_major_ratio": None,
        "note": "Insufficient directional fits to estimate a horizontal range ratio."
    }
    if len(horizontal) >= 2:
        major = horizontal.loc[horizontal["Effective range"].idxmax()]
        minor = horizontal.loc[horizontal["Effective range"].idxmin()]
        major_range = float(major["Effective range"])
        minor_range = float(minor["Effective range"])
        result.update({
            "major_azimuth": float(major["Azimuth (°)"]) % 180.0,
            "major_range": major_range,
            "minor_range": minor_range,
            "minor_major_ratio": float(np.clip(minor_range / major_range, 1e-6, 1.0)) if major_range > 0 else None,
            "note": (
                "Approximate geometric anisotropy from the sampled horizontal azimuths. "
                "The azimuth resolution is limited by the directional angles that were calculated."
            )
        })
    return result


def balanced_neighbor_search(
    coords: np.ndarray,
    target: np.ndarray,
    *,
    k: int = 12,
    radius: float | None = None,
    vertical_scale: float = 1.0,
    anisotropy_azimuth: float | None = None,
    anisotropy_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a sector-balanced neighborhood ordered by distance.

    1D uses two half-spaces, 2D uses eight compass sectors, and 3D uses eight
    coordinate octants. Distances are measured in the same effective metric
    used by anisotropic kriging.
    """
    coords = np.asarray(coords, dtype=float)
    target = np.asarray(target, dtype=float).reshape(-1)
    if coords.ndim != 2 or coords.shape[1] not in (1, 2, 3) or len(target) != coords.shape[1]:
        raise ValueError("Tọa độ mục tiêu phải có cùng số chiều với dữ liệu.")
    if not 1 <= int(k) <= len(coords):
        raise ValueError("Số lân cận k không hợp lệ.")
    if radius is not None and (not np.isfinite(radius) or radius <= 0):
        raise ValueError("Search radius phải > 0 hoặc để trống.")
    metric_coords = _metric_coords(coords, vertical_scale, anisotropy_azimuth, anisotropy_ratio)
    metric_target = _metric_coords(target.reshape(1, -1), vertical_scale, anisotropy_azimuth, anisotropy_ratio)[0]
    delta = metric_coords - metric_target
    distances = np.linalg.norm(delta, axis=1)
    valid = np.isfinite(distances)
    if radius is not None:
        valid &= distances <= float(radius)
    candidate_ids = np.flatnonzero(valid)
    if not len(candidate_ids):
        return np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=object)

    if coords.shape[1] == 1:
        sectors = np.where(delta[:, 0] >= 0, "Right / +", "Left / −")
        sector_order = ["Right / +", "Left / −"]
    elif coords.shape[1] == 2:
        az = np.degrees(np.arctan2(delta[:, 0], delta[:, 1])) % 360.0
        sector_id = (np.floor((az + 22.5) / 45.0).astype(int) % 8)
        sector_names = np.array(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], dtype=object)
        sectors = sector_names[sector_id]
        sector_order = sector_names.tolist()
    else:
        dx, dy, dz = delta.T
        sector_id = (dx >= 0).astype(int) + 2 * (dy >= 0).astype(int) + 4 * (dz >= 0).astype(int)
        sector_names = np.array([
            "W/S/Down", "E/S/Down", "W/N/Down", "E/N/Down",
            "W/S/Up", "E/S/Up", "W/N/Up", "E/N/Up"
        ], dtype=object)
        sectors = sector_names[sector_id]
        sector_order = sector_names.tolist()

    queues = {}
    for sector in sector_order:
        ids = candidate_ids[sectors[candidate_ids] == sector]
        if len(ids):
            queues[sector] = ids[np.argsort(distances[ids])].tolist()

    selected = []
    selected_sectors = []
    while len(selected) < min(int(k), len(candidate_ids)) and queues:
        active = [name for name, ids in queues.items() if ids]
        if not active:
            break
        active.sort(key=lambda name: distances[queues[name][0]])
        for name in active:
            if len(selected) >= int(k):
                break
            selected.append(queues[name].pop(0))
            selected_sectors.append(name)

    ids = np.asarray(selected, dtype=int)
    d = distances[ids]
    order = np.argsort(d)
    return ids[order], d[order], np.asarray(selected_sectors, dtype=object)[order]


def data_quality_summary(coords: np.ndarray, values: np.ndarray) -> dict:
    """Compact, transparent QC indicators; no sample is silently removed."""
    coords = np.asarray(coords, dtype=float)
    values = np.asarray(values, dtype=float)
    q1, q3 = np.percentile(values, [25, 75])
    iqr = float(q3 - q1)
    low, high = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    unique = len(np.unique(coords, axis=0))
    return {
        "samples": int(len(values)),
        "duplicate_coordinate_records": int(len(values) - unique),
        "unique_locations": int(unique),
        "iqr_outlier_count": int(np.sum((values < low) | (values > high))),
        "q1": float(q1), "median": float(np.median(values)), "q3": float(q3),
        "iqr_lower_fence": low, "iqr_upper_fence": high,
        "minimum": float(np.min(values)), "maximum": float(np.max(values)),
        "mean": mean, "standard_deviation": std,
        "coefficient_of_variation": float(std / abs(mean)) if abs(mean) > 1e-15 else np.nan,
        "note": "IQR outliers are flags for review only; no samples are deleted."
    }
