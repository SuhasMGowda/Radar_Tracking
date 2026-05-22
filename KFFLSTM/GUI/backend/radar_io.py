"""
Shared radar CSV I/O utilities for KFFLSTM.

Expected CSV schema:
    time, range, azimuth, elevation

Angles are radians everywhere in KFFLSTM.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np


REQUIRED_COLUMNS = ("time", "range", "azimuth", "elevation")


@dataclass(frozen=True)
class SphericalSequence:
    time: np.ndarray
    spherical: np.ndarray  # shape (T, 3) = [range, azimuth_rad, elevation_rad]
    cartesian: np.ndarray  # shape (T, 3) = [x, y, z]


def wrap_azimuth_rad(azimuth_rad: np.ndarray | float) -> np.ndarray:
    """Wrap azimuth to [0, 2*pi) radians."""
    return np.mod(azimuth_rad, 2.0 * np.pi)


def circular_diff_rad(a_rad: np.ndarray, b_rad: np.ndarray) -> np.ndarray:
    """Shortest signed angular difference in radians in [-pi, pi)."""
    return np.arctan2(np.sin(a_rad - b_rad), np.cos(a_rad - b_rad))


def cross_correlation_lag_samples(
    reference: np.ndarray,
    estimate: np.ndarray,
) -> int:
    """Estimate integer sample lag from cross-correlation."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    est = np.asarray(estimate, dtype=np.float64).reshape(-1)
    n = min(ref.shape[0], est.shape[0])
    if n < 2:
        return 0

    ref = ref[:n]
    est = est[:n]
    ref_centered = ref - np.mean(ref)
    est_centered = est - np.mean(est)

    if np.linalg.norm(ref_centered) < 1e-12 or np.linalg.norm(est_centered) < 1e-12:
        return 0

    corr = np.correlate(ref_centered, est_centered, mode="full")
    lags = np.arange(-n + 1, n)
    return int(lags[int(np.argmax(corr))])


def spherical_to_cartesian(
    range_val: np.ndarray,
    azimuth_rad: np.ndarray,
    elevation_rad: np.ndarray,
) -> np.ndarray:
    x = range_val * np.cos(elevation_rad) * np.cos(azimuth_rad)
    y = range_val * np.cos(elevation_rad) * np.sin(azimuth_rad)
    z = range_val * np.sin(elevation_rad)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def cartesian_to_spherical(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    range_val = np.sqrt(x**2 + y**2 + z**2)
    azimuth = wrap_azimuth_rad(np.arctan2(y, x))
    elevation = np.arcsin(np.divide(z, range_val + 1e-12))
    return np.stack([range_val, azimuth, elevation], axis=-1).astype(np.float32)


def assert_matching_time(
    time_a: np.ndarray,
    time_b: np.ndarray,
    name_a: str,
    name_b: str,
    atol: float = 1e-6,
) -> None:
    if time_a.shape != time_b.shape:
        raise ValueError(
            f"Time length mismatch between '{name_a}' and '{name_b}': "
            f"{time_a.shape[0]} vs {time_b.shape[0]}"
        )
    if not np.allclose(time_a, time_b, atol=atol, rtol=0.0):
        raise ValueError(
            f"Time mismatch between '{name_a}' and '{name_b}'. "
            "Both files must share identical time values."
        )


def _as_float(value: str, col: str, line_no: int, path: str) -> float:
    try:
        val = float(value)
    except Exception as exc:
        raise ValueError(
            f"Non-numeric value for column '{col}' at line {line_no} in '{path}'."
        ) from exc
    if not np.isfinite(val):
        raise ValueError(
            f"Non-finite value for column '{col}' at line {line_no} in '{path}'."
        )
    return val


def _validate_time_monotonic(time_values: np.ndarray, path: str) -> None:
    if np.any(np.diff(time_values) <= 0):
        raise ValueError(f"Column 'time' must be strictly increasing in '{path}'.")


def _validate_columns(fieldnames: Iterable[str] | None, path: str) -> dict[str, str]:
    cols = {c.strip().lower(): c for c in (fieldnames or [])}
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        raise ValueError(
            f"CSV '{path}' must contain columns {REQUIRED_COLUMNS}. "
            f"Missing: {missing}. Found: {list(cols.keys())}"
        )
    return cols


def load_spherical_csv(path: str) -> SphericalSequence:
    """Load a radians-based radar CSV and compute Cartesian coordinates."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: '{path}'")

    times = []
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        cols = _validate_columns(reader.fieldnames, path)
        for i, row in enumerate(reader, start=2):
            t = _as_float(row[cols["time"]], "time", i, path)
            r = _as_float(row[cols["range"]], "range", i, path)
            a = _as_float(row[cols["azimuth"]], "azimuth", i, path)
            e = _as_float(row[cols["elevation"]], "elevation", i, path)
            if r < 0:
                raise ValueError(f"Range cannot be negative at line {i} in '{path}'.")
            times.append(t)
            rows.append((r, a, e))

    if not rows:
        raise ValueError(f"Empty CSV: '{path}'")

    time_arr = np.asarray(times, dtype=np.float32)
    _validate_time_monotonic(time_arr, path)

    spherical = np.asarray(rows, dtype=np.float32)
    spherical[:, 1] = wrap_azimuth_rad(spherical[:, 1])
    cartesian = spherical_to_cartesian(spherical[:, 0], spherical[:, 1], spherical[:, 2])
    return SphericalSequence(time=time_arr, spherical=spherical, cartesian=cartesian)
