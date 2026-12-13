"""Improved, validation-only scientific helpers for ANVI.

This module does NOT replace app.py. It provides corrected/reference behavior
against which the audited baseline can be compared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, peak_widths


@dataclass(frozen=True)
class PeakResult:
    index: int
    two_theta: float
    intensity: float
    prominence: float
    fwhm_deg: float
    fwhm_left_deg: float
    fwhm_right_deg: float


def _validate_xy(two_theta: Sequence[float], intensity: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(two_theta, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("two_theta and intensity must be 1-D arrays of equal length")
    if x.size < 3:
        raise ValueError("at least three points are required")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("inputs must be finite")
    if not np.all(np.diff(x) > 0):
        raise ValueError("two_theta must be strictly increasing")
    return x, y


def normalize_max(intensity: Sequence[float]) -> np.ndarray:
    y = np.asarray(intensity, dtype=float)
    m = float(np.max(y))
    return y / m if m > 0 else y.copy()


def _interp_fractional_index(x: np.ndarray, fractional_index: float) -> float:
    i0 = int(np.floor(fractional_index))
    i1 = min(i0 + 1, x.size - 1)
    i0 = max(i0, 0)
    if i0 == i1:
        return float(x[i0])
    frac = float(fractional_index - i0)
    return float(x[i0] + frac * (x[i1] - x[i0]))


def quadratic_peak_center(x: np.ndarray, y: np.ndarray, peak_index: int) -> float:
    """Three-point parabolic interpolation around a discrete maximum.

    Returns the sampled position at boundaries or degenerate curvature.
    """
    i = int(peak_index)
    if i <= 0 or i >= x.size - 1:
        return float(x[i])

    y0, y1, y2 = float(y[i - 1]), float(y[i]), float(y[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-15:
        return float(x[i])

    delta = 0.5 * (y0 - y2) / denom
    delta = float(np.clip(delta, -1.0, 1.0))

    left_step = x[i] - x[i - 1]
    right_step = x[i + 1] - x[i]
    local_step = 0.5 * (left_step + right_step)
    return float(x[i] + delta * local_step)


def detect_peaks_physical(
    two_theta: Sequence[float],
    intensity: Sequence[float],
    *,
    prominence: float = 0.1,
    min_distance_deg: float = 0.2,
) -> list[PeakResult]:
    """Detect peaks and report FWHM in physical degrees 2theta.

    The minimum distance is specified in degrees and converted to samples using
    the median angular step. FWHM intersection indices are retained as
    fractional coordinates and interpolated back onto the original x-axis.
    """
    x, y = _validate_xy(two_theta, intensity)
    yn = normalize_max(y)
    median_step = float(np.median(np.diff(x)))
    if median_step <= 0:
        raise ValueError("invalid angular step")
    distance_samples = max(1, int(round(min_distance_deg / median_step)))

    peaks, props = find_peaks(yn, prominence=prominence, distance=distance_samples, width=1)
    if peaks.size == 0:
        return []

    widths = peak_widths(yn, peaks, rel_height=0.5)
    out: list[PeakResult] = []
    for j, p in enumerate(peaks):
        left = _interp_fractional_index(x, float(widths[2][j]))
        right = _interp_fractional_index(x, float(widths[3][j]))
        center = quadratic_peak_center(x, yn, int(p))
        out.append(
            PeakResult(
                index=int(p),
                two_theta=center,
                intensity=float(y[p]),
                prominence=float(props["prominences"][j]),
                fwhm_deg=float(right - left),
                fwhm_left_deg=left,
                fwhm_right_deg=right,
            )
        )
    return sorted(out, key=lambda p: p.intensity, reverse=True)


def strongest_peak_position(two_theta: Sequence[float], intensity: Sequence[float], **kwargs) -> float:
    peaks = detect_peaks_physical(two_theta, intensity, **kwargs)
    if not peaks:
        return 0.0
    return float(peaks[0].two_theta)


def one_to_one_peak_match(
    predicted: Iterable[float],
    reference: Iterable[float],
    tolerance_deg: float,
) -> dict:
    """Globally optimal one-to-one assignment under a fixed angular tolerance."""
    pred = np.asarray(list(predicted), dtype=float)
    ref = np.asarray(list(reference), dtype=float)
    if tolerance_deg <= 0:
        raise ValueError("tolerance_deg must be positive")

    if pred.size == 0 or ref.size == 0:
        return {
            "matches": [],
            "n_pred": int(pred.size),
            "n_ref": int(ref.size),
            "precision": 0.0 if pred.size else 1.0,
            "recall": 0.0 if ref.size else 1.0,
            "f1": 0.0 if pred.size or ref.size else 1.0,
        }

    cost = np.abs(pred[:, None] - ref[None, :])
    penalty = tolerance_deg * 1_000_000.0
    masked = np.where(cost <= tolerance_deg, cost, penalty)
    rows, cols = linear_sum_assignment(masked)

    matches = []
    for r, c in zip(rows, cols):
        d = float(cost[r, c])
        if d <= tolerance_deg:
            matches.append({
                "pred_index": int(r),
                "ref_index": int(c),
                "pred_2theta": float(pred[r]),
                "ref_2theta": float(ref[c]),
                "delta_2theta": float(pred[r] - ref[c]),
                "abs_error": d,
            })

    tp = len(matches)
    precision = tp / pred.size if pred.size else 1.0
    recall = tp / ref.size if ref.size else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "matches": matches,
        "n_pred": int(pred.size),
        "n_ref": int(ref.size),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def grouped_split_indices(groups: Sequence[str], test_fraction: float = 0.2, seed: int = 42):
    """Return leakage-safe train/test indices grouped by parent structure."""
    groups = np.asarray(groups)
    if not (0.0 < test_fraction < 1.0):
        raise ValueError("test_fraction must be between 0 and 1")
    unique = np.unique(groups)
    if unique.size < 2:
        raise ValueError("at least two unique groups are required")

    rng = np.random.default_rng(seed)
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    n_test = max(1, int(round(unique.size * test_fraction)))
    test_groups = set(shuffled[:n_test].tolist())

    test_mask = np.array([g in test_groups for g in groups], dtype=bool)
    train_idx = np.flatnonzero(~test_mask)
    test_idx = np.flatnonzero(test_mask)
    return train_idx, test_idx
