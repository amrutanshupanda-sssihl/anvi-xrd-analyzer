import numpy as np

from validation.improved_analysis import (
    detect_peaks_physical,
    grouped_split_indices,
    one_to_one_peak_match,
    strongest_peak_position,
)


def gaussian(x, center, fwhm, amp=1.0):
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return amp * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def test_physical_fwhm_is_step_stable():
    vals = []
    for step in (0.01, 0.02, 0.05, 0.10):
        x = np.arange(20.0, 40.0 + step / 2, step)
        y = gaussian(x, 30.0, 0.40)
        peaks = detect_peaks_physical(x, y, prominence=0.1, min_distance_deg=0.2)
        vals.append(peaks[0].fwhm_deg)
    assert max(abs(v - 0.40) for v in vals) < 0.03


def test_strongest_peak_semantics():
    x = np.linspace(10, 50, 4001)
    y = gaussian(x, 20, 0.3, 0.3) + gaussian(x, 35, 0.3, 1.0)
    p = strongest_peak_position(x, y, prominence=0.05, min_distance_deg=0.2)
    assert abs(p - 35.0) < 0.02


def test_optimal_matching_is_one_to_one():
    result = one_to_one_peak_match([30.00, 30.10], [30.06], 0.10)
    assert len(result["matches"]) == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0


def test_grouped_split_has_no_parent_leakage():
    groups = ["mp-1"] * 4 + ["mp-2"] * 3 + ["mp-3"] * 5 + ["mp-4"] * 2
    train, test = grouped_split_indices(groups, test_fraction=0.25, seed=42)
    tg = {groups[i] for i in train}
    vg = {groups[i] for i in test}
    assert tg.isdisjoint(vg)
