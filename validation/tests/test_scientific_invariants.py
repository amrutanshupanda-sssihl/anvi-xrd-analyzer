"""Scientific regression tests for audited ANVI behavior.

These tests are intentionally written against public helper functions where possible.
They document baseline behavior and provide targets for a later improved implementation.
"""

import numpy as np
import pytest


def gaussian(x, center, fwhm):
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def test_peak_width_physical_conversion_reference():
    """The physical FWHM should be invariant to sampling within discretization error."""
    from scipy.signal import find_peaks, peak_widths

    true_fwhm = 0.40
    estimates = []
    for step in (0.01, 0.02, 0.05, 0.10):
        x = np.arange(20.0, 40.0 + step / 2, step)
        y = gaussian(x, 30.0, true_fwhm)
        peaks, _ = find_peaks(y, prominence=0.1)
        result = peak_widths(y, peaks, rel_height=0.5)
        width_samples = float(result[0][0])
        estimates.append(width_samples * step)

    assert max(abs(v - true_fwhm) for v in estimates) < 0.03


def test_baseline_width_is_sampling_dependent():
    """Documents why raw scipy width-in-samples must not be interpreted as degrees."""
    from scipy.signal import find_peaks, peak_widths

    widths = []
    for step in (0.02, 0.10):
        x = np.arange(20.0, 40.0 + step / 2, step)
        y = gaussian(x, 30.0, 0.40)
        peaks, _ = find_peaks(y, prominence=0.1)
        widths.append(float(peak_widths(y, peaks, rel_height=0.5)[0][0]))

    assert widths[0] > widths[1] * 4


def test_strongest_peak_is_not_necessarily_first_peak():
    """A 'main peak' feature must select by intensity, not angular order."""
    x = np.linspace(10, 50, 4001)
    y = 0.3 * gaussian(x, 20, 0.3) + gaussian(x, 35, 0.3)
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(y, prominence=0.05)
    assert x[peaks[0]] < x[peaks[np.argmax(y[peaks])]]
