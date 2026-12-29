"""Normalized audio measurements shared by live PCM and helper ticks."""

import math

import numpy as np

SourceLevels = dict[str, tuple[float, float]]


def block_levels(data: np.ndarray) -> tuple[float, float]:
    if not data.size:
        return 0.0, 0.0
    normalized = data.astype(np.float32, copy=False)
    if np.issubdtype(data.dtype, np.integer):
        scale = float(max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max))
        normalized = normalized / scale
    peak = float(np.max(np.abs(normalized)))
    rms = math.sqrt(float(np.mean(np.square(normalized, dtype=np.float64))))
    return min(1.0, peak), min(1.0, rms)


def accumulate(levels: SourceLevels, label: str, peak: float, rms: float) -> None:
    # Preserve short signals even when the last block in the window is silent.
    previous_peak, previous_rms = levels.get(label, (0.0, 0.0))
    levels[label] = max(previous_peak, peak), max(previous_rms, rms)
