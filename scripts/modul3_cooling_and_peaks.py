import numpy as np
from scipy.signal import find_peaks


def calculate_cooling_and_peaks(t, T_leaf_filtered):
    """
    Module 3 – Calculates the instantaneous cooling rate (dT/dt) and detects
    supercooling / freezing exotherm peak points.
    """
    t = np.asarray(t, dtype=float).ravel()
    T_leaf_filtered = np.asarray(T_leaf_filtered, dtype=float).ravel()

    # Instantaneous cooling rate (°C/hour)
    dT_dt = np.gradient(T_leaf_filtered, t)

    # Find peak points with prominence >= 0.10 °C
    all_peaks, _ = find_peaks(T_leaf_filtered, prominence=0.10)

    # Filter only peaks near or below the freezing point (<= 0.5 °C)
    valid_peaks = [idx for idx in all_peaks if T_leaf_filtered[idx] <= 0.5]
    peak_indices = np.array(valid_peaks, dtype=int)

    return dT_dt, peak_indices
