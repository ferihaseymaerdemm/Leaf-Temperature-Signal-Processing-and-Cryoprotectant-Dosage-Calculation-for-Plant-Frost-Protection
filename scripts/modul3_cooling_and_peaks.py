import numpy as np
from scipy.signal import find_peaks


def calculate_cooling_and_peaks(t, T_leaf_filtered):
    """
    3. Modül – Anlık soğuma hızını (dT/dt) hesaplar ve aşırı soğuma / donma
    ekzotermi tepe noktalarını tespit eder.
    """
    t = np.asarray(t, dtype=float).ravel()
    T_leaf_filtered = np.asarray(T_leaf_filtered, dtype=float).ravel()

    # Anlık soğuma hızı (°C/saat)
    dT_dt = np.gradient(T_leaf_filtered, t)

    # Belirginliği (prominence) >= 0.10 °C olan tepe noktalarını bul
    all_peaks, _ = find_peaks(T_leaf_filtered, prominence=0.10)

    # Sadece donma noktası civarı veya altındaki (<= 0.5 °C) tepeleri filtrele
    valid_peaks = [idx for idx in all_peaks if T_leaf_filtered[idx] <= 0.5]
    peak_indices = np.array(valid_peaks, dtype=int)

    return dT_dt, peak_indices
