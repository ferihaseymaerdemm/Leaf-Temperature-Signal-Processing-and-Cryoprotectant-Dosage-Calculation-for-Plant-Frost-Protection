#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
INF112 - MBG624 Term Project (Project Team 0)
Project Title: Leaf Temperature Signal Processing and Cryoprotectant Dosage Calculation for Plant Frost Protection
Team Members: Rabia Eraslan, Feriha Şeyma Erdem, Ayşe Cemre Filiz, Elif Gök, Rümeysa Gücün
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt


# =============================================================================
# MODULE 1: Temperature Signal Simulation and Data Processing (Feriha Şeyma Erdem)
# =============================================================================
def module1_signal_simulation():
    """
    Module 1 – Overnight Air and Leaf Temperature Signal Simulation.
    Outputs: t (hours), T_air (°C), T_leaf_raw (°C)
    """
    np.random.seed(42)

    duration_hours = 12.0
    num_samples = 721
    t = np.linspace(0.0, duration_hours, num_samples)

    # Air temperature model (T_air)
    T_air = (
        9.3
        - 10.2 * (1.0 - np.exp(-0.22 * t))
        + 0.45 * np.exp(-(((t - 11.5) / 0.9) ** 2))
    )

    # Clean leaf temperature model (T_leaf_clean)
    radiative_diff = 0.8 + 0.7 * (1.0 - np.exp(-0.3 * t))
    sudden_cooling_wave = 1.7 / (1.0 + np.exp(-(t - 5.2) / 0.45))
    freezing_exotherm = 0.85 * np.exp(-(((t - 7.8) / 0.16) ** 2))

    T_leaf_clean = T_air - radiative_diff - sudden_cooling_wave + freezing_exotherm

    # Sensor noise
    noise_std = 0.35  # °C
    sensor_noise = np.random.normal(loc=0.0, scale=noise_std, size=t.shape)
    T_leaf_raw = T_leaf_clean + sensor_noise

    return t, T_air, T_leaf_raw


# =============================================================================
# MODULE 2: Digital Signal Filtering (Butterworth Low-Pass Filter) (Ayşe Cemre Filiz)
# =============================================================================
def apply_butterworth_filter(time_hours, raw_leaf_temp, cutoff_freq=0.5, filter_order=3):
    """
    Module 2 – Filters the noisy leaf temperature signal using a zero-phase
    low-pass Butterworth filter.
    """
    dt = time_hours[1] - time_hours[0]
    fs = 1.0 / dt
    nyquist_freq = 0.5 * fs
    normalized_cutoff = cutoff_freq / nyquist_freq

    if not (0 < normalized_cutoff < 1):
        raise ValueError(
            f"Normalized cutoff frequency ({normalized_cutoff:.3f}) must be between 0 and 1."
        )

    b, a = butter(N=filter_order, Wn=normalized_cutoff, btype='low', analog=False)
    filtered_temp = filtfilt(b, a, raw_leaf_temp)

    return filtered_temp


# =============================================================================
# MODULE 3: Cooling Rate Calculation and Threshold Detection (Rümeysa Gücün)
# =============================================================================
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


# =============================================================================
# MODULE 4: Freezing Point Depression and Cryoprotectant Dosage Calculation (Elif Gök)
# =============================================================================
def calculate_cryoprotectant_dosage(time_hours, T_leaf_filtered, dT_dt, k_constant=1.86, target_freezing_point=-4.5):
    """
    Module 4 – Calculates intervention timestamps and required cryoprotectant
    concentrations based on the ΔTf = k * C formula and rule-based logic.
    """
    n_points = len(time_hours)

    dosage_array = np.zeros(n_points)
    intervention_status = np.zeros(n_points)
    protected_freezing_limit = np.zeros(n_points)

    delta_Tf_high = abs(0.0 - target_freezing_point)
    C_high = delta_Tf_high / k_constant

    delta_Tf_low = 1.5
    C_low = delta_Tf_low / k_constant

    cooling_rate_magnitude = -dT_dt

    for i in range(n_points):
        current_T = T_leaf_filtered[i]
        current_cooling_speed = cooling_rate_magnitude[i]

        if current_T <= 0.0:
            intervention_status[i] = 2
            dosage_array[i] = C_high
            protected_freezing_limit[i] = -delta_Tf_high

        elif (current_T < 2.0) and (current_cooling_speed > 1.5):
            intervention_status[i] = 1
            dosage_array[i] = C_low
            protected_freezing_limit[i] = -delta_Tf_low

        else:
            intervention_status[i] = 0
            dosage_array[i] = 0.0
            protected_freezing_limit[i] = 0.0

    low_dose_indices = np.where((intervention_status == 1) & (np.roll(intervention_status, 1) == 0))[0]
    high_dose_indices = np.where((intervention_status == 2) & (np.roll(intervention_status, 1) != 2))[0]

    if intervention_status[0] == 1:
        low_dose_indices = np.unique(np.append(0, low_dose_indices))
    if intervention_status[0] == 2:
        high_dose_indices = np.unique(np.append(0, high_dose_indices))

    all_trigger_indices = np.sort(np.unique(np.concatenate((low_dose_indices, high_dose_indices))))

    results = {
        "dosage_C": dosage_array,
        "intervention_status": intervention_status,
        "protected_freezing_limit": protected_freezing_limit,
        "C_low_value": C_low,
        "C_high_value": C_high,
        "low_dose_times": time_hours[low_dose_indices],
        "high_dose_times": time_hours[high_dose_indices],
        "trigger_indices": all_trigger_indices,
        "trigger_times": time_hours[all_trigger_indices],
        "trigger_temps": T_leaf_filtered[all_trigger_indices]
    }

    return results


# =============================================================================
# MODULE 5: 3-Panel Visualization Dashboard (Rabia Eraslan)
# =============================================================================
def create_dashboard(t, T_leaf_raw, T_leaf_filtered, dT_dt,
                     low_dose_times, high_dose_times, T_freeze_protected):
    """
    Module 5 – Generates and saves a 3-panel dashboard displaying raw vs.
    filtered temperature, cooling rate, and cryoprotectant application timestamps.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    # Panel 1: Raw and Filtered Leaf Temperature
    axes[0].plot(t, T_leaf_raw, color="gray", alpha=0.6, label="Raw Temperature")
    axes[0].plot(t, T_leaf_filtered, color="blue", linewidth=2, label="Filtered Temperature")
    axes[0].set_title("Panel 1: Raw vs. Filtered Leaf Temperature")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend()
    axes[0].grid(True)

    # Panel 2: Cooling Rate (dT/dt) and Critical Threshold
    axes[1].plot(t, dT_dt, color="green", label="Cooling Rate (dT/dt)")
    axes[1].axhline(-1.5, color="red", linestyle="--", label="Critical Threshold (-1.5 °C/h)")
    axes[1].set_title("Panel 2: Cooling Rate and Critical Threshold")
    axes[1].set_ylabel("Cooling Rate (°C/h)")
    axes[1].legend()
    axes[1].grid(True)

    # Panel 3: Freezing Limits and Application Timestamps
    axes[2].plot(t, T_leaf_filtered, color="blue", label="Leaf Temperature")
    axes[2].axhline(0.0, color="black", linestyle="--", label="Unprotected Freezing Limit (0 °C)")
    axes[2].plot(t, T_freeze_protected, color="teal", linewidth=2, label="Protected Freezing Limit")

    if low_dose_times is not None and len(low_dose_times) > 0:
        axes[2].scatter(low_dose_times, np.interp(low_dose_times, t, T_leaf_filtered),
                        color="red", marker="^", s=45, zorder=5, label="Low-Dose Application")

    if high_dose_times is not None and len(high_dose_times) > 0:
        axes[2].scatter(high_dose_times, np.interp(high_dose_times, t, T_leaf_filtered),
                        color="darkred", marker="o", s=50, zorder=5, label="High-Dose Application")

    axes[2].set_title("Panel 3: Freezing Limits and Cryoprotectant Applications")
    axes[2].set_xlabel("Time (hours)")
    axes[2].set_ylabel("Temperature (°C)")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("frost_protection_dashboard.png", dpi=300)
    plt.show()
    return fig, axes


# =============================================================================
# MAIN EXECUTION BLOCK (PIPELINE)
# =============================================================================
def main():
    print("=== Leaf Temperature Signal Processing and Cryoprotectant Dosage Pipeline ===\n")

    # 1. Data Simulation
    t, T_air, T_leaf_raw = module1_signal_simulation()
    print(f"[Module 1] Data generated: {len(t)} data points ({t[0]:.1f} - {t[-1]:.1f} hours)")

    # 2. Signal Filtering
    T_leaf_filtered = apply_butterworth_filter(t, T_leaf_raw, cutoff_freq=0.5, filter_order=3)
    print("[Module 2] Butterworth low-pass filter applied.")

    # 3. Cooling Rate and Peak Detection
    dT_dt, peak_indices = calculate_cooling_and_peaks(t, T_leaf_filtered)
    print(f"[Module 3] Minimum cooling rate: {np.min(dT_dt):.2f} °C/hour")
    if len(peak_indices) > 0:
        print(f"          Detected exotherm peak time (hours): {np.round(t[peak_indices], 2)}")
        print(f"          Peak temperature (°C): {np.round(T_leaf_filtered[peak_indices], 2)}")
    else:
        print("          No exotherm peak detected meeting the threshold criteria.")

    # 4. Dosage Calculation
    dosage_results = calculate_cryoprotectant_dosage(
        time_hours=t,
        T_leaf_filtered=T_leaf_filtered,
        dT_dt=dT_dt,
        k_constant=1.86,
        target_freezing_point=-4.5
    )
    print(f"[Module 4] Low Dose (C_low): {dosage_results['C_low_value']:.2f} M | Times (hours): {np.round(dosage_results['low_dose_times'], 2)}")
    print(f"          High Dose (C_high): {dosage_results['C_high_value']:.2f} M | Times (hours): {np.round(dosage_results['high_dose_times'], 2)}")

    # 5. Visualization
    print("[Module 5] Generating dashboard plot and saving as 'frost_protection_dashboard.png'...")
    create_dashboard(
        t=t,
        T_leaf_raw=T_leaf_raw,
        T_leaf_filtered=T_leaf_filtered,
        dT_dt=dT_dt,
        low_dose_times=dosage_results["low_dose_times"],
        high_dose_times=dosage_results["high_dose_times"],
        T_freeze_protected=dosage_results["protected_freezing_limit"]
    )
    print("\nProcess completed successfully.")


if __name__ == "__main__":
    main()
