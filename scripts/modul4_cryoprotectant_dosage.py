import numpy as np


def calculate_cryoprotectant_dosage(time_hours, T_leaf_filtered, dT_dt, k_constant=1.86, target_freezing_point=-4.5):
    """
    Module 4 – Determines intervention timestamps and required cryoprotectant
    dosage using the freezing-point depression equation (ΔTf = k * C) and
    rule-based threshold logic.

    Parameters:
    -----------
    time_hours : numpy.ndarray
        Time vector in hours (0–12 h).
    T_leaf_filtered : numpy.ndarray
        Butterworth-filtered leaf surface temperature (°C).
    dT_dt : numpy.ndarray
        Instantaneous cooling rate (°C/hour). Negative values indicate cooling.
    k_constant : float, default=1.86
        Cryoscopic constant for aqueous solutions (°C·kg/mol).
    target_freezing_point : float, default=-4.5
        Target protected freezing point for high-dose application (°C).

    Returns:
    --------
    results : dict
        Dictionary containing dosage array (dosage_C), intervention status (0/1/2),
        protected freezing limit, low/high concentration values, and trigger times.
    """
    n_points = len(time_hours)

    # Initialize output arrays with zeros
    dosage_array = np.zeros(n_points)              # Required concentration at each time step (M)
    intervention_status = np.zeros(n_points)       # 0: No action, 1: Low dose, 2: High dose
    protected_freezing_limit = np.zeros(n_points)  # Resulting freezing limit after application (°C)

    # High-dose calculation: shift freezing point from 0.0 °C down to -4.5 °C (C = ΔTf / k)
    delta_Tf_high = abs(0.0 - target_freezing_point)
    C_high = delta_Tf_high / k_constant

    # Low-dose (preventive) calculation: lower freezing point by 1.5 °C
    delta_Tf_low = 1.5
    C_low = delta_Tf_low / k_constant

    # Negate dT/dt so cooling speeds are represented as positive magnitudes
    cooling_rate_magnitude = -dT_dt

    # Evaluate each time step using rule-based protection thresholds
    for i in range(n_points):
        current_T = T_leaf_filtered[i]
        current_cooling_speed = cooling_rate_magnitude[i]

        # Rule 1: High-dose application when leaf temperature drops to or below 0.0 °C
        if current_T <= 0.0:
            intervention_status[i] = 2
            dosage_array[i] = C_high
            protected_freezing_limit[i] = -delta_Tf_high

        # Rule 2: Preventive low-dose when T < 2.0 °C and cooling rate > 1.5 °C/hour
        elif (current_T < 2.0) and (current_cooling_speed > 1.5):
            intervention_status[i] = 1
            dosage_array[i] = C_low
            protected_freezing_limit[i] = -delta_Tf_low

        # No intervention required
        else:
            intervention_status[i] = 0
            dosage_array[i] = 0.0
            protected_freezing_limit[i] = 0.0

    # Use np.roll to shift the array by 1 step and detect the FIRST trigger index of each dose level
    low_dose_indices = np.where((intervention_status == 1) & (np.roll(intervention_status, 1) == 0))[0]
    high_dose_indices = np.where((intervention_status == 2) & (np.roll(intervention_status, 1) != 2))[0]

    # Boundary check: include index 0 if a threshold is already met at the start
    if intervention_status[0] == 1:
        low_dose_indices = np.unique(np.append(0, low_dose_indices))
    if intervention_status[0] == 2:
        high_dose_indices = np.unique(np.append(0, high_dose_indices))

    # Combine, deduplicate, and sort all trigger indices
    all_trigger_indices = np.sort(np.unique(np.concatenate((low_dose_indices, high_dose_indices))))

    # Return results as a dictionary for easy integration with Module 5 (visualization)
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
