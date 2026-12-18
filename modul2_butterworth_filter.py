# Module 2: Digital Signal Filtering (Butterworth Low-Pass Filter)
from scipy.signal import butter, filtfilt


def apply_butterworth_filter(time_hours, raw_leaf_temp, cutoff_freq=0.5, filter_order=3):
    """
    Reduce high-frequency noise in the raw leaf temperature signal.

    Parameters:
        time_hours: Time vector in hours with equally spaced samples.
        raw_leaf_temp: Raw leaf temperature values in degrees Celsius.
        cutoff_freq: Cutoff frequency in cycles/hour (default: 0.5).
        filter_order: Butterworth filter order (default: 3).

    Returns:
        filtered_temp: Filtered leaf temperature array in degrees Celsius.
    """
    # Calculate the time interval between consecutive samples (hours).
    dt = time_hours[1] - time_hours[0]

    # Calculate the sampling frequency and Nyquist frequency.
    fs = 1.0 / dt
    nyquist_freq = 0.5 * fs

    # Normalize the cutoff frequency relative to the Nyquist frequency.
    normalized_cutoff = cutoff_freq / nyquist_freq

    # Check that the normalized cutoff is within the valid range.
    if not (0 < normalized_cutoff < 1):
        raise ValueError(
            f"Normalize edilmiş kesim frekansı ({normalized_cutoff:.3f}) 0 ile 1 arasında olmalıdır."
        )

    # Design a digital low-pass Butterworth filter.
    b, a = butter(N=filter_order, Wn=normalized_cutoff, btype='low', analog=False)

    # Apply the filter forward and backward to avoid phase shift.
    filtered_temp = filtfilt(b, a, raw_leaf_temp)

    return filtered_temp
