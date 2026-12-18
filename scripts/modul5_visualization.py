import numpy as np
import matplotlib.pyplot as plt


def create_dashboard(t, T_leaf_raw, T_leaf_filtered, dT_dt,
                     low_dose_times, high_dose_times, T_freeze_protected):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    # Panel 1: Raw and Filtered Leaf Temperature
    axes[0].plot(t, T_leaf_raw, color="gray", alpha=0.6, label="Raw Temperature")
    axes[0].plot(t, T_leaf_filtered, color="blue", linewidth=2, label="Filtered Temperature")
    axes[0].set_title("Panel 1: Raw and Filtered Leaf Temperature")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend()
    axes[0].grid(True)

    # Panel 2: Cooling Rate (dT/dt) and Critical Threshold
    axes[1].plot(t, dT_dt, color="green", label="Cooling Rate (dT/dt)")
    axes[1].axhline(-1.5, color="red", linestyle="--", label="Critical Threshold (-1.5 °C/hour)")
    axes[1].set_title("Panel 2: Cooling Rate and Critical Threshold")
    axes[1].set_ylabel("Cooling Rate (°C/hour)")
    axes[1].legend()
    axes[1].grid(True)

    # Panel 3: Freezing Limits and Application Times
    axes[2].plot(t, T_leaf_filtered, color="blue", label="Leaf Temperature")
    axes[2].axhline(0.0, color="black", linestyle="--", label="Unprotected Freezing Limit (0 °C)")
    axes[2].plot(t, T_freeze_protected, color="teal", linewidth=2, label="Protected Freezing Limit")

    if low_dose_times is not None and len(low_dose_times) > 0:
        axes[2].scatter(low_dose_times, np.interp(low_dose_times, t, T_leaf_filtered),
                        color="red", marker="^", s=45, zorder=5, label="Low Dose Application")

    if high_dose_times is not None and len(high_dose_times) > 0:
        axes[2].scatter(high_dose_times, np.interp(high_dose_times, t, T_leaf_filtered),
                        color="darkred", marker="o", s=50, zorder=5, label="High Dose Application")

    axes[2].set_title("Panel 3: Freezing Limits and Cryoprotectant Applications")
    axes[2].set_xlabel("Time (hours)")
    axes[2].set_ylabel("Temperature (°C)")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("frost_protection_dashboard.png", dpi=300)
    plt.show()
    return fig, axes
