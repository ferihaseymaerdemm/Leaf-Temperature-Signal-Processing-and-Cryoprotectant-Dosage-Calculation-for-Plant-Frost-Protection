# Pipeline Execution Outputs

## Console Output

```text
=== Leaf Temperature Signal Processing and Cryoprotectant Dosage Pipeline ===

[Module 1] Data generated: 721 measurement points (0.0 - 12.0 hours)
[Module 2] Butterworth low-pass filter applied (order = 3, cutoff = 0.5 cycles/h)
[Module 3] Minimum cooling rate (dT/dt): -2.41 °C/h
           Exothermic peaks detected (T <= 0.5 °C, prominence >= 0.10 °C): None
[Module 4] Low-Dose (C_low): 0.81 M | Trigger time (h): [4.78]
           High-Dose (C_high): 2.42 M | Trigger time (h): [5.32]
[Module 5] Dashboard saved as 'frost_protection_dashboard.png'
```

## Visualization Dashboard

![Leaf Frost Protection Dashboard](frost_protection_dashboard.png)
