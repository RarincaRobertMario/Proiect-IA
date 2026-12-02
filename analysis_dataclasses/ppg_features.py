"""
    Dataclass for PPG (Photoplethysmogram) / BVP (Blood Volume Pulse).
        - RRM
"""

from dataclasses import dataclass


@dataclass
class PPGFeatures:
    """
        Container for features extracted from Photoplethysmogram (PPG) signals,
        including heart rate statistics, pulse rate variability (PRV), pulse morphology,
        signal complexity, and interval tracking metrics.
    """

    # Heart rate
    hr_mean:                    float = 0.0  # Mean heart rate
    hr_std:                     float = 0.0  # Standard deviation of the heart rate
    hr_min:                     float = 0.0  # Minimum heart rate
    hr_max:                     float = 0.0  # Maximum heart rate
    hr_median:                  float = 0.0  # Median heart rate
    hr_slope:                   float = 0.0  # Trend/slope of heart rate over time

    # Pulse rate variability
    prv_rmssd:                  float = 0.0  # Root-mean-square of successive differences between pulse intervals
    prv_sdnn:                   float = 0.0  # Standard deviation of pulse intervals (SDNN)
    prv_sdsd:                   float = 0.0  # Standard deviation of successive differences between pulse intervals
    prv_pnn50:                  float = 0.0  # Percentage of adjacent pulse intervals differing by > 50 ms
    prv_cv:                     float = 0.0  # Coefficient of variation of pulse intervals
    prv_mean:                   float = 0.0  # Mean pulse rate variability interval
    prv_median:                 float = 0.0  # Median pulse rate variability interval

    # Pulse morphology
    pulse_amplitude_mean:       float = 0.0  # Mean amplitude of pulse waves
    pulse_amplitude_std:        float = 0.0  # Standard deviation of pulse wave amplitudes
    pulse_width_mean:           float = 0.0  # Mean width of pulse waves
    pulse_rise_time:            float = 0.0  # Mean rise time from onset to peak of pulse waves
    pulse_decay_time:           float = 0.0  # Mean decay/fall time from peak to end of pulse waves
    pulse_area_mean:            float = 0.0  # Mean area under the pulse wave curve
    pulse_systolic_amplitude:   float = 0.0  # Mean systolic peak amplitude

    # Signal complexity
    pulse_entropy:              float = 0.0  # Sample entropy (signal complexity) of the PPG waveform