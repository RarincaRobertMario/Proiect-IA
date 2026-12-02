"""
    Dataclass for GSR (Galvanic Skin Response) / EDA (ElectroDermal Activity).
        - RRM
"""

from dataclasses import dataclass


@dataclass
class GSRFeatures:
    """
        Container for features extracted from Galvanic Skin Response (GSR) signals,
        categorized into overall statistical metrics, tonic components (SCL), and
        phasic components (SCR).
    """

    # Basic statistics
    gsr_mean:           float = 0.0  # Mean value of the GSR signal
    gsr_median:         float = 0.0  # Median value of the GSR signal
    gsr_std:            float = 0.0  # Standard deviation of the GSR signal
    gsr_min:            float = 0.0  # Minimum value of the GSR signal
    gsr_max:            float = 0.0  # Maximum value of the GSR signal
    gsr_range:          float = 0.0  # Peak-to-peak range of the GSR signal
    gsr_slope:          float = 0.0  # Average slope/rate of change of the GSR signal
    gsr_auc:            float = 0.0  # Area under the curve for the GSR signal
    gsr_entropy:        float = 0.0  # Entropy (signal complexity) of the GSR signal
    gsr_rms:            float = 0.0  # Root-mean-square of the GSR signal
    gsr_zero_crossings: int   = 0    # Total number of zero crossings in the signal

    # Tonic component
    scl_mean:           float = 0.0  # Mean Skin Conductance Level (tonic baseline)
    scl_std:            float = 0.0  # Standard deviation of the Skin Conductance Level

    # Phasic component
    scr_count:          int   = 0    # Number of Skin Conductance Responses (peaks)
    scr_amplitude_mean: float = 0.0  # Mean amplitude of the SCR peaks
    scr_amplitude_max:  float = 0.0  # Maximum amplitude of the SCR peaks
    scr_rise_time:      float = 0.0  # Mean rise time of the SCR peaks
    scr_recovery_time:  float = 0.0  # Mean recovery time of the SCR peaks
    scr_area:           float = 0.0  # Total area under the SCR peaks
    scr_frequency:      float = 0.0  # Frequency of SCR peaks per unit time