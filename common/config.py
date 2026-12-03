"""
    Configuration values.
        - RRM
"""

from pathlib import Path

WESAD_ROOT_PATH:                Path    = Path("../data/WESAD")     # Path to the raw WESAD data (not in the git repo).
WESAD_MOD_ROOT_PATH:            Path    = Path("../data/WESAD_MOD") # Path to the extracted WESAD data (labels, EDA, BVP).
WESAD_MLP_ROOT_PATH:            Path    = Path("../data/WESAD_MLP") # Path to the extracted WESAD features per windows.

WESAD_MOD_ROOT_PATH.mkdir(parents=True, exist_ok=True)
WESAD_MLP_ROOT_PATH.mkdir(parents=True, exist_ok=True)

DEFAULT_EDA_SAMPLING_RATE:          float   = 4.0           # Sampling rate of the GSR (EDA), Hz.
DEFAULT_BVP_SAMPLING_RATE:          float   = 64.0          # Sampling rate of the BVP (PPG), Hz.
DEFAULT_LABEL_SAMPLING_RATE:        float   = 700.0         # Sampling rate of the WESAD labels, Hz.
DEFAULT_MIN_BUFFER:                 int     = 100           # Minimum buffer of values needed for processors.
DEFAULT_WINDOW_DURATION:            float   = 30.0          # Window duration, in seconds.
DEFAULT_GSR_DECOMPOSITION:          str     = "highpass"    # GSR decomposition method.
DEFAULT_MIN_SCL_AMPLITUDE:          float   = 0.01          # Minimum SCL amplitude to be considered a peak.
DEFAULT_PROCESSING_RATE:            int     = 64            # PPG resampling rate, here, equal to the sampling rate.
DEFAULT_MIN_HR:                     float   = 40.0          # Minimum heart rate, in BPM (beats per minute).
DEFAULT_MAX_HR:                     float   = 200.0         # Maximum heart rate, in BPM.
DEFAULT_NORMALIZE_AMPLITUDE:        bool    = True          # Normalizes the PPG amplitude. The Empatica E4 gives BVP as adimensional units.
DEFAULT_ENTROPY_TOLERANCE_RATIO:    float   = 0.2           # Entropy tolerance ratio for PPG.
DEFAULT_WINDOW_STEP_DURATION:       float   = 15.0          # Step sizes for windows, in seconds. If step_size < window_size, there will be overlaps.
DEFAULT_MIN_LABEL_RATIO:            float   = 0.9           # Label duration for a phase to be considered that label.
DEFAULT_BASELINE_LABEL:             int     = 1             # Label value for baseline.
DEFAULT_STRESS_LABEL:               int     = 2             # Label value for stress.
DEFAULT_METADATA_COLUMNS:           set[str]= {"subject_id", "phase", "label", "window_start", "window_end", } # Set of metadata columns.