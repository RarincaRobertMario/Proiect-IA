from pathlib import Path

WESAD_ROOT_PATH:                Path    = Path("../data/WESAD")
WESAD_MOD_ROOT_PATH:            Path    = Path("../data/WESAD_MOD")

WESAD_MOD_ROOT_PATH.mkdir(parents=True, exist_ok=True)

DEFAULT_GSR_SAMPLING_RATE:          float   = 4.0
DEFAULT_BVP_SAMPLING_RATE:          float   = 64.0
DEFAULT_MIN_BUFFER:                 int     = 100
DEFAULT_WINDOW_DURATION:            float   = 30.0
DEFAULT_GSR_DECOMPOSITION:          str     = "highpass"
DEFAULT_MIN_SCL_AMPLITUDE:          float   = 0.01
DEFAULT_PROCESSING_RATE:            int     = 64
DEFAULT_MIN_HR:                     float   = 40.0
DEFAULT_MAX_HR:                     float   = 200.0
DEFAULT_NORMALIZE_AMPLITUDE:        bool    = True
DEFAULT_ENTROPY_TOLERANCE_RATIO:    float   = 0.2
DEFAULT_WINDOW_STEP_DURATION:       float   = 15.0