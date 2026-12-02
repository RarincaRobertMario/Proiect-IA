"""
    Checks the format of the WESAD .pkl files.
        - RRM
"""

import pickle
import numpy as np

from common.config import WESAD_ROOT_PATH

path = WESAD_ROOT_PATH / "S2" / "S2.pkl"

with open(path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

def inspect_structure(obj, indent=0):
    prefix = " " * indent

    if isinstance(obj, dict):
        for key, value in obj.items():
            print(f"{prefix}{key}: {type(value).__name__}")

            if isinstance(value, dict):
                inspect_structure(value, indent + 4)
            elif isinstance(value, np.ndarray):
                print(
                    f"{prefix}    shape={value.shape}, "
                    f"dtype={value.dtype}"
                )

inspect_structure(data)

"""
signal: dict
    chest: dict
        ACC: ndarray
            shape=(4255300, 3), dtype=float64
        ECG: ndarray
            shape=(4255300, 1), dtype=float64
        EMG: ndarray
            shape=(4255300, 1), dtype=float64
        EDA: ndarray
            shape=(4255300, 1), dtype=float64
        Temp: ndarray
            shape=(4255300, 1), dtype=float32
        Resp: ndarray
            shape=(4255300, 1), dtype=float64
    wrist: dict
        ACC: ndarray
            shape=(194528, 3), dtype=float64
        BVP: ndarray
            shape=(389056, 1), dtype=float64
        EDA: ndarray
            shape=(24316, 1), dtype=float64
        TEMP: ndarray
            shape=(24316, 1), dtype=float64
label: ndarray
    shape=(4255300,), dtype=int32
subject: str
"""