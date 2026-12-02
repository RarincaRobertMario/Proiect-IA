"""
    A GSR processor. Takes a sequence (~list) of GSR values (float), and returns a dataclass of features.
        - RRM
"""

from typing import Sequence
import numpy as np
import neurokit2 as nk
import antropy as ant
from scipy import stats
from scipy.signal import detrend

from analysis_dataclasses.gsr_features import GSRFeatures
from common.config import DEFAULT_EDA_SAMPLING_RATE, DEFAULT_WINDOW_DURATION, DEFAULT_MIN_BUFFER, DEFAULT_GSR_DECOMPOSITION, \
    DEFAULT_MIN_SCL_AMPLITUDE
from common.logging_util import log_with_context, LogLevel


class GSRProcessor:
    """
        GSR feature extraction.

        All conductance measurements are in µS.
        Window duration in seconds.
        Decomposition method can be "cvxEDA" as well.

        Attributes:
            __sampling_rate         (float) : Sampling frequency in Hz.
            __window_duration_sec   (float) : Analysis window duration in seconds.
            __min_samples           (int)   : Minimum required samples for processing.
            __decomposition_method  (str)   : EDA decomposition method.
            __scr_amplitude_min     (float) : Minimum amplitude threshold for SCR detection.
            __max_samples           (int)   : Maximum number of samples in the window.
    """

    def __init__(
        self,
        sampling_rate:          float   = DEFAULT_EDA_SAMPLING_RATE,
        window_duration_sec:    float   = DEFAULT_WINDOW_DURATION,
        min_samples:            int     = DEFAULT_MIN_BUFFER,
        decomposition_method:   str     = DEFAULT_GSR_DECOMPOSITION,
        scr_amplitude_min:      float   = DEFAULT_MIN_SCL_AMPLITUDE,
    ) -> None:
        """
            Initializes the GSR processor with configurable signal processing parameters.

            Args:
                sampling_rate           (float) : Sampling rate in Hz. Defaults to 4.
                window_duration_sec     (float) : Sliding window duration in seconds. Defaults to 30.0.
                min_samples             (int)   : Minimum number of valid samples required. Defaults to 100.
                decomposition_method    (str)   : Method used for EDA tonic/phasic decomposition. Defaults to "highpass".
                scr_amplitude_min       (float) : Minimum amplitude threshold for skin conductance responses. Defaults to 0.01.
        """

        self.__sampling_rate:           float   = sampling_rate
        self.__window_duration_sec:     float   = window_duration_sec
        self.__min_samples:             int     = min_samples
        self.__decomposition_method:    str     = decomposition_method
        self.__scr_amplitude_min:       float   = scr_amplitude_min
        self.__max_samples:             int     = int(sampling_rate * window_duration_sec)

    def process(self, packets: Sequence[float]) -> GSRFeatures:
        """
            Processes a sequence of values to extract statistical, tonic, phasic, and signal quality GSR features.

            Args:
                packets (Sequence[float]): Sequence of raw GSR values.
            Returns:
                GSRFeatures: Extracted feature container with statistical and decomposition metrics.
        """

        result: GSRFeatures = GSRFeatures()

        if len(packets) < self.__min_samples:
            return result

        raw: np.ndarray = np.asarray(packets, dtype=np.float64)

        # Filter out invalid or non-positive conductance values
        valid: np.ndarray = np.isfinite(raw) & (raw > 0)
        raw = raw[valid]

        if len(raw) < self.__min_samples:
            return result

        # Apply sliding window (take the most recent window if exceeding max samples)
        if len(raw) > self.__max_samples:
            raw = raw[-self.__max_samples:]

        if len(raw) < self.__min_samples:
            return result

        gsr: np.ndarray = raw
        uniform_timestamps: np.ndarray = np.arange(len(gsr)) / self.__sampling_rate
        duration: float = float(len(gsr)) / self.__sampling_rate

        try:
            if self.__sampling_rate <= 6.0:
                cleaned = gsr.copy()
            else:
                cleaned = np.asarray(
                    nk.eda_clean(gsr,
                                 sampling_rate=int(round(self.__sampling_rate)),
                                 method="neurokit"
                                 ), dtype=np.float64
                )
        except Exception as e:
            log_with_context(f"GSR cleaning exception: {e}", level=LogLevel.ERROR)
            return result

        if not np.all(np.isfinite(cleaned)):
            return result

        try:
            decomposition = nk.eda_phasic(
                cleaned,
                sampling_rate=int(round(self.__sampling_rate)),
                method=self.__decomposition_method
            )
            tonic = decomposition["EDA_Tonic"].to_numpy()
            phasic = decomposition["EDA_Phasic"].to_numpy()
        except Exception as e:
            log_with_context(f"GSR Decomposition exception: {e}", level=LogLevel.ERROR)
            return result

        # Statistical features
        result.gsr_mean = float(np.mean(cleaned))
        result.gsr_median = float(np.median(cleaned))
        result.gsr_std = float(np.std(cleaned, ddof=1))
        result.gsr_min = float(np.min(cleaned))
        result.gsr_max = float(np.max(cleaned))
        result.gsr_range = result.gsr_max - result.gsr_min
        result.gsr_rms = float(np.sqrt(np.mean(cleaned ** 2)))
        result.gsr_auc = float(np.trapezoid(cleaned, dx=1.0 / self.__sampling_rate))
        result.gsr_slope = float(stats.linregress(uniform_timestamps, cleaned).slope)

        result.scl_mean = float(np.mean(tonic))
        result.scl_std = float(np.std(tonic, ddof=1))

        try:
            _, scr_info = nk.eda_peaks(
                phasic,
                sampling_rate=int(round(self.__sampling_rate)),
                method="neurokit",
                amplitude_min=self.__scr_amplitude_min
            )
        except Exception as e:
            log_with_context(f"SCR info exception: {e}", level=LogLevel.ERROR)
            scr_info = {}

        amplitudes = np.asarray(scr_info.get("SCR_Amplitude", []), dtype=np.float64)
        rise_times = np.asarray(scr_info.get("SCR_RiseTime", []), dtype=np.float64)
        recovery_times = np.asarray(scr_info.get("SCR_RecoveryTime", []), dtype=np.float64)
        onsets = np.asarray(scr_info.get("SCR_Onsets", []), dtype=np.float64)
        peaks = np.asarray(scr_info.get("SCR_Peaks", []), dtype=np.float64)

        valid_responses = np.isfinite(amplitudes) & (amplitudes >= self.__scr_amplitude_min)
        amplitudes = amplitudes[valid_responses]
        rise_times = rise_times[valid_responses]
        recovery_times = recovery_times[valid_responses]
        onsets = onsets[valid_responses]
        peaks = peaks[valid_responses]

        valid_landmarks = (
                np.isfinite(onsets) &
                np.isfinite(peaks) &
                (onsets >= 0) &
                (peaks < len(phasic)) &
                (peaks > onsets)
        )

        amplitudes = amplitudes[valid_landmarks]
        rise_times = rise_times[valid_landmarks]
        recovery_times = recovery_times[valid_landmarks]
        onsets = onsets[valid_landmarks].astype(int)
        peaks = peaks[valid_landmarks].astype(int)

        result.scr_count = len(amplitudes)
        result.scr_frequency = result.scr_count / duration * 60.0 if duration > 0 else 0.0

        if result.scr_count > 0:
            result.scr_amplitude_mean = float(np.mean(amplitudes))
            result.scr_amplitude_max = float(np.max(amplitudes))

            valid_rise = rise_times[np.isfinite(rise_times)]
            if len(valid_rise):
                result.scr_rise_time = float(np.mean(valid_rise))

            valid_recovery = recovery_times[np.isfinite(recovery_times)]
            if len(valid_recovery):
                result.scr_recovery_time = float(np.mean(valid_recovery))

            areas = []
            for i, onset in enumerate(onsets):
                end = onsets[i + 1] if i + 1 < len(onsets) else len(phasic) - 1
                peak = peaks[i]

                if end <= peak or peak <= onset:
                    continue

                segment = phasic[onset:end + 1]
                segment = np.maximum(segment - phasic[onset], 0.0)
                area = np.trapezoid(segment, dx=1.0 / self.__sampling_rate)
                areas.append(float(area))

            result.scr_area = float(np.sum(areas))

        try:
            if np.std(phasic) > 1e-8:
                result.gsr_entropy = float(ant.sample_entropy(phasic, order=2))
        except Exception as e:
            log_with_context(f"GSR Entropy exception: {e}", level=LogLevel.ERROR)
            result.gsr_entropy = 0.0

        detrended_phasic = detrend(phasic)
        signs = np.sign(detrended_phasic)
        result.gsr_zero_crossings = int(np.sum(signs[1:] * signs[:-1] < 0))

        return result