"""
    A PPG processor. Takes a sequence (~list) of PPG values (float), and returns a dataclass of features.
        - RRM
"""

from typing import Sequence
import numpy as np
import neurokit2 as nk
import antropy as ant
from scipy import stats

from analysis_dataclasses.ppg_features import PPGFeatures
from common.config import DEFAULT_BVP_SAMPLING_RATE, DEFAULT_WINDOW_DURATION, DEFAULT_MIN_BUFFER, DEFAULT_MIN_HR, \
    DEFAULT_MAX_HR, DEFAULT_NORMALIZE_AMPLITUDE, DEFAULT_ENTROPY_TOLERANCE_RATIO, DEFAULT_PROCESSING_RATE
from common.logging_util import log_with_context, LogLevel


class PPGProcessor:
    """
        PPG feature extraction.

        Sampling / processing rate in Hz.
        Window duration in seconds.
        Heart rate in BPM.
        If normalize_amplitude = True, then PPG values are adimensional.

        Attributes:
            __sampling_rate             (float) : Raw signal sampling rate in Hz.
            __processing_rate           (float) : Resampling/processing rate in Hz.
            __window_duration_sec       (float) : Analysis window duration in seconds.
            __min_samples               (int)   : Minimum required samples for processing.
            __min_hr                    (float) : Minimum physiological heart rate limit in BPM.
            __max_hr                    (float) : Maximum physiological heart rate limit in BPM.
            __normalize_amplitude       (bool)  : Whether to normalize the cleaned signal to unit variance.
            __entropy_tolerance_ratio   (float) : Sample-entropy tolerance as a fraction of signal std.
            __max_samples               (int)   : Maximum number of samples in the window.
    """

    def __init__(
        self,
        sampling_rate:              float = DEFAULT_BVP_SAMPLING_RATE,
        window_duration_sec:        float = DEFAULT_WINDOW_DURATION,
        processing_rate:            int = DEFAULT_PROCESSING_RATE,
        min_samples:                int = DEFAULT_MIN_BUFFER,
        min_hr:                     float = DEFAULT_MIN_HR,
        max_hr:                     float = DEFAULT_MAX_HR,
        normalize_amplitude:        bool = DEFAULT_NORMALIZE_AMPLITUDE,
        entropy_tolerance_ratio:    float = DEFAULT_ENTROPY_TOLERANCE_RATIO,
    ) -> None:
        """
            Initializes the PPG processor with signal processing parameters.

            Args:
                sampling_rate           (float) : Raw signal sampling rate in Hz. Defaults to 64.
                window_duration_sec     (float) : Analysis window duration in seconds. Defaults to 30.0.
                processing_rate         (int)   : Resampling rate for filtering and peak detection. Defaults to 64.
                min_samples             (int)   : Minimum number of valid samples required. Defaults to 100.
                min_hr                  (float) : Minimum physiological heart rate limit. Defaults to 40.0.
                max_hr                  (float) : Maximum physiological heart rate limit. Defaults to 200.0.
                normalize_amplitude     (bool)  : If True, divides the cleaned pulse signal by its standard deviation
                    to make amplitude/area features unit-free. Defaults to True.
                entropy_tolerance_ratio (float) : Sample-entropy tolerance as a fraction of signal std. Defaults to 0.2.
        """

        self.__sampling_rate:           float   = sampling_rate
        self.__processing_rate:         int     = processing_rate
        self.__window_duration_sec:     float   = window_duration_sec
        self.__min_samples:             int     = min_samples
        self.__min_hr:                  float   = min_hr
        self.__max_hr:                  float   = max_hr
        self.__normalize_amplitude:     bool    = normalize_amplitude
        self.__entropy_tolerance_ratio: float   = entropy_tolerance_ratio
        self.__max_samples:             int     = int(sampling_rate * window_duration_sec)

    def process(self, packets: Sequence[float]) -> PPGFeatures:
        """
            Processes a sequence of values to extract heart rate, PRV,
            pulse morphology, and entropy features.

            Args:
                packets (Sequence[float]): Sequence of floats containing PPG values.

            Returns:
                PPGFeatures: Extracted feature container with statistical, morphological, and temporal metrics.
        """

        result = PPGFeatures()

        if len(packets) < self.__min_samples:
            return result

        raw = np.asarray(packets, dtype=np.float64)

        # Filter out invalid or non-finite values
        valid = np.isfinite(raw)
        raw = raw[valid]

        if len(raw) < self.__min_samples:
            return result

        # Apply sliding window (take the most recent window if exceeding max samples)
        if len(raw) > self.__max_samples:
            raw = raw[-self.__max_samples:]

        if len(raw) < self.__min_samples:
            return result

        ppg = raw
        timestamps = np.arange(len(ppg)) / self.__sampling_rate
        duration = float(timestamps[-1])

        if duration < self.__window_duration_sec * 0.5:
            return result

        uniform_timestamps = np.arange(0.0, timestamps[-1], 1.0 / self.__processing_rate)

        if len(uniform_timestamps) < self.__min_samples:
            return result

        ppg = np.interp(uniform_timestamps, timestamps, ppg)

        try:
            cleaned = np.asarray(
                nk.ppg_clean(ppg, sampling_rate=self.__processing_rate, method="elgendi"),
                dtype=np.float64
            )
        except Exception as e:
            log_with_context(f"PPG clean exception: {e}", level=LogLevel.ERROR)
            return result

        if not np.all(np.isfinite(cleaned)) or np.std(cleaned) < 1e-8:
            return result

        if self.__normalize_amplitude:
            cleaned = cleaned / np.std(cleaned)

        try:
            _, peak_info = nk.ppg_peaks(
                cleaned,
                sampling_rate=self.__processing_rate,
                method="elgendi",
                correct_artifacts=False
            )
            peaks = np.asarray(peak_info["PPG_Peaks"], dtype=int)
        except Exception as e:
            log_with_context(f"PPG Peaks exception: {e}", level=LogLevel.ERROR)
            return result

        if len(peaks) < 3:
            return result

        # Calculate pulse intervals
        peak_times = uniform_timestamps[peaks]
        intervals = np.diff(peak_times) * 1000.0

        # Physiological plausibility.
        valid_intervals = (
                (intervals >= 60000.0 / self.__max_hr) &
                (intervals <= 60000.0 / self.__min_hr)
        )

        # Local median artifact rejection.
        window_size = 5
        for i in range(len(intervals)):
            lo = max(0, i - window_size // 2)
            hi = min(len(intervals), i + window_size // 2 + 1)
            neighbours = intervals[lo:hi]

            if len(neighbours) < 3:
                continue

            local_median = np.median(neighbours)
            if local_median <= 0:
                valid_intervals[i] = False
                continue

            deviation = abs(intervals[i] - local_median) / local_median
            if deviation > 0.30:
                valid_intervals[i] = False

        # Heart rate metrics
        heart_rates = 60000.0 / intervals
        valid_hr = heart_rates[valid_intervals]

        if len(valid_hr) >= 2:
            result.hr_mean = float(np.mean(valid_hr))
            result.hr_std = float(np.std(valid_hr, ddof=1))
            result.hr_min = float(np.min(valid_hr))
            result.hr_max = float(np.max(valid_hr))
            result.hr_median = float(np.median(valid_hr))

            interval_midpoints = (peak_times[:-1] + peak_times[1:]) / 2.0
            valid_midpoints = interval_midpoints[valid_intervals]

            result.hr_slope = float(
                stats.linregress(valid_midpoints, valid_hr).slope
            )

        # PRV metrics
        adjacent_valid = valid_intervals[:-1] & valid_intervals[1:]
        successive_differences = np.diff(intervals)[adjacent_valid]
        valid_pi = intervals[valid_intervals]

        if len(valid_pi) >= 3:
            mean_pi = float(np.mean(valid_pi))
            result.prv_mean = mean_pi
            result.prv_median = float(np.median(valid_pi))
            result.prv_sdnn = float(np.std(valid_pi, ddof=1))
            result.prv_cv = result.prv_sdnn / mean_pi if mean_pi > 0 else 0.0

        if len(successive_differences) >= 2:
            result.prv_rmssd = float(np.sqrt(np.mean(successive_differences ** 2)))
            result.prv_sdsd = float(np.std(successive_differences, ddof=1))
            result.prv_pnn50 = float(np.mean(np.abs(successive_differences) > 50.0) * 100.0)

        # Detect pulse onsets
        onsets = []
        for i in range(len(peaks) - 1):
            left = peaks[i]
            right = peaks[i + 1]

            if right <= left + 1:
                continue

            onset = left + int(np.argmin(cleaned[left:right + 1]))
            onsets.append(onset)

        onsets_arr = np.asarray(onsets, dtype=int)

        # Pulse morphology
        amplitudes = []
        systolic_amplitudes = []
        rise_times = []
        decay_times = []
        widths = []
        areas = []

        for i in range(len(onsets_arr) - 1):
            onset = onsets_arr[i]
            peak = peaks[i + 1]
            next_onset = onsets_arr[i + 1]

            if not (onset < peak < next_onset):
                continue

            baseline = cleaned[onset]
            systolic = cleaned[peak]
            amplitude = systolic - baseline

            if amplitude <= 0:
                continue

            amplitudes.append(float(amplitude))
            systolic_amplitudes.append(float(systolic))
            rise_times.append((peak - onset) / self.__processing_rate)
            decay_times.append((next_onset - peak) / self.__processing_rate)

            half_level = baseline + amplitude * 0.5
            segment = cleaned[onset:next_onset + 1]
            above = np.flatnonzero(segment >= half_level)

            if len(above) >= 2:
                widths.append((above[-1] - above[0]) / self.__processing_rate)

            area_segment = np.maximum(segment - baseline, 0.0)
            areas.append(float(np.trapezoid(area_segment, dx=1.0 / self.__processing_rate)))

        # Aggregate morphology
        if amplitudes:
            result.pulse_amplitude_mean = float(np.mean(amplitudes))
            result.pulse_amplitude_std = float(np.std(amplitudes, ddof=1)) if len(amplitudes) > 1 else 0.0
            result.pulse_systolic_amplitude = float(np.mean(systolic_amplitudes))

        if rise_times:
            result.pulse_rise_time = float(np.mean(rise_times))

        if decay_times:
            result.pulse_decay_time = float(np.mean(decay_times))

        if widths:
            result.pulse_width_mean = float(np.mean(widths))

        if areas:
            result.pulse_area_mean = float(np.mean(areas))

        # Signal entropy
        try:
            if np.std(cleaned) > 1e-8:
                entropy = float(
                    ant.sample_entropy(
                        cleaned,
                        order=2,
                        tolerance=self.__entropy_tolerance_ratio * np.std(cleaned),
                    )
                )
                result.pulse_entropy = entropy if np.isfinite(entropy) else 0.0
        except Exception as e:
            log_with_context(f"PPG Entropy exception: {e}", level=LogLevel.ERROR)
            result.pulse_entropy = 0.0

        return result