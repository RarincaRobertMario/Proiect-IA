"""
    Converts MOD (modified) WESAD .csv files into

    Produces the table layout:
        subject_id, phase, label, window_start, window_end, label, gsr_*, ppg_*

    subject_id = ID of the subject (sXX)
    phase = Baseline (not stressed) / Stress
    label = 0 (not stressed) / 1 (stressed)
    window_start = start of the window.
    window_end = end of the window.

    Only `label` and the gsr_* / ppg_* columns are model inputs/targets; the rest
    is metadata and must be dropped from the feature matrix before training.

        - RRM
"""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from common.config import WESAD_MOD_ROOT_PATH, WESAD_MLP_ROOT_PATH, DEFAULT_WINDOW_DURATION, \
    DEFAULT_WINDOW_STEP_DURATION, DEFAULT_MIN_LABEL_RATIO, DEFAULT_BASELINE_LABEL, DEFAULT_STRESS_LABEL, \
    DEFAULT_EDA_SAMPLING_RATE, DEFAULT_BVP_SAMPLING_RATE, DEFAULT_LABEL_SAMPLING_RATE, DEFAULT_METADATA_COLUMNS
from common.logging_util import log_with_context, LogLevel
from processors.gsr_processor import GSRProcessor
from processors.ppg_processor import PPGProcessor

class WESADAdapter:
    """
        Converts WESAD subject data to .csv data.

        Attributes:
            __dataset_path      (Path):         Root path to the dataset containing the individual subject directories.
            __window_seconds    (float):        Window duration in seconds.
            __step_seconds      (float):        Window step duration in seconds.
            __min_label_ratio   (float):        The ratio (between 0 and 1) of how many labels of a certain type need to be
                                                in a window for it to be considered that label's type.
            __verbose           (bool):         Flag if the adapter should print out per-subject dictionaries.
            __gsr_proc          (GSRProcessor): Processor that converts GSR windows into features.
            __ppg_proc          (PPGProcessor): Processor that converts PPG windows into features.
            __normalize         (bool):         If the subjects should be normalized before saving.
            __baseline_phases   (tuple[str]):   Tuple of baseline phase names.

    """

    def __init__(
            self,
            dataset_path:       Path            = WESAD_MOD_ROOT_PATH,
            window_seconds:     int             = DEFAULT_WINDOW_DURATION,
            step_seconds:       int             = DEFAULT_WINDOW_STEP_DURATION,
            min_label_ratio:    float           = DEFAULT_MIN_LABEL_RATIO,
            verbose:            bool            = False,
            normalize:          bool            = True,
            baseline_phases:    tuple[str, ...] = ("Baseline",),
    ) -> None:
        """
            Args:
                dataset_path    (Path)      : folder containing S2/labels.csv;wrist_eda.csv;wrist_bvp.csv, etc.
                window_seconds  (int)       : Seconds of a window.
                step_seconds    (int)       : The step to take in seconds. If < window_seconds, then windows will overlap.
                min_label_ratio (float)     : fraction of a window's label samples that must be baseline (or stress)
                        for the window to be kept.
                verbose         (bool)      : print per-window feature dumps for the first three candidate windows of each
                        subject (debugging).
                normalize       (bool)      : If the subjects should be normalized before saving.
                baseline_phases (tuple[str]): Tuple of baseline phase names.
        """

        self.__dataset_path:    Path            = Path(dataset_path)
        self.__window_seconds:  float           = window_seconds
        self.__step_seconds:    float           = step_seconds
        self.__min_label_ratio: float           = min_label_ratio
        self.__verbose:         bool            = verbose
        self.__gsr_proc:        GSRProcessor    = GSRProcessor(window_duration_sec=window_seconds)
        self.__ppg_proc:        PPGProcessor    = PPGProcessor(window_duration_sec=window_seconds)
        self.__normalize:       bool            = normalize
        self.__baseline_phases: tuple[str, ...] = baseline_phases

    @staticmethod
    def _read_signal_csv(path: Path, preferred_names: tuple[str, ...] = ()) -> np.ndarray:
        """
            Read a single-channel signal CSV, tolerating a text header such as
            `BVP_wrist` followed by one value per row.

            If the file contains multiple columns, a preferred column name is
            selected where possible; otherwise the column with the most numeric
            values is used.

            Args:
                path            (Path)      : Path to the .csv file.
                preferred_names (tuple[str]): Tuple of preferred names to extract.
            Returns:
                np.ndarray: An array (1-dimensional) of the values.
        """

        if not path.is_file():
            raise FileNotFoundError(f"Required CSV not found: {path}")

        # Read without assuming a header: raw WESAD exports commonly have a
        # single textual first row naming the signal.
        frame = pd.read_csv(path, header=None, sep=None, engine="python")
        if frame.empty:
            raise ValueError(f"CSV contains no data: {path}")

        preferred = {name.lower() for name in preferred_names}
        selected = None

        # Also inspect the first row as a possible header/name.
        for col in frame.columns:
            first = str(frame.iloc[0, col]).strip().lower()
            if first in preferred:
                selected = col
                break

        if selected is None:
            numeric = frame.apply(pd.to_numeric, errors="coerce")
            counts = numeric.notna().sum()
            if counts.max() == 0:
                raise ValueError(f"No numeric signal values found in {path}")
            selected = counts.idxmax()
            values = numeric[selected].dropna().to_numpy(dtype=float)
        else:
            values = pd.to_numeric(frame[selected].iloc[1:], errors="coerce")
            values = values.dropna().to_numpy(dtype=float)

        if values.size == 0:
            raise ValueError(f"No numeric signal values found in {path}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values found in {path}")
        return values.reshape(-1)

    @staticmethod
    def _baseline_normalise(df: pd.DataFrame, features: list[str], phases: tuple[str, ...] = ("Baseline",)) -> pd.DataFrame:
        """
            Z-score each subject's features using only their baseline windows.
            Subjects without baseline windows receive NaN values.

            Args:
                df          (pd.Dataframe):     Dataframe of the features.
                features    (list[str]):        List of features names to normalise.
                phases      (tuple[str, ...]):  Name of the labels that count as 'baseline'.

            Returns:
                A dataframe of same size as 'df', with all 'features' normalized.
        """

        df = df.copy()

        base = df[df["phase"].isin(phases)]
        grouped = base.groupby("subject_id")[features]

        mean = grouped.mean()
        std = grouped.std()

        # Avoid division by zero and undefined standard deviations.
        std = std.where(std.notna() & (std > 0), 1.0)
        missing = sorted(set(df["subject_id"]) - set(mean.index))

        if missing:
            log_with_context(f"Baseline normalization: no baseline windows for {len(missing)} subject(s): {missing[:5]}", level=LogLevel.WARNING)

        keys = df["subject_id"].to_numpy()
        df[features] = (df[features].to_numpy(dtype=float) - mean.reindex(keys).to_numpy()) / std.reindex(keys).to_numpy()
        return df

    @classmethod
    def _load_subject(cls, path: Path) -> dict:
        """
            Load a subject directory containing labels.csv, wrist_eda.csv and
            wrist_bvp.csv. `path` is the subject directory, not a pickle file.

            Args:
                path (Path): Path to the subject directory.
            Returns:
                dict: Dictionary of 'subject' (str), 'eda' (array), 'bvp' (array) and 'labels' (array).
        """
        path = Path(path)
        if not path.is_dir():
            raise NotADirectoryError(f"Subject path must be a directory: {path}")

        return {
            "subject": path.name,
            "eda": cls._read_signal_csv(path / "wrist_eda.csv", ("eda_wrist", "wrist_eda", "eda")),
            "bvp": cls._read_signal_csv(path / "wrist_bvp.csv", ("bvp_wrist", "wrist_bvp", "bvp")),
            "labels": cls._read_signal_csv(path / "labels.csv", ("label", "labels")),
        }

    def _get_label(self, labels: Sequence[int]) -> int | None:
        """
            Returns the label (0 = baseline, 1 = stressed) of a window.
            Args:
                labels (Sequence[int]): Sequence of labels.

            Returns:
                0 if baseline (not stressed), 1 if stressed, None if neither, nor no labels given.
        """

        labels = np.asarray(labels)
        if labels.size == 0:
            return None
        if np.mean(labels == DEFAULT_BASELINE_LABEL) >= self.__min_label_ratio:
            return 0
        if np.mean(labels == DEFAULT_STRESS_LABEL) >= self.__min_label_ratio:
            return 1
        return None

    def _extract_window(self, eda_w: Sequence[float], bvp_w: Sequence[float]):
        """
            Extracts a window from EDA and BVP.
            Args:
                eda_w (Sequence[float]): EDA window.
                bvp_w (Sequence[float]): BVP window.

            Returns:
                Dictionary of "ppg_*" and "gsr_*", with * being the fields of GSRFeatures and PPGFeatures.
        """

        # Make sure they're the correct shape (list).
        eda_values = np.asarray(eda_w, dtype=float).reshape(-1)
        bvp_values = np.asarray(bvp_w, dtype=float).reshape(-1)

        # Make packets from EDA / BVP and then process them to get the window.
        gsr = self.__gsr_proc.process(eda_values)
        ppg = self.__ppg_proc.process(bvp_values)

        gsr_features = vars(gsr)
        ppg_features = vars(ppg)

        if self.__verbose:
            print("[GSR]", gsr_features)
            print("[PPG]", ppg_features)

        # A little check.
        if not np.isfinite(gsr.gsr_mean) or gsr.gsr_mean <= 0:
            return None
        if not np.isfinite(ppg.hr_mean) or ppg.hr_mean <= 0:
            return None

        return {
            **{f"gsr_{k}": v for k, v in gsr_features.items()},
            **{f"ppg_{k}": v for k, v in ppg_features.items()},
        }

    def process_subject(self, subject_path: str | Path) -> tuple[list, dict]:
        """
            Processes one subject.
            Args:
                subject_path (str | Path): Path to the subject.

            Returns:
                A tuple of: list of dicts (row of the subject, one dict per window), dict of statistics of the windows.
        """

        data = self._load_subject(Path(subject_path))
        subject = data["subject"]
        eda, bvp, labels = data["eda"], data["bvp"], data["labels"]

        duration = min(
            len(eda) / DEFAULT_EDA_SAMPLING_RATE,
            len(bvp) / DEFAULT_BVP_SAMPLING_RATE,
            len(labels) / DEFAULT_LABEL_SAMPLING_RATE,
        )

        win = self.__window_seconds
        n_eda = int(DEFAULT_EDA_SAMPLING_RATE * win)
        n_bvp = int(DEFAULT_BVP_SAMPLING_RATE * win)
        n_lab = int(DEFAULT_LABEL_SAMPLING_RATE * win)

        stats = dict(
            recording=subject, windows=0, ok=0, failed=0,
            rejected_label=0, rejected_length=0, baseline=0, stress=0,
            skipped=False,
        )
        rows = []

        start = 0.0
        while start + win <= duration:
            end = start + win
            stats["windows"] += 1

            eda_start, eda_end = round(start * DEFAULT_EDA_SAMPLING_RATE), round(end * DEFAULT_EDA_SAMPLING_RATE)
            bvp_start, bvp_end = round(start * DEFAULT_BVP_SAMPLING_RATE), round(end * DEFAULT_BVP_SAMPLING_RATE)
            lab_start, lab_end = round(start * DEFAULT_LABEL_SAMPLING_RATE), round(end * DEFAULT_LABEL_SAMPLING_RATE)

            eda_w = eda[eda_start:eda_end]
            bvp_w = bvp[bvp_start:bvp_end]
            lab_w = labels[lab_start:lab_end]
            start_next = start + self.__step_seconds

            if len(eda_w) != n_eda or len(bvp_w) != n_bvp or len(lab_w) != n_lab:
                stats["rejected_length"] += 1
                start = start_next
                continue

            label = self._get_label(lab_w)
            if label is None:
                stats["rejected_label"] += 1
                start = start_next
                continue

            phase = "Stress" if label == 1 else "Baseline"
            stats["stress" if label == 1 else "baseline"] += 1

            try:
                feats = self._extract_window(eda_w, bvp_w)
            except Exception as exc:
                if self.__verbose:
                    log_with_context(f"Exception: {subject} @ {start}s: {exc}", level=LogLevel.ERROR)
                feats = None

            if feats is None:
                stats["failed"] += 1
            else:
                stats["ok"] += 1
                rows.append({
                    "subject_id": subject,
                    "phase": phase,
                    "label": label,
                    "window_start": start,
                    "window_end": end,
                    **feats,
                })
            start = start_next

        return rows, stats

    def process_all(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
            Process every subject subdirectory in the dataset root.
            Returns:
                A tuple[Dataframe, Dataframe], first one being the features, and second being the diagnostics.
        """
        subject_dirs = sorted(
            path for path in self.__dataset_path.iterdir()
            if path.is_dir() and (path / "labels.csv").is_file()
        ) if self.__dataset_path.is_dir() else []

        if not subject_dirs:
            raise FileNotFoundError(f"No subject folders containing labels.csv found in {self.__dataset_path}")

        all_rows, all_stats = [], []
        for subject_dir in subject_dirs:
            try:
                rows, stats = self.process_subject(subject_dir)
            except Exception as exc:
                log_with_context(f"Exception: {subject_dir.name}: {exc}", level=LogLevel.ERROR)
                continue

            all_rows.extend(rows)
            all_stats.append(stats)
            usable = stats["baseline"] + stats["stress"]
            print(
                f"{stats['recording']}: features={stats['ok']}/{usable} usable "
                f"(baseline={stats['baseline']}, stress={stats['stress']}) | "
                f"{stats['windows'] - usable} windows skipped (other labels / transitions)"
            )

        if not all_rows:
            raise RuntimeError("No valid windows were extracted.")

        features_df = pd.DataFrame(all_rows)
        stats_df = pd.DataFrame(all_stats)

        if self.__normalize:
            # Exclude metadata columns from normalization.
            feature_columns = [
                col for col in features_df.columns
                if col not in DEFAULT_METADATA_COLUMNS
            ]

            features_df = self._baseline_normalise(
                df=features_df,
                features=feature_columns,
                phases=self.__baseline_phases,
            )

        return features_df, stats_df


if __name__ == "__main__":
    adapter = WESADAdapter()
    df, diag = adapter.process_all()

    output = WESAD_MLP_ROOT_PATH
    df.to_csv(output / "wesad_features.csv", index=False)
    diag.to_csv(output / "wesad_diagnostics.csv", index=False)

    print("\nDataset created:", df.shape)
    print("\nLabel distribution:\n", df["label"].value_counts())
    print("\nParticipants:", df["subject_id"].nunique())
    feature_cols = [c for c in df.columns if c.startswith(("gsr_", "ppg_"))]
    print("\nMissing feature values:", df[feature_cols].isna().sum().sum())