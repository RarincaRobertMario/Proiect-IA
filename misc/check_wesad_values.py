"""
    Does a quick check of WESAD values.
        - RRM
"""

import pickle
import numpy as np

from common.config import WESAD_ROOT_PATH, DEFAULT_EDA_SAMPLING_RATE, DEFAULT_BVP_SAMPLING_RATE, \
    DEFAULT_LABEL_SAMPLING_RATE, DEFAULT_WINDOW_STEP_DURATION, DEFAULT_WINDOW_DURATION, DEFAULT_MIN_LABEL_RATIO, \
    DEFAULT_BASELINE_LABEL, DEFAULT_STRESS_LABEL

SUBJECT = "S2"
path = WESAD_ROOT_PATH / f"{SUBJECT}/{SUBJECT}.pkl"

with open(path, "rb") as f:
    data = pickle.load(f, encoding="latin1")

eda = np.asarray(data["signal"]["wrist"]["EDA"]).flatten()
bvp = np.asarray(data["signal"]["wrist"]["BVP"]).flatten()
labels = np.asarray(data["label"]).flatten()

print("\n--- WESAD DIAGNOSTICS ---")

print("Subject:", data["subject"])

print("\nArray lengths:")
print("EDA:", len(eda))
print("BVP:", len(bvp))
print("Labels:", len(labels))

print("\nEstimated durations:")
print("EDA:", len(eda) / DEFAULT_EDA_SAMPLING_RATE, "seconds")
print("BVP:", len(bvp) / DEFAULT_BVP_SAMPLING_RATE, "seconds")
print("Labels:", len(labels) / DEFAULT_LABEL_SAMPLING_RATE, "seconds")

print("\nEDA:")
print("Min:", np.nanmin(eda))
print("Max:", np.nanmax(eda))
print("Mean:", np.nanmean(eda))
print("Std:", np.nanstd(eda))
print("Finite:", np.isfinite(eda).mean())

print("\nBVP:")
print("Min:", np.nanmin(bvp))
print("Max:", np.nanmax(bvp))
print("Mean:", np.nanmean(bvp))
print("Std:", np.nanstd(bvp))
print("Finite:", np.isfinite(bvp).mean())

print("\nLabels:")
values, counts = np.unique(labels,return_counts=True)

for value, count in zip(values, counts):
    print(f"Label {value}: {count} ({count / DEFAULT_LABEL_SAMPLING_RATE:.2f} seconds)")

print("\n--- FIRST 10 WINDOWS ---")

for start in range(0, int(round(DEFAULT_WINDOW_STEP_DURATION * 10)), int(round(DEFAULT_WINDOW_STEP_DURATION))):
    end = start + 30

    label_start = int(start * DEFAULT_LABEL_SAMPLING_RATE)
    label_end = int(end * DEFAULT_LABEL_SAMPLING_RATE)
    window = labels[label_start:label_end]

    values, counts = np.unique(window,return_counts=True)

    distribution = { int(v): round(c / len(window), 3) for v, c in zip(values, counts)}

    print(f"{start:3}-{end:3}s: {distribution}")

valid_windows = {
    DEFAULT_BASELINE_LABEL: 0,
    DEFAULT_STRESS_LABEL:   0,
}

max_ratios = {
    DEFAULT_BASELINE_LABEL: 0.0,
    DEFAULT_STRESS_LABEL:   0.0,
}

best_windows = {
    DEFAULT_BASELINE_LABEL: None,
    DEFAULT_STRESS_LABEL:   None,
}

for start in np.arange(
    0,
    len(labels) / DEFAULT_LABEL_SAMPLING_RATE - DEFAULT_WINDOW_DURATION,
    int(round(DEFAULT_WINDOW_STEP_DURATION))
):
    start_idx = int(start * DEFAULT_LABEL_SAMPLING_RATE)
    end_idx = int((start + DEFAULT_WINDOW_DURATION) * DEFAULT_LABEL_SAMPLING_RATE)

    window = labels[start_idx:end_idx]

    baseline_ratio = np.mean(window == DEFAULT_BASELINE_LABEL)
    stress_ratio = np.mean(window == DEFAULT_STRESS_LABEL)

    if baseline_ratio > max_ratios[DEFAULT_BASELINE_LABEL]:
        max_ratios[DEFAULT_BASELINE_LABEL] = baseline_ratio
        best_windows[DEFAULT_BASELINE_LABEL] = start

    if stress_ratio > max_ratios[DEFAULT_STRESS_LABEL]:
        max_ratios[DEFAULT_STRESS_LABEL] = stress_ratio
        best_windows[DEFAULT_STRESS_LABEL] = start

    if baseline_ratio >= DEFAULT_MIN_LABEL_RATIO:
        valid_windows[DEFAULT_BASELINE_LABEL] += 1
    elif stress_ratio >= DEFAULT_MIN_LABEL_RATIO:
        valid_windows[DEFAULT_STRESS_LABEL] += 1

print("\n--- WINDOW LABEL DIAGNOSTICS ---")
print("Baseline windows:", valid_windows[DEFAULT_BASELINE_LABEL])
print("Stress windows:", valid_windows[DEFAULT_STRESS_LABEL])

print("\nMaximum baseline ratio:", max_ratios[DEFAULT_BASELINE_LABEL])
print("Best baseline window:", best_windows[DEFAULT_BASELINE_LABEL])

print("\nMaximum stress ratio:", max_ratios[DEFAULT_STRESS_LABEL])
print("Best stress window:", best_windows[DEFAULT_STRESS_LABEL])

print("\n--- LABEL TRANSITIONS ---")

changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1

for idx in changes[:50]:
    print(f"{idx / DEFAULT_LABEL_SAMPLING_RATE:9.2f}s | {labels[idx-1]} -> {labels[idx]}")
