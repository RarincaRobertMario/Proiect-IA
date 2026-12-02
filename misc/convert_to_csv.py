"""
    Converts the WESAD .pkl files into .csv of interest (EDA, BVP, labels).
        - RRM
"""

import pickle
from pathlib import Path

import pandas as pd

from common.config import WESAD_ROOT_PATH, WESAD_MOD_ROOT_PATH

subject_dirs: list = sorted([d for d in WESAD_ROOT_PATH.iterdir() if d.is_dir() and d.name.startswith("S")])

for subj_dir in subject_dirs:
    subject_id: str = subj_dir.name
    pkl_file: Path = subj_dir / f"{subject_id}.pkl"

    if not pkl_file.exists():
        print(f"Skipping {subject_id}: Pickle file not found at {pkl_file}")
        continue

    print(f"Processing {subject_id}...")

    # Load the pickle file (using latin1 encoding for Python 2 compatibility).
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    # Extract required streams.
    labels = data['label']
    wrist_eda = data['signal']['wrist']['EDA']
    wrist_bvp = data['signal']['wrist']['BVP']
    # chest_eda = data['signal']['chest']['EDA']

    # Create output directory for this subject in WESAD_MOD.
    out_dir: Path = WESAD_MOD_ROOT_PATH / subject_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save each stream into its own clean CSV file.
    pd.DataFrame(labels, columns=['label']).to_csv(out_dir / 'labels.csv', index=False)
    pd.DataFrame(wrist_eda, columns=['EDA_wrist']).to_csv(out_dir / 'wrist_eda.csv', index=False)
    pd.DataFrame(wrist_bvp, columns=['BVP_wrist']).to_csv(out_dir / 'wrist_bvp.csv', index=False)
    # pd.DataFrame(chest_eda, columns=['EDA_chest']).to_csv(out_dir / 'chest_eda.csv', index=False)

    # Free up memory before moving to the next subject.
    del data

print("All subjects processed successfully!")