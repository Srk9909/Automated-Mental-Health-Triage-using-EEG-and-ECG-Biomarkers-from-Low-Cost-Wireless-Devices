"""
=============================================================================
STAGE 1: Data Acquisition & Loading
Project: Automated Mental Health Triage using EEG and ECG Biomarkers
         from Low-Cost Wireless Devices
Module:  7151CEM – Computing Individual Research Project
Student: Shivarama Krishna Porandla (16453337)
Supervisor: Sama Aleshaiker
=============================================================================

Dataset: DREAMER (Katsigiannis & Ramzan, 2018)
  - 23 participants, 18 film clips (audio-visual stimuli)
  - EEG: 14 channels @ 128 Hz  (Emotiv EPOC headset)
  - ECG: 2 channels  @ 256 Hz  (Shimmer2 sensor)
  - Self-assessment labels: Valence, Arousal, Dominance (1–5 scale)

Download DREAMER.mat from:
  https://zenodo.org/record/546113
"""

import os
import scipy.io
import numpy as np

EEG_CHANNELS      = ['AF3','F7','F3','FC5','T7','P7',
                      'O1','O2','P8','T8','FC6','F4','F8','AF4']
EEG_FS            = 128   # Hz
ECG_FS            = 256   # Hz
N_SUBJECTS        = 23
N_CLIPS           = 18


def load_dreamer_data(mat_path: str) -> list:
    """
    Parse DREAMER.mat and return a list of 23 subject dicts.

    Each dict contains:
      subject_id, age, gender,
      eeg_baseline[18], eeg_stimuli[18],
      ecg_baseline[18], ecg_stimuli[18],
      valence(18,), arousal(18,), dominance(18,)
    """
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(
            f"\n[ERROR] DREAMER.mat not found at: {mat_path}\n"
            "  Download from: https://zenodo.org/record/546113\n"
            "  Then place as: data/DREAMER.mat\n"
        )

    print(f"[STAGE 1] Loading DREAMER.mat from '{mat_path}' ...")
    raw     = scipy.io.loadmat(mat_path, simplify_cells=True)
    dreamer = raw['DREAMER']

    assert int(dreamer['noOfSubjects'])       == N_SUBJECTS
    assert int(dreamer['noOfVideoSequences']) == N_CLIPS
    assert int(dreamer['EEG_SamplingRate'])   == EEG_FS
    assert int(dreamer['ECG_SamplingRate'])   == ECG_FS

    subjects = []
    for i in range(N_SUBJECTS):
        p = dreamer['Data'][i]
        subjects.append({
            'subject_id'   : i + 1,
            'age'          : str(p.get('Age',    'N/A')),
            'gender'       : str(p.get('Gender', 'N/A')),
            'eeg_baseline' : [np.array(p['EEG']['baseline'][c], dtype=np.float64)
                              for c in range(N_CLIPS)],
            'eeg_stimuli'  : [np.array(p['EEG']['stimuli'][c],  dtype=np.float64)
                              for c in range(N_CLIPS)],
            'ecg_baseline' : [np.array(p['ECG']['baseline'][c], dtype=np.float64)
                              for c in range(N_CLIPS)],
            'ecg_stimuli'  : [np.array(p['ECG']['stimuli'][c],  dtype=np.float64)
                              for c in range(N_CLIPS)],
            'valence'      : np.array(p['ScoreValence'],   dtype=float),
            'arousal'      : np.array(p['ScoreArousal'],   dtype=float),
            'dominance'    : np.array(p['ScoreDominance'], dtype=float),
        })

    print(f"[STAGE 1] Loaded {N_SUBJECTS} subjects × {N_CLIPS} clips.")
    _print_label_stats(subjects)
    return subjects


def _print_label_stats(subjects):
    print("\n  === Label Distribution (raw 1-5 scale) ===")
    for name in ('valence', 'arousal', 'dominance'):
        arr = np.concatenate([s[name] for s in subjects])
        print(f"  {name.capitalize():10s}: mean={arr.mean():.2f} "
              f"std={arr.std():.2f}  min={arr.min():.0f}  "
              f"max={arr.max():.0f}  median={np.median(arr):.1f}")
    print()


def binarise_labels(subjects: list, threshold: float = None) -> list:
    """
    Convert 5-point VAD scores to binary risk categories.

    CLASS IMBALANCE FIX — Rank-based 50/50 split
    ─────────────────────────────────────────────
    Prior version used a fixed threshold of 3.0 (score >= 3 → 1), which
    produced severe class imbalance on the DREAMER dataset:
        Dominance: 77.1% class-1  → model predicted ALL samples as High
        Arousal:   72.5% class-1  → near-degenerate classifier
        Valence:   61.1% class-1  → mild imbalance

    The root cause: Likert-scale data has many tied scores at the median
    boundary (many participants score exactly 3), so score > median still
    leaves a large imbalance.

    Fix (threshold=None, default):
      All 414 samples are ranked by raw score. The top 50% by rank are
      assigned class 1 (high / risk-relevant), the bottom 50% class 0.
      Ties are broken deterministically via np.argsort stable sort.
      This guarantees EXACT 50/50 class balance regardless of distribution.

    A fixed threshold can still be passed explicitly for comparison, but
    a warning is printed if the majority-class fraction exceeds 65%.

    Clinical mapping:
      High arousal + Low valence = elevated distress proxy (triage priority)
    """
    print("\n  === Binarisation (Class Imbalance Fix: Rank-Based 50/50 Split) ===")
    for name in ('valence', 'arousal', 'dominance'):
        all_scores = np.concatenate([s[name] for s in subjects])
        n_total    = len(all_scores)

        if threshold is None:
            # Rank-based: top 50% → 1, bottom 50% → 0  (exact balance)
            all_labels             = np.zeros(n_total, dtype=int)
            top_half               = np.argsort(all_scores)[n_total // 2:]
            all_labels[top_half]   = 1
            strategy = "rank-50/50"
            # Distribute back per subject
            idx = 0
            for s in subjects:
                n_s                 = len(s[name])
                s[f'{name}_bin']    = all_labels[idx:idx + n_s].copy()
                idx                += n_s
        else:
            cut      = float(threshold)
            strategy = f"fixed={cut:.2f}"
            for s in subjects:
                s[f'{name}_bin'] = (s[name] > cut).astype(int)
            all_labels = np.concatenate([s[f'{name}_bin'] for s in subjects])

        n0 = int((all_labels == 0).sum())
        n1 = int((all_labels == 1).sum())
        majority_pct = max(n0, n1) / n_total * 100
        flag = (" [OK — exact 50/50]" if threshold is None else
                (" [OK]" if majority_pct <= 65 else
                 " [WARN: still imbalanced — SMOTE will compensate in Stage 4]"))
        print(f"  {name.capitalize():10s}: method={strategy}  "
              f"class_0={n0} ({100*n0/n_total:.1f}%)  "
              f"class_1={n1} ({100*n1/n_total:.1f}%){flag}")
    print()
    return subjects
