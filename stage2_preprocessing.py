"""
=============================================================================
STAGE 2: Signal Preprocessing
Project: Automated Mental Health Triage using EEG and ECG Biomarkers
Module:  7151CEM – Computing Individual Research Project
Student: Shivarama Krishna Porandla (16453337)
=============================================================================

EEG Pipeline:
  1. Bandpass filter  4–45 Hz  (Butterworth order-4, zero-phase)
  2. Baseline subtraction (mean of neutral baseline clip)
  3. Amplitude artefact flagging (|signal| > 100 µV)

ECG Pipeline:
  1. High-pass  0.5 Hz  (removes baseline wander / DC drift)
  2. Bandpass   0.5–40 Hz
  3. Pan-Tompkins R-peak detection (Pan & Tompkins, 1985)
  4. RR-interval series extraction (ms)
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

EEG_FS = 128
ECG_FS = 256


# ── Generic filters ──────────────────────────────────────────────────────────

def _butter_bandpass(signal, lo, hi, fs, order=4):
    nyq  = fs / 2.0
    b, a = butter(order, [lo/nyq, hi/nyq], btype='band')
    if signal.ndim == 1:
        return filtfilt(b, a, signal)
    return np.apply_along_axis(lambda c: filtfilt(b, a, c), 0, signal)


def _butter_highpass(signal, cutoff, fs, order=4):
    nyq  = fs / 2.0
    b, a = butter(order, cutoff/nyq, btype='high')
    return filtfilt(b, a, signal)


# ── EEG ──────────────────────────────────────────────────────────────────────

def preprocess_eeg(stim: np.ndarray, base: np.ndarray,
                   fs: int = EEG_FS) -> tuple:
    """
    Returns (eeg_clean (M,14), bad_mask (M,) bool)
    """
    stim_f = _butter_bandpass(stim, 4.0, 45.0, fs)
    base_f = _butter_bandpass(base, 4.0, 45.0, fs)
    corrected = stim_f - base_f.mean(axis=0)
    bad_mask  = np.any(np.abs(corrected) > 100.0, axis=1)
    return corrected, bad_mask


# ── ECG / Pan-Tompkins ───────────────────────────────────────────────────────

def _pan_tompkins(ecg_ch: np.ndarray, fs: int) -> np.ndarray:
    """Simplified Pan-Tompkins QRS detector; returns R-peak sample indices."""
    # 1. Bandpass 5-15 Hz
    bp  = _butter_bandpass(ecg_ch, 5.0, 15.0, fs)
    # 2. Derivative
    d   = np.diff(bp, prepend=bp[0])
    # 3. Square
    sq  = d ** 2
    # 4. Moving-window integration (~150 ms)
    win = max(1, int(0.150 * fs))
    mwi = np.convolve(sq, np.ones(win)/win, mode='same')
    # 5. Peak detection (min distance 200 ms)
    peaks, _ = find_peaks(mwi,
                          height=0.5 * mwi.max(),
                          distance=int(0.20 * fs))
    return peaks


def preprocess_ecg(stim: np.ndarray, fs: int = ECG_FS) -> tuple:
    """
    Returns (ecg_filtered (M,2), r_peaks (array), rr_ms (array))
    """
    ch1 = _butter_highpass(stim[:, 0], 0.5, fs)
    ch2 = _butter_highpass(stim[:, 1], 0.5, fs)
    ch1 = _butter_bandpass(ch1, 0.5, 40.0, fs)
    ch2 = _butter_bandpass(ch2, 0.5, 40.0, fs)
    ecg_f   = np.column_stack([ch1, ch2])
    r_peaks = _pan_tompkins(ch1, fs)
    rr_ms   = (np.diff(r_peaks) / fs * 1000.0) if len(r_peaks) >= 2 else np.array([])
    return ecg_f, r_peaks, rr_ms


# ── Batch ─────────────────────────────────────────────────────────────────────

def preprocess_all(subjects: list) -> list:
    """Run full preprocessing for every subject × clip. Updates dicts in-place."""
    n = len(subjects)
    for s in subjects:
        sid = s['subject_id']
        print(f"  [Stage 2] Preprocessing subject {sid:02d}/{n} ...", end='\r')
        eeg_c, eeg_b, ecg_c, rp_l, rr_l = [], [], [], [], []
        for c in range(18):
            ec, bm = preprocess_eeg(s['eeg_stimuli'][c], s['eeg_baseline'][c])
            ef, rp, rr = preprocess_ecg(s['ecg_stimuli'][c])
            eeg_c.append(ec); eeg_b.append(bm)
            ecg_c.append(ef); rp_l.append(rp); rr_l.append(rr)
        s['eeg_clean'] = eeg_c
        s['eeg_bad']   = eeg_b
        s['ecg_clean'] = ecg_c
        s['r_peaks']   = rp_l
        s['rr_ms']     = rr_l
    print(f"  [Stage 2] Preprocessing complete for all {n} subjects.     ")
    return subjects
