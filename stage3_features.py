"""
=============================================================================
STAGE 3: Feature Engineering & Multi-Modal Fusion
Project: Automated Mental Health Triage using EEG and ECG Biomarkers
Module:  7151CEM – Computing Individual Research Project
Student: Shivarama Krishna Porandla (16453337)
=============================================================================

EEG Features (per channel × 4 bands = 14×4 = 56 each):
  Power Spectral Density (PSD) — standard spectral measure
  Differential Entropy (DE)    — log-variance; superior for arousal (Zheng & Lu, 2015)
  Frontal Alpha Asymmetry (FAA) — (ln α_AF4 − ln α_AF3); valence proxy (Davidson, 1992)
  Total EEG features: 56 PSD + 56 DE + 1 FAA = 113

ECG / HRV Features:
  Time-domain : mean_RR, mean_HR, SDNN, RMSSD, pNN50
  Freq-domain : LF power, HF power, LF/HF ratio
  Total ECG features: 8

Fusion modes (for ablation study — Research Question 2):
  'eeg'   — 113 features
  'ecg'   —   8 features
  'fused' — 121 features (concatenation)

Research Question 3 (FAA ↔ Dominance correlation):
  Raw FAA values per clip stored in subject dict for correlation analysis.
"""

import numpy as np
from scipy.signal import butter, filtfilt, welch

EEG_FS       = 128
ECG_FS       = 256
EEG_CHANNELS = ['AF3','F7','F3','FC5','T7','P7',
                 'O1','O2','P8','T8','FC6','F4','F8','AF4']
FREQ_BANDS   = {'theta':(4,8), 'alpha':(8,13), 'beta':(13,30), 'gamma':(30,45)}

FAA_LEFT  = EEG_CHANNELS.index('AF3')   # 0
FAA_RIGHT = EEG_CHANNELS.index('AF4')   # 13


# ── helpers ──────────────────────────────────────────────────────────────────

def _bandpass_ch(ch, lo, hi, fs=EEG_FS, order=4):
    nyq  = fs / 2.0
    b, a = butter(order, [lo/nyq, hi/nyq], btype='band')
    return filtfilt(b, a, ch)


def _psd_band(ch, band, fs=EEG_FS):
    nperseg = min(len(ch), fs * 2)
    freqs, psd = welch(ch, fs=fs, nperseg=nperseg)
    idx = (freqs >= band[0]) & (freqs <= band[1])
    return float(np.mean(psd[idx])) if idx.any() else 0.0


def _de_band(ch, band, fs=EEG_FS):
    """Differential Entropy = 0.5 * log(2πe * var)"""
    filt = _bandpass_ch(ch, *band, fs)
    var  = np.var(filt)
    return float(0.5 * np.log(2 * np.pi * np.e * (var + 1e-12)))


# ── EEG features ─────────────────────────────────────────────────────────────

def extract_eeg_features(eeg: np.ndarray, fs: int = EEG_FS) -> np.ndarray:
    """
    Returns feature vector of length 113:
      [PSD×56, DE×56, FAA×1]
    """
    psd_feats, de_feats = [], []
    for ch_i in range(eeg.shape[1]):
        ch = eeg[:, ch_i]
        for band in FREQ_BANDS.values():
            psd_feats.append(_psd_band(ch, band, fs))
            de_feats.append(_de_band(ch, band, fs))

    # Frontal Alpha Asymmetry (RQ3 biomarker)
    alpha = FREQ_BANDS['alpha']
    p_right = _psd_band(eeg[:, FAA_RIGHT], alpha, fs)
    p_left  = _psd_band(eeg[:, FAA_LEFT],  alpha, fs)
    faa     = np.log(p_right + 1e-12) - np.log(p_left + 1e-12)

    return np.array(psd_feats + de_feats + [faa], dtype=np.float32)


def compute_faa_only(eeg: np.ndarray, fs: int = EEG_FS) -> float:
    """Return just the FAA scalar (used for RQ3 correlation analysis)."""
    alpha   = FREQ_BANDS['alpha']
    p_right = _psd_band(eeg[:, FAA_RIGHT], alpha, fs)
    p_left  = _psd_band(eeg[:, FAA_LEFT],  alpha, fs)
    return float(np.log(p_right + 1e-12) - np.log(p_left + 1e-12))


def get_eeg_feature_names() -> list:
    names = []
    for prefix in ('PSD', 'DE'):
        for ch in EEG_CHANNELS:
            for band in FREQ_BANDS:
                names.append(f"{prefix}_{ch}_{band}")
    names.append("FAA_alpha")
    return names   # length 113


# ── ECG / HRV features ───────────────────────────────────────────────────────

def _hrv_time(rr_ms):
    if len(rr_ms) < 2:
        return [0.0] * 5
    diff   = np.diff(rr_ms)
    mean_rr = float(np.mean(rr_ms))
    return [
        mean_rr,
        float(60000.0 / mean_rr) if mean_rr > 0 else 0.0,
        float(np.std(rr_ms, ddof=1)),
        float(np.sqrt(np.mean(diff**2))),
        float(100.0 * np.sum(np.abs(diff) > 50) / max(len(diff), 1)),
    ]


def _hrv_freq(rr_ms, fs_interp=4.0):
    if len(rr_ms) < 6:
        return [0.0, 0.0, 0.0]
    rr_s      = rr_ms / 1000.0
    cum_t     = np.cumsum(rr_s)
    t_uni     = np.arange(0, cum_t[-1], 1.0/fs_interp)
    if len(t_uni) < 8:
        return [0.0, 0.0, 0.0]
    interp    = np.interp(t_uni, cum_t, rr_s)
    nperseg   = min(len(interp), int(fs_interp * 60))
    freqs, psd = welch(interp, fs=fs_interp, nperseg=nperseg)
    def bp(lo, hi):
        idx = (freqs >= lo) & (freqs <= hi)
        _trapz = np.trapezoid
        return float(_trapz(psd[idx], freqs[idx])) if idx.any() else 0.0
    lf = bp(0.04, 0.15)
    hf = bp(0.15, 0.40)
    return [lf, hf, lf / (hf + 1e-12)]


def extract_ecg_features(rr_ms: np.ndarray) -> np.ndarray:
    """Returns HRV feature vector of length 8."""
    return np.array(_hrv_time(rr_ms) + _hrv_freq(rr_ms), dtype=np.float32)


def get_ecg_feature_names() -> list:
    return ['HRV_mean_rr','HRV_mean_hr','HRV_sdnn',
            'HRV_rmssd','HRV_pnn50',
            'HRV_lf','HRV_hf','HRV_lf_hf']


def get_all_feature_names() -> list:
    return get_eeg_feature_names() + get_ecg_feature_names()


# ── Build feature matrices (3 modes for RQ1 & RQ2 ablation) ─────────────────

def build_feature_matrix(subjects: list) -> dict:
    """
    Extract features for all subjects × clips and return 3 matrices:
      'eeg'   : (N, 113)
      'ecg'   : (N,   8)
      'fused' : (N, 121)  ← feature-level fusion (RQ2)

    Also returns:
      y_valence, y_arousal, y_dominance  : (N,) binary labels
      subject_ids                         : (N,) for LOSO split
      faa_values                          : (N,) raw FAA scalars (for RQ3)
      dominance_scores                    : (N,) raw 1-5 dominance (for RQ3)
    """
    eeg_rows, ecg_rows = [], []
    val_l, aro_l, dom_l, sid_l = [], [], [], []
    faa_vals, dom_raw = [], []

    n = len(subjects)
    for s in subjects:
        sid = s['subject_id']
        print(f"  [Stage 3] Feature extraction subject {sid:02d}/{n} ...", end='\r')
        for c in range(18):
            eeg_f = extract_eeg_features(s['eeg_clean'][c])
            ecg_f = extract_ecg_features(s['rr_ms'][c])
            eeg_rows.append(eeg_f)
            ecg_rows.append(ecg_f)
            val_l.append(s['valence_bin'][c])
            aro_l.append(s['arousal_bin'][c])
            dom_l.append(s['dominance_bin'][c])
            sid_l.append(sid)
            # Store raw FAA and raw dominance for RQ3
            faa_vals.append(float(eeg_f[-1]))          # last EEG feature = FAA
            dom_raw.append(float(s['dominance'][c]))    # raw 1-5 score

    X_eeg = np.vstack(eeg_rows)
    X_ecg = np.vstack(ecg_rows)
    X_fus = np.hstack([X_eeg, X_ecg])

    # Replace any NaN / Inf
    for X in (X_eeg, X_ecg, X_fus):
        np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

    y_val  = np.array(val_l, dtype=int)
    y_aro  = np.array(aro_l, dtype=int)
    y_dom  = np.array(dom_l, dtype=int)
    sids   = np.array(sid_l, dtype=int)
    faa_arr = np.array(faa_vals, dtype=float)
    dom_arr = np.array(dom_raw,  dtype=float)

    print(f"\n  [Stage 3] Feature matrix shapes:"
          f"  EEG={X_eeg.shape}  ECG={X_ecg.shape}  Fused={X_fus.shape}")

    return {
        'X_eeg'           : X_eeg,
        'X_ecg'           : X_ecg,
        'X_fused'         : X_fus,
        'y_valence'       : y_val,
        'y_arousal'       : y_aro,
        'y_dominance'     : y_dom,
        'subject_ids'     : sids,
        'faa_values'      : faa_arr,
        'dominance_scores': dom_arr,
    }