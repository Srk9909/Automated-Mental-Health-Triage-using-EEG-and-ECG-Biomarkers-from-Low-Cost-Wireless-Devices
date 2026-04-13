"""
=============================================================================
STAGE 4: Model Training, LOSO Validation & Research Question Analysis
Project: Automated Mental Health Triage using EEG and ECG Biomarkers
Module:  7151CEM – Computing Individual Research Project
Student: Shivarama Krishna Porandla (16453337)
=============================================================================

This stage directly answers all three research questions:

  RQ1: EEG-only (PSD+DE) classification of Valence & Arousal
       vs. DREAMER medical-grade baseline (62.37% / 62.49%)

  RQ2: Ablation study — EEG-only vs ECG-only vs EEG+ECG fused
       Quantifies the precision gain from multi-modal fusion

  RQ3: Spearman + Pearson correlation between FAA and raw dominance scores
       with p-value significance test
"""

import numpy as np
import warnings
from scipy import stats
from sklearn.svm            import SVC
from sklearn.ensemble       import RandomForestClassifier
from sklearn.preprocessing  import StandardScaler
from sklearn.neighbors      import NearestNeighbors
from sklearn.metrics        import (accuracy_score, balanced_accuracy_score,
                                    f1_score, precision_score, recall_score,
                                    confusion_matrix)
from sklearn.pipeline       import Pipeline
import json, os

DREAMER_BASELINE = {'valence': 62.37, 'arousal': 62.49, 'dominance': 72.11}


# ── SMOTE (built-in — no imbalanced-learn needed) ────────────────────────────
# Reference: Chawla et al. (2002) JAIR 16:321-357

def _smote(X_tr: np.ndarray, y_tr: np.ndarray,
           k: int = 5, random_state: int = 42) -> tuple:
    """
    SMOTE oversampling on TRAINING DATA ONLY.

    Minority class is over-sampled by interpolation until both classes
    are equal in size:
        x_new = x_i + lambda * (x_nn - x_i),  lambda ~ Uniform(0,1)
    where x_nn is a randomly chosen k-nearest neighbour of x_i.

    Applied inside every LOSO fold on the training partition.
    The test partition is NEVER modified — prevents data leakage.
    """
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y_tr, return_counts=True)
    if len(classes) < 2 or counts[0] == counts[1]:
        return X_tr, y_tr                     # already balanced

    minority_cls = classes[np.argmin(counts)]
    n_min        = counts.min()
    n_maj        = counts.max()
    n_needed     = n_maj - n_min

    X_min    = X_tr[y_tr == minority_cls]
    actual_k = min(k, len(X_min) - 1)

    if actual_k < 1:
        # Edge case: too few minority samples — just duplicate
        reps    = int(np.ceil(n_needed / max(len(X_min), 1)))
        X_synth = np.tile(X_min, (reps, 1))[:n_needed]
    else:
        nn = NearestNeighbors(n_neighbors=actual_k + 1, algorithm='auto', n_jobs=1)
        nn.fit(X_min)
        _, indices = nn.kneighbors(X_min)     # (n_min, k+1); col-0 is self
        nn_idx  = indices[:, 1:]              # (n_min, k)
        X_synth = np.empty((n_needed, X_tr.shape[1]), dtype=X_tr.dtype)
        for i in range(n_needed):
            bi  = rng.integers(0, len(X_min))
            ki  = rng.integers(0, actual_k)
            lam = rng.uniform(0.0, 1.0)
            X_synth[i] = X_min[bi] + lam * (X_min[nn_idx[bi, ki]] - X_min[bi])

    y_synth      = np.full(n_needed, minority_cls, dtype=y_tr.dtype)
    X_resampled  = np.vstack([X_tr, X_synth])
    y_resampled  = np.concatenate([y_tr, y_synth])
    return X_resampled, y_resampled


def _imbalance_pct(y: np.ndarray) -> float:
    """Return majority-class percentage (100 = fully imbalanced)."""
    _, c = np.unique(y, return_counts=True)
    return float(c.max() / c.sum() * 100) if len(c) > 1 else 100.0


# ── Classifiers ──────────────────────────────────────────────────────────────

def _svm():
    return Pipeline([
        ('sc',  StandardScaler()),
        ('clf', SVC(kernel='rbf', C=1.0, gamma='scale',
                    class_weight='balanced', random_state=42))
    ])

def _rf():
    return Pipeline([
        ('sc',  StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                       random_state=42, n_jobs=-1))
    ])

MODELS = {'SVM': _svm, 'RandomForest': _rf}


# ── LOSO with SMOTE ──────────────────────────────────────────────────────────

def loso_cv(X, y, subject_ids, clf_factory, label=''):
    """
    Leave-One-Subject-Out cross-validation with SMOTE.

    Per-fold procedure:
      1. Split: 22 subjects train, 1 subject test.
      2. Apply SMOTE to TRAINING set only  → balanced classes.
      3. Train fresh classifier on balanced training set.
      4. Evaluate on the ORIGINAL (unmodified) test set.

    Metrics reported:
      - Accuracy          (standard — matches DREAMER baseline methodology)
      - Balanced Accuracy (BAC = mean recall per class — robust to imbalance)
      - Macro-F1          (equal weight to both classes)
      - Weighted-F1, Precision, Recall
    """
    unique = np.unique(subject_ids)
    per_acc, per_bac, per_f1_mac, per_f1_wt = [], [], [], []
    per_prec, per_rec = [], []
    all_true, all_pred = [], []
    smote_before, smote_after = [], []

    for sub in unique:
        test_m  = subject_ids == sub
        train_m = ~test_m
        X_tr, X_te = X[train_m], X[test_m]
        y_tr, y_te = y[train_m], y[test_m]

        if len(np.unique(y_tr)) < 2:
            continue

        # Record imbalance before SMOTE
        smote_before.append(_imbalance_pct(y_tr))

        # Apply SMOTE to training partition ONLY
        X_tr_s, y_tr_s = _smote(X_tr, y_tr, k=5, random_state=42)
        smote_after.append(_imbalance_pct(y_tr_s))

        clf = clf_factory()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            clf.fit(X_tr_s, y_tr_s)
        y_pr = clf.predict(X_te)

        per_acc.append(accuracy_score(y_te, y_pr) * 100)
        per_bac.append(balanced_accuracy_score(y_te, y_pr) * 100)
        per_f1_mac.append(f1_score(y_te, y_pr, average='macro',    zero_division=0) * 100)
        per_f1_wt.append( f1_score(y_te, y_pr, average='weighted', zero_division=0) * 100)
        per_prec.append(precision_score(y_te, y_pr, average='macro', zero_division=0) * 100)
        per_rec.append( recall_score(   y_te, y_pr, average='macro', zero_division=0) * 100)
        all_true.extend(y_te.tolist())
        all_pred.extend(y_pr.tolist())

    return {
        'label'                     : label,
        'per_subject_acc'           : per_acc,
        'per_subject_bac'           : per_bac,
        'per_subject_f1'            : per_f1_mac,
        'mean_accuracy'             : float(np.mean(per_acc)),
        'std_accuracy'              : float(np.std(per_acc)),
        'mean_bac'                  : float(np.mean(per_bac)),
        'std_bac'                   : float(np.std(per_bac)),
        'mean_f1'                   : float(np.mean(per_f1_mac)),
        'std_f1'                    : float(np.std(per_f1_mac)),
        'mean_f1_weighted'          : float(np.mean(per_f1_wt)),
        'mean_precision'            : float(np.mean(per_prec)),
        'mean_recall'               : float(np.mean(per_rec)),
        'all_true'                  : all_true,
        'all_pred'                  : all_pred,
        'smote_imbalance_before_pct': float(np.mean(smote_before)),
        'smote_imbalance_after_pct' : float(np.mean(smote_after)),
    }


# ── RQ1: EEG-only classification ─────────────────────────────────────────────

def run_rq1(data: dict) -> dict:
    """
    RQ1: How accurately do PSD+DE features from low-cost EEG classify
         Valence and Arousal vs medical-grade benchmarks?

    Runs SVM and RF on EEG-only features for Valence and Arousal.
    SMOTE applied inside every LOSO fold (training data only).
    Primary metric: Balanced Accuracy (BAC) — not inflated by class imbalance.
    """
    print("\n" + "="*65)
    print("  RQ1: EEG-Only Classification (PSD+DE) vs DREAMER Baseline")
    print("  [SMOTE applied inside every LOSO fold — training data only]")
    print("="*65)

    X   = data['X_eeg']
    sid = data['subject_ids']
    rq1 = {}

    for target in ('valence', 'arousal'):
        y  = data[f'y_{target}']
        ir = _imbalance_pct(y)
        print(f"\n  Target: {target.upper()}  "
              f"(global imbalance: {ir:.1f}% majority  "
              f"| DREAMER baseline: {DREAMER_BASELINE[target]:.2f}%)")
        for mname, mfac in MODELS.items():
            label = f"RQ1_{mname}_{target}"
            print(f"    [{mname}] LOSO + SMOTE running ...")
            res  = loso_cv(X, y, sid, mfac, label)
            rq1[label] = res
            d_acc = res['mean_accuracy'] - DREAMER_BASELINE[target]
            d_bac = res['mean_bac']      - DREAMER_BASELINE[target]
            sa = '+' if d_acc >= 0 else ''
            sb = '+' if d_bac >= 0 else ''
            print(f"    → Acc: {res['mean_accuracy']:.2f}% ±{res['std_accuracy']:.2f}%  "
                  f"BAC: {res['mean_bac']:.2f}%  "
                  f"F1(macro): {res['mean_f1']:.2f}%  "
                  f"vs baseline: {sa}{d_acc:.2f}% (Acc)  {sb}{d_bac:.2f}% (BAC)")
            print(f"       SMOTE: imbalance {res['smote_imbalance_before_pct']:.1f}% "
                  f"→ {res['smote_imbalance_after_pct']:.1f}% (per-fold train avg)")

    return rq1


# ── RQ2: Ablation — EEG vs ECG vs Fused ──────────────────────────────────────

def run_rq2(data: dict) -> dict:
    """
    RQ2: How much does EEG+ECG fusion improve high-risk state identification
         over single-modality baselines?

    Three modality conditions × 2 models × 3 targets = 18 experiments.
    SMOTE applied inside every LOSO fold (training data only).
    """
    print("\n" + "="*65)
    print("  RQ2: Ablation Study — EEG-Only vs ECG-Only vs Fused")
    print("  [SMOTE applied inside every LOSO fold — training data only]")
    print("="*65)

    modalities = {
        'EEG-only' : data['X_eeg'],
        'ECG-only' : data['X_ecg'],
        'Fused'    : data['X_fused'],
    }
    sid = data['subject_ids']
    rq2 = {}

    for target in ('valence', 'arousal', 'dominance'):
        y  = data[f'y_{target}']
        ir = _imbalance_pct(y)
        print(f"\n  Target: {target.upper()}  (global imbalance: {ir:.1f}% majority)")
        for mod_name, X in modalities.items():
            for mname, mfac in MODELS.items():
                label = f"RQ2_{mod_name}_{mname}_{target}"
                res   = loso_cv(X, y, sid, mfac, label)
                rq2[label] = res
                print(f"    {mod_name:<12} [{mname:<13}]  "
                      f"Acc: {res['mean_accuracy']:5.2f}%  "
                      f"BAC: {res['mean_bac']:5.2f}%  "
                      f"F1(mac): {res['mean_f1']:5.2f}%  "
                      f"Prec: {res['mean_precision']:5.2f}%")

    # Fusion gain in BAC (more meaningful than raw accuracy)
    print("\n  ── Fusion Gain in BAC (Fused − EEG-only) ──")
    for target in ('valence', 'arousal', 'dominance'):
        for mname in MODELS:
            eeg_bac = rq2[f"RQ2_EEG-only_{mname}_{target}"]['mean_bac']
            fus_bac = rq2[f"RQ2_Fused_{mname}_{target}"]['mean_bac']
            gain    = fus_bac - eeg_bac
            sign    = '+' if gain >= 0 else ''
            print(f"    {mname:<14} {target:<12} {sign}{gain:.2f}%")

    return rq2


# ── RQ3: FAA ↔ Dominance correlation ─────────────────────────────────────────

def run_rq3(data: dict) -> dict:
    """
    RQ3: Is there a significant correlation between frontal alpha asymmetry
         (FAA) indices and self-assessment dominance scores?

    Tests:
      Pearson  r  (linear relationship)
      Spearman ρ  (monotonic / rank-based, robust to outliers)

    Clinical interpretation:
      Positive FAA → left-approach motivation → higher perceived dominance
      Negative FAA → right-withdrawal bias    → lower perceived dominance
    """
    print("\n" + "="*65)
    print("  RQ3: Frontal Alpha Asymmetry ↔ Dominance Correlation")
    print("="*65)

    faa = data['faa_values']
    dom = data['dominance_scores']

    pear_r, pear_p = stats.pearsonr(faa, dom)
    spear_r, spear_p = stats.spearmanr(faa, dom)

    # Cohen's d proxy (effect size for correlation)
    n = len(faa)
    effect_pearson  = abs(pear_r)   # 0.1=small, 0.3=medium, 0.5=large
    effect_spearman = abs(spear_r)

    def interpret(r_abs):
        if r_abs >= 0.5:  return "Large"
        if r_abs >= 0.3:  return "Medium"
        if r_abs >= 0.1:  return "Small"
        return "Negligible"

    def sig(p):
        if p < 0.001: return "*** (p<0.001)"
        if p < 0.01:  return "**  (p<0.01)"
        if p < 0.05:  return "*   (p<0.05)"
        return "ns  (p≥0.05)"

    rq3 = {
        'n'                   : int(n),
        'pearson_r'           : float(pear_r),
        'pearson_p'           : float(pear_p),
        'spearman_rho'        : float(spear_r),
        'spearman_p'          : float(spear_p),
        'effect_size_pearson' : float(effect_pearson),
        'effect_size_spearman': float(effect_spearman),
        'faa_values'          : faa.tolist(),
        'dominance_scores'    : dom.tolist(),
    }

    print(f"\n  N = {n} observations (23 subjects × 18 clips)")
    print(f"\n  Pearson  r  = {pear_r:+.4f}  {sig(pear_p)}"
          f"  Effect: {interpret(effect_pearson)}")
    print(f"  Spearman ρ  = {spear_r:+.4f}  {sig(spear_p)}"
          f"  Effect: {interpret(effect_spearman)}")

    direction = "positive" if pear_r > 0 else "negative"
    print(f"\n  Interpretation:")
    print(f"    FAA shows a {direction} correlation with dominance scores.")
    if pear_p < 0.05:
        print(f"    The relationship is statistically significant (p<0.05).")
        print(f"    This supports RQ3: FAA is a meaningful dominance biomarker.")
    else:
        print(f"    The relationship is not statistically significant (p≥0.05).")
        print(f"    FAA alone may be insufficient as a dominance triage marker.")

    return rq3


# ── Master runner ─────────────────────────────────────────────────────────────

def run_all(data: dict, results_dir: str = 'results') -> dict:
    os.makedirs(results_dir, exist_ok=True)

    rq1 = run_rq1(data)
    rq2 = run_rq2(data)
    rq3 = run_rq3(data)

    all_results = {'rq1': rq1, 'rq2': rq2, 'rq3': rq3}

    # Serialise (strip non-JSON fields before saving)
    def serialise(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out[k] = serialise(v)
            elif isinstance(v, (np.integer, np.floating)):
                out[k] = v.item()
            elif isinstance(v, np.ndarray):
                out[k] = v.tolist()
            else:
                out[k] = v
        return out

    path = os.path.join(results_dir, 'all_results.json')
    with open(path, 'w') as f:
        json.dump(serialise(all_results), f, indent=2)
    print(f"\n[Stage 4] All results saved → {path}")

    return all_results


# ── Convenience: print overall summary ───────────────────────────────────────

def print_final_summary(all_results: dict):
    rq1 = all_results['rq1']
    rq2 = all_results['rq2']
    rq3 = all_results['rq3']

    print("\n" + "="*70)
    print("  FINAL RESULTS SUMMARY  (BAC = Balanced Accuracy, SMOTE corrected)")
    print("="*70)

    print("\n  ── RQ1: EEG-only vs DREAMER Baseline ──")
    for key in sorted(rq1):
        r      = rq1[key]
        parts  = key.split('_')
        target = parts[-1]
        model  = '_'.join(parts[1:-1])
        base   = DREAMER_BASELINE[target]
        d_acc  = r['mean_accuracy'] - base
        d_bac  = r['mean_bac']      - base
        sa = '+' if d_acc >= 0 else ''
        sb = '+' if d_bac >= 0 else ''
        print(f"    {model:<14} {target:<10}  "
              f"Acc={r['mean_accuracy']:.2f}%  BAC={r['mean_bac']:.2f}%  "
              f"ΔAcc={sa}{d_acc:.2f}%  ΔBAC={sb}{d_bac:.2f}%")

    print("\n  ── RQ2: Best Modality per Target (RF, BAC) ──")
    for target in ('valence', 'arousal', 'dominance'):
        row = []
        for mod in ('EEG-only', 'ECG-only', 'Fused'):
            k = f"RQ2_{mod}_RandomForest_{target}"
            row.append(f"{mod}={rq2[k]['mean_bac']:.2f}%")
        print(f"    {target:<12}: {' | '.join(row)}")

    print("\n  ── RQ3: FAA ↔ Dominance Correlation ──")
    print(f"    Pearson r  = {rq3['pearson_r']:+.4f}  p={rq3['pearson_p']:.4f}")
    print(f"    Spearman ρ = {rq3['spearman_rho']:+.4f}  p={rq3['spearman_p']:.4f}")
    print("="*70)
