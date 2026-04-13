"""
=============================================================================
STAGE 5: Visualisation & Report Figures
Project: Automated Mental Health Triage using EEG and ECG Biomarkers
Module:  7151CEM – Computing Individual Research Project
Student: Shivarama Krishna Porandla (16453337)
=============================================================================

Generates all figures needed for CW2 (presentation) and CW3 (report):

  fig1_rq1_eeg_accuracy.png      — RQ1: EEG-only accuracy vs DREAMER baseline
  fig2_rq2_ablation.png          — RQ2: EEG vs ECG vs Fused per target
  fig3_rq2_fusion_gain.png       — RQ2: Fusion gain heatmap
  fig4_rq3_faa_scatter.png       — RQ3: FAA vs Dominance scatter + regression
  fig5_rq3_faa_boxplot.png       — RQ3: FAA distribution by dominance class
  fig6_confusion_matrices.png    — Best model (RF-Fused) all 3 targets
  fig7_per_subject_accuracy.png  — Per-subject LOSO accuracy box plots
  fig8_feature_importance.png    — RF feature importances (top 20, arousal)
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from sklearn.ensemble       import RandomForestClassifier
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics        import confusion_matrix, ConfusionMatrixDisplay
from scipy                  import stats

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family'     : 'DejaVu Sans',
    'font.size'       : 10,
    'axes.titlesize'  : 11,
    'axes.labelsize'  : 10,
    'figure.dpi'      : 150,
    'figure.facecolor': 'white',
    'axes.spines.top' : False,
    'axes.spines.right': False,
})

BLUE   = '#2563EB'
ORANGE = '#EA580C'
GREEN  = '#16A34A'
RED    = '#DC2626'
PURPLE = '#7C3AED'
GREY   = '#6B7280'

# Matplotlib compatibility: 'tick_labels' introduced in 3.9; older versions use 'labels'
import matplotlib
_mpl_ver = tuple(int(x) for x in matplotlib.__version__.split('.')[:2])
_BOXPLOT_LABELS_KW = 'tick_labels' if _mpl_ver >= (3, 9) else 'labels'

PALETTE = {'SVM': BLUE, 'RandomForest': ORANGE,
           'EEG-only': BLUE, 'ECG-only': GREEN, 'Fused': PURPLE}
BASELINE = {'valence': 62.37, 'arousal': 62.49, 'dominance': 72.11}
TARGETS  = ['valence', 'arousal', 'dominance']
MODELS   = ['SVM', 'RandomForest']

OUT = 'results'


def _save(name):
    path = os.path.join(OUT, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Stage 5] Saved → {path}")


# ── Fig 1: RQ1 — EEG-only vs baseline ────────────────────────────────────────

def fig1_rq1(rq1: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('RQ1: EEG-Only Classification vs DREAMER Baseline\n'
                 'Accuracy & Balanced Accuracy (SMOTE corrected)',
                 fontsize=11, fontweight='bold')

    x = np.arange(len(MODELS))
    w = 0.3

    for ax, target in zip(axes, ('valence', 'arousal')):
        accs = [rq1[f'RQ1_{m}_{target}']['mean_accuracy'] for m in MODELS]
        bacs = [rq1[f'RQ1_{m}_{target}']['mean_bac']      for m in MODELS]
        stda = [rq1[f'RQ1_{m}_{target}']['std_accuracy']  for m in MODELS]
        stdb = [rq1[f'RQ1_{m}_{target}']['std_bac']       for m in MODELS]

        b1 = ax.bar(x - w/2, accs, w, label='Accuracy',
                    color=BLUE,  yerr=stda, capsize=5,
                    error_kw={'lw':1.2}, edgecolor='white')
        b2 = ax.bar(x + w/2, bacs, w, label='Balanced Acc (BAC)',
                    color=GREEN, yerr=stdb, capsize=5,
                    error_kw={'lw':1.2}, edgecolor='white')

        base = BASELINE[target]
        ax.axhline(base, color=RED, linestyle='--', linewidth=2,
                   label=f'DREAMER Baseline ({base:.2f}%)')

        for bars, vals in [(b1, accs), (b2, bacs)]:
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 1.2,
                        f'{v:.1f}%', ha='center', va='bottom',
                        fontsize=8, fontweight='bold')

        ax.set_title(f'{target.capitalize()} Classification')
        ax.set_ylabel('LOSO Score (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)
        ax.set_ylim(30, 110)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    _save('fig1_rq1_eeg_accuracy.png')


# ── Fig 2: RQ2 — Ablation bar chart ──────────────────────────────────────────

def fig2_rq2_ablation(rq2: dict):
    modalities = ['EEG-only', 'ECG-only', 'Fused']
    fig, axes  = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    fig.suptitle('RQ2: Modality Ablation Study — Balanced Accuracy per Target & Model\n'
                 '(SMOTE corrected)',
                 fontsize=11, fontweight='bold')

    x = np.arange(len(modalities))
    w = 0.35

    for ax, target in zip(axes, TARGETS):
        for mname, offset in zip(MODELS, [-w/2, w/2]):
            bacs = [rq2[f'RQ2_{mod}_{mname}_{target}']['mean_bac']
                    for mod in modalities]
            stds = [rq2[f'RQ2_{mod}_{mname}_{target}']['std_bac']
                    for mod in modalities]
            ax.bar(x + offset, bacs, w, label=mname,
                   color=PALETTE[mname], yerr=stds, capsize=4,
                   error_kw={'lw': 1}, edgecolor='white')

        ax.axhline(BASELINE[target], color=RED, linestyle='--',
                   linewidth=1.5, label=f"Baseline {BASELINE[target]:.1f}%")
        ax.set_xticks(x)
        ax.set_xticklabels(modalities)
        ax.set_title(target.capitalize())
        ax.set_ylabel('Balanced Accuracy (%)')
        ax.set_ylim(30, 110)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    _save('fig2_rq2_ablation.png')


# ── Fig 3: RQ2 — Fusion gain heatmap ─────────────────────────────────────────

def fig3_rq2_heatmap(rq2: dict):
    gains = np.zeros((len(MODELS), len(TARGETS)))
    for i, m in enumerate(MODELS):
        for j, t in enumerate(TARGETS):
            eeg = rq2[f'RQ2_EEG-only_{m}_{t}']['mean_bac']
            fus = rq2[f'RQ2_Fused_{m}_{t}']['mean_bac']
            gains[i, j] = fus - eeg

    fig, ax = plt.subplots(figsize=(7, 3.5))
    im = ax.imshow(gains, cmap='RdYlGn', vmin=-5, vmax=10, aspect='auto')
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([t.capitalize() for t in TARGETS])
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS)
    ax.set_title('RQ2: Fusion Gain in Balanced Accuracy (Fused − EEG-only, SMOTE corrected)',
                 fontsize=10, fontweight='bold')
    plt.colorbar(im, ax=ax, label='BAC gain (%)')
    for i in range(len(MODELS)):
        for j in range(len(TARGETS)):
            sign = '+' if gains[i,j] >= 0 else ''
            ax.text(j, i, f'{sign}{gains[i,j]:.2f}%',
                    ha='center', va='center', fontsize=11, fontweight='bold',
                    color='black')
    _save('fig3_rq2_fusion_gain.png')


# ── Fig 4: RQ3 — FAA vs Dominance scatter ────────────────────────────────────

def fig4_rq3_scatter(rq3: dict):
    faa = np.array(rq3['faa_values'])
    dom = np.array(rq3['dominance_scores'])

    # Remove outliers for visualisation (keep within 3σ)
    mask = (np.abs(stats.zscore(faa)) < 3)
    faa_v, dom_v = faa[mask], dom[mask]

    slope, intercept, *_ = stats.linregress(faa_v, dom_v)
    x_line = np.linspace(faa_v.min(), faa_v.max(), 200)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(faa_v, dom_v, alpha=0.3, s=18, color=BLUE, label='Observations')
    ax.plot(x_line, slope*x_line + intercept, color=RED,
            linewidth=2, label='Linear fit')

    pr = rq3['pearson_r'];  pp = rq3['pearson_p']
    sr = rq3['spearman_rho']; sp = rq3['spearman_p']

    def sig(p):
        return '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'ns'))

    ax.set_xlabel('Frontal Alpha Asymmetry (FAA = ln α_AF4 − ln α_AF3)')
    ax.set_ylabel('Self-Assessment Dominance Score (1–5)')
    ax.set_title('RQ3: Frontal Alpha Asymmetry vs Dominance\n'
                 f'Pearson r={pr:+.3f} {sig(pp)}   '
                 f'Spearman ρ={sr:+.3f} {sig(sp)}',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Annotation box
    txt = (f"Pearson r = {pr:+.4f}  (p={pp:.4f}) {sig(pp)}\n"
           f"Spearman ρ = {sr:+.4f}  (p={sp:.4f}) {sig(sp)}\n"
           f"N = {rq3['n']} (23 subjects × 18 clips)")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes,
            verticalalignment='top', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    _save('fig4_rq3_faa_scatter.png')


# ── Fig 5: RQ3 — FAA by dominance class ──────────────────────────────────────

def fig5_rq3_boxplot(rq3: dict, data: dict):
    faa     = data['faa_values']
    dom_bin = data['y_dominance']

    # Clip outliers at 1st/99th percentile for display
    p1, p99 = np.percentile(faa, 1), np.percentile(faa, 99)
    mask    = (faa >= p1) & (faa <= p99)
    low_faa  = faa[mask & (dom_bin == 0)]
    high_faa = faa[mask & (dom_bin == 1)]

    fig, ax = plt.subplots(figsize=(5, 5))
    bp = ax.boxplot([low_faa, high_faa],
                    **{_BOXPLOT_LABELS_KW: ['Low Dominance\n(<= median)',
                                            'High Dominance\n(> median)']},
                    patch_artist=True, widths=0.5,
                    medianprops={'color':'black','linewidth':2})
    bp['boxes'][0].set_facecolor('#BFDBFE')
    bp['boxes'][1].set_facecolor('#FCA5A5')

    t, p = stats.ttest_ind(low_faa, high_faa)
    sig_str = '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'ns'))
    ax.set_title(f'RQ3: FAA Distribution by Dominance Class\n'
                 f'(Median-split labels)  t={t:.2f}, p={p:.4f} {sig_str}',
                 fontsize=10, fontweight='bold')
    ax.set_ylabel('Frontal Alpha Asymmetry (FAA)')
    ax.grid(axis='y', alpha=0.3)
    _save('fig5_rq3_faa_boxplot.png')


# ── Fig 6: Confusion matrices — Best model (RF-Fused) ────────────────────────

def fig6_confusion(rq2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle('Confusion Matrices — RandomForest + Fused Features (LOSO, SMOTE corrected)',
                 fontsize=11, fontweight='bold')

    for ax, target in zip(axes, TARGETS):
        key = f"RQ2_Fused_RandomForest_{target}"
        res = rq2[key]
        cm  = confusion_matrix(res['all_true'], res['all_pred'])
        disp = ConfusionMatrixDisplay(cm, display_labels=['Low (0)', 'High (1)'])
        disp.plot(ax=ax, colorbar=False, cmap='Blues')
        acc = res['mean_accuracy']
        bac = res['mean_bac']
        ax.set_title(f'{target.capitalize()}\nAcc={acc:.1f}%  BAC={bac:.1f}%',
                     fontsize=10)

    _save('fig6_confusion_matrices.png')


# ── Fig 7: Per-subject accuracy distribution ──────────────────────────────────

def fig7_per_subject(rq2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    fig.suptitle('Per-Subject LOSO Balanced Accuracy — Fused Features (SMOTE corrected)',
                 fontsize=11, fontweight='bold')

    for ax, target in zip(axes, TARGETS):
        data_dict = {m: rq2[f'RQ2_Fused_{m}_{target}']['per_subject_bac']
                     for m in MODELS}
        bp = ax.boxplot(list(data_dict.values()),
                        **{_BOXPLOT_LABELS_KW: list(data_dict.keys())},
                        patch_artist=True, widths=0.4,
                        medianprops={'color':'black','linewidth':2})
        for patch, m in zip(bp['boxes'], MODELS):
            patch.set_facecolor(PALETTE[m])
            patch.set_alpha(0.75)
        ax.axhline(BASELINE[target], color=RED, linestyle='--', linewidth=1.5,
                   label=f"Baseline {BASELINE[target]:.1f}%")
        ax.set_title(target.capitalize())
        ax.set_ylabel('Balanced Accuracy (%)')
        ax.set_ylim(0, 115)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    _save('fig7_per_subject_accuracy.png')


# ── Fig 8: Feature importance ─────────────────────────────────────────────────

def fig8_feature_importance(data: dict, feature_names: list):
    X   = StandardScaler().fit_transform(data['X_eeg'])
    y   = data['y_arousal']
    rf  = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    imp     = rf.feature_importances_
    top_idx = np.argsort(imp)[::-1][:20]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(20), imp[top_idx[::-1]], color=BLUE, edgecolor='white')
    ax.set_yticks(range(20))
    ax.set_yticklabels([feature_names[i] for i in top_idx[::-1]], fontsize=8)
    ax.set_xlabel('Mean Decrease in Impurity (Gini Importance)')
    ax.set_title('Top 20 EEG Feature Importances\n'
                 'RandomForest — Arousal Target', fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    _save('fig8_feature_importance.png')


# ── Master ────────────────────────────────────────────────────────────────────

def generate_all_figures(all_results: dict, data: dict, feature_names: list):
    os.makedirs(OUT, exist_ok=True)
    print("\n[Stage 5] Generating all report figures ...")
    rq1 = all_results['rq1']
    rq2 = all_results['rq2']
    rq3 = all_results['rq3']

    fig1_rq1(rq1)
    fig2_rq2_ablation(rq2)
    fig3_rq2_heatmap(rq2)
    fig4_rq3_scatter(rq3)
    fig5_rq3_boxplot(rq3, data)
    fig6_confusion(rq2)
    fig7_per_subject(rq2)
    fig8_feature_importance(data, feature_names)

    print("[Stage 5] All 8 figures saved to results/")
