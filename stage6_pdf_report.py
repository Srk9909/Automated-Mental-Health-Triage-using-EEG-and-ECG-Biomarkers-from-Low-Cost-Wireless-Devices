"""
=============================================================================
STAGE 6: PDF Report Generator
Project: Automated Mental Health Triage using EEG and ECG Biomarkers
Module:  7151CEM – Computing Individual Research Project
Student: Shivarama Krishna Porandla (16453337)
=============================================================================

Generates a comprehensive PDF report containing:
  - Project metadata and overview
  - Research Questions answered (RQ1, RQ2, RQ3)
  - All result tables (accuracy, F1, precision, recall)
  - Statistical analysis (correlation, significance)
  - All 8 embedded result figures
  - Terminal output log (captured from main.py run)
"""

import os
import json
import datetime
from reportlab.lib.pagesizes    import A4
from reportlab.lib.units        import cm
from reportlab.lib.styles       import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors       import (HexColor, black, white,
                                        lightgrey, darkgrey)
from reportlab.lib.enums        import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus         import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, PageBreak,
                                        HRFlowable, Image, KeepTogether)
from reportlab.platypus.flowables import Flowable

BLUE   = HexColor('#1D4ED8')
LBLUE  = HexColor('#DBEAFE')
ORANGE = HexColor('#EA580C')
GREEN  = HexColor('#15803D')
RED    = HexColor('#DC2626')
LRED   = HexColor('#FEE2E2')
LGREY  = HexColor('#F3F4F6')
DGREY  = HexColor('#374151')

BASELINE = {'valence': 62.37, 'arousal': 62.49, 'dominance': 72.11}
TARGETS  = ['valence', 'arousal', 'dominance']
MODELS   = ['SVM', 'RandomForest']
PAGE_W   = A4[0]


# ── Styles ────────────────────────────────────────────────────────────────────

def _styles():
    base = getSampleStyleSheet()
    s    = {}
    def add(name, parent='Normal', **kw):
        s[name] = ParagraphStyle(name, parent=base[parent], **kw)

    add('Title',   'Title',   fontSize=22, textColor=BLUE,
        spaceAfter=6, alignment=TA_CENTER)
    add('Subtitle','Normal',  fontSize=12, textColor=DGREY,
        spaceAfter=4, alignment=TA_CENTER)
    add('H1',      'Heading1',fontSize=14, textColor=BLUE,
        spaceBefore=12, spaceAfter=4)
    add('H2',      'Heading2',fontSize=11, textColor=DGREY,
        spaceBefore=8,  spaceAfter=3)
    add('Body',    'Normal',  fontSize=9,  leading=13,
        spaceAfter=4,   alignment=TA_JUSTIFY)
    add('Small',   'Normal',  fontSize=7.5,leading=10, textColor=DGREY)
    add('Code',    'Code',    fontSize=7,  leading=9,  fontName='Courier',
        backColor=LGREY, leftIndent=6)
    add('RQ',      'Normal',  fontSize=9.5,leading=13, textColor=BLUE,
        leftIndent=12, spaceAfter=3)
    add('Finding', 'Normal',  fontSize=9,  leading=13, textColor=GREEN,
        leftIndent=12, spaceAfter=3)
    add('Warn',    'Normal',  fontSize=9,  leading=13, textColor=ORANGE,
        leftIndent=12, spaceAfter=3)
    return s


# ── Table builder ─────────────────────────────────────────────────────────────

def _tbl(data, col_widths, header_bg=BLUE, row_bg=LGREY, alt_bg=white):
    n_cols = len(data[0])
    style  = [
        ('BACKGROUND', (0,0), (-1,0), header_bg),
        ('TEXTCOLOR',  (0,0), (-1,0), white),
        ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 8),
        ('ALIGN',      (0,0), (-1,-1), 'CENTER'),
        ('VALIGN',     (0,0), (-1,-1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [white, LGREY]),
        ('GRID',       (0,0), (-1,-1), 0.4, lightgrey),
        ('BOTTOMPADDING',(0,0),(-1,-1), 4),
        ('TOPPADDING',   (0,0),(-1,-1), 4),
    ]
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(style))
    return tbl


def _cell(val, bold=False, color=None):
    """Wrap a cell value in a Paragraph for colour control."""
    style = ParagraphStyle('cell', fontSize=8, alignment=TA_CENTER,
                           leading=10)
    if color:
        style.textColor = color
    if bold:
        style.fontName = 'Helvetica-Bold'
    return Paragraph(str(val), style)


# ── Section helpers ───────────────────────────────────────────────────────────

def _hr(story):
    story.append(HRFlowable(width='100%', thickness=0.5,
                             color=lightgrey, spaceAfter=4))


def _fig(path, width_cm=15, caption=''):
    """Return [Image, caption Paragraph] if file exists."""
    if not os.path.isfile(path):
        return []
    s  = _styles()
    im = Image(path, width=width_cm*cm,
               height=width_cm*cm * 0.6)
    items = [im]
    if caption:
        items.append(Paragraph(caption, s['Small']))
    items.append(Spacer(1, 8))
    return items


# ── Pages ─────────────────────────────────────────────────────────────────────

def _cover(story, s):
    story.append(Spacer(1, 2*cm))
    story.append(Paragraph("Automated Mental Health Triage", s['Title']))
    story.append(Paragraph(
        "Using EEG and ECG Biomarkers from Low-Cost Wireless Devices",
        s['Subtitle']))
    story.append(Spacer(1, 0.5*cm))
    _hr(story)
    story.append(Spacer(1, 0.3*cm))
    meta = [
        ['Module',     '7151CEM – Computing Individual Research Project'],
        ['Student',    'Shivarama Krishna Porandla'],
        ['Student ID', '16453337'],
        ['Supervisor', 'Sama Aleshaiker'],
        ['Dataset',    'DREAMER (Katsigiannis & Ramzan, 2018)'],
        ['Generated',  datetime.datetime.now().strftime('%d %B %Y, %H:%M')],
    ]
    tbl = Table([[Paragraph(k, ParagraphStyle('k', fontSize=9,
                                               fontName='Helvetica-Bold')),
                  Paragraph(v, ParagraphStyle('v', fontSize=9))]
                 for k, v in meta],
                colWidths=[4*cm, 12*cm])
    tbl.setStyle(TableStyle([
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [white, LGREY]),
        ('GRID',          (0,0), (-1,-1), 0.3, lightgrey),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING',    (0,0), (-1,-1), 5),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 1*cm))
    _hr(story)
    story.append(Spacer(1, 0.5*cm))
    # Research Questions box
    rq_text = [
        "<b>Research Question 1:</b> To what extent can PSD and DE features from "
        "low-cost EEG signals accurately classify Valence and Arousal compared "
        "to medical-grade benchmarks?",
        "<b>Research Question 2:</b> How does the fusion of ECG and EEG data "
        "improve the precision of identifying high-risk affective states?",
        "<b>Research Question 3:</b> Is there a significant correlation between "
        "frontal alpha asymmetry (FAA) indices and self-assessment dominance "
        "scores in the DREAMER study?",
    ]
    for rq in rq_text:
        story.append(Paragraph(rq, s['RQ']))
    story.append(PageBreak())


def _overview(story, s):
    story.append(Paragraph("1. Project Overview", s['H1']))
    _hr(story)
    story.append(Paragraph(
        "This project investigates whether physiological signals captured from "
        "affordable, consumer-grade wireless sensors (Emotiv EPOC for EEG and "
        "Shimmer2 for ECG) can support automated mental health triage. Using the "
        "DREAMER multi-modal database (23 participants, 18 film clips), affective "
        "states across three dimensions — Valence, Arousal, and Dominance — are "
        "classified using machine learning, specifically Support Vector Machines "
        "(SVM) and Random Forest (RF) classifiers, with Leave-One-Subject-Out "
        "(LOSO) cross-validation. Results are benchmarked against the original "
        "DREAMER classification baselines (Katsigiannis and Ramzan, 2018).",
        s['Body']))

    story.append(Paragraph("Pipeline Architecture", s['H2']))
    pipe = [
        ['Stage', 'Description', 'Output'],
        ['1 – Load Data',        'Parse DREAMER.mat; extract EEG/ECG/labels',
         '23 subject dicts'],
        ['2 – Preprocessing',    'Bandpass filter; baseline correction; Pan-Tompkins R-peaks',
         'Clean signals'],
        ['3 – Feature Extraction','PSD (56) + DE (56) + FAA (1) = 113 EEG; 8 HRV ECG',
         'Feature matrices'],
        ['4 – Classification',   'SVM + RF; LOSO-CV; RQ1/RQ2/RQ3 analyses',
         'Accuracy / stats'],
        ['5 – Visualisation',    '8 report figures saved to results/',
         '*.png files'],
        ['6 – PDF Report',       'This document',
         'results/report.pdf'],
    ]
    story.append(_tbl(pipe, [3.5*cm, 7*cm, 5.5*cm]))
    story.append(Spacer(1, 8))
    story.append(PageBreak())


def _rq1_section(story, s, rq1):
    story.append(Paragraph("2. Research Question 1 — EEG-Only Classification", s['H1']))
    _hr(story)
    story.append(Paragraph(
        "<i>To what extent can PSD and DE features from low-cost EEG signals "
        "accurately classify Valence and Arousal compared to medical-grade "
        "benchmarks?</i>", s['RQ']))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "EEG-only features (113 total: 56 PSD + 56 DE + 1 FAA) were used to "
        "classify binary Valence and Arousal labels under LOSO cross-validation. "
        "Results are compared against the DREAMER paper baseline which used "
        "medical-grade SVM classification (Valence 62.37%, Arousal 62.49%).",
        s['Body']))

    header = ['Model', 'Target', 'Mean Acc (%)', 'Std (%)', 'F1 (%)', 'Baseline (%)', 'Δ vs Baseline']
    rows   = [header]
    for key in sorted(rq1):
        r      = rq1[key]
        parts  = key.split('_')
        target = parts[-1]
        model  = '_'.join(parts[1:-1])
        base   = BASELINE[target]
        diff   = r['mean_accuracy'] - base
        sign   = '+' if diff >= 0 else ''
        col    = GREEN if diff >= 0 else RED
        rows.append([
            model, target.capitalize(),
            f"{r['mean_accuracy']:.2f}",
            f"{r['std_accuracy']:.2f}",
            f"{r['mean_f1']:.2f}",
            f"{base:.2f}",
            _cell(f"{sign}{diff:.2f}%", bold=True, color=col),
        ])
    story.append(_tbl(rows, [3.5*cm, 2.5*cm, 2.5*cm, 1.8*cm, 2*cm, 2.5*cm, 2.5*cm]))
    story.append(Spacer(1, 6))
    story += _fig('results/fig1_rq1_eeg_accuracy.png', 14,
                  'Figure 1. EEG-only classification accuracy vs DREAMER baseline for Valence and Arousal.')
    story.append(PageBreak())


def _rq2_section(story, s, rq2):
    story.append(Paragraph("3. Research Question 2 — Fusion Ablation Study", s['H1']))
    _hr(story)
    story.append(Paragraph(
        "<i>How does the fusion of ECG and EEG data improve the precision of "
        "identifying high-risk affective states?</i>", s['RQ']))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Three modality conditions are compared under LOSO-CV across both "
        "classifiers and all three targets. Feature-level fusion (early fusion) "
        "concatenates the 113 EEG features and 8 ECG/HRV features into a single "
        "121-dimensional vector before training.",
        s['Body']))

    header = ['Modality', 'Model', 'Target', 'Acc (%)', 'Std (%)', 'F1 (%)', 'Prec (%)']
    rows   = [header]
    for target in TARGETS:
        for mod in ['EEG-only', 'ECG-only', 'Fused']:
            for m in MODELS:
                k = f"RQ2_{mod}_{m}_{target}"
                r = rq2[k]
                rows.append([mod, m, target.capitalize(),
                              f"{r['mean_accuracy']:.2f}",
                              f"{r['std_accuracy']:.2f}",
                              f"{r['mean_f1']:.2f}",
                              f"{r['mean_precision']:.2f}"])
    story.append(_tbl(rows, [2.5*cm, 3.5*cm, 2.5*cm, 2*cm, 1.8*cm, 2*cm, 2.2*cm]))
    story.append(Spacer(1, 6))
    story += _fig('results/fig2_rq2_ablation.png', 16,
                  'Figure 2. Modality ablation: accuracy per target and model.')
    story += _fig('results/fig3_rq2_fusion_gain.png', 12,
                  'Figure 3. Fusion gain heatmap: accuracy improvement (Fused − EEG-only).')
    story.append(PageBreak())


def _rq3_section(story, s, rq3):
    story.append(Paragraph("4. Research Question 3 — FAA & Dominance Correlation", s['H1']))
    _hr(story)
    story.append(Paragraph(
        "<i>Is there a significant correlation between frontal alpha asymmetry "
        "(FAA) indices and self-assessment dominance scores in the DREAMER study?</i>",
        s['RQ']))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Frontal Alpha Asymmetry (FAA = ln(alpha_AF4) - ln(alpha_AF3)) is a "
        "well-established neurophysiological biomarker of approach/withdrawal "
        "motivation (Davidson, 1992). Positive FAA values indicate left-hemisphere "
        "dominance (approach motivation), theoretically linked to higher perceived "
        "self-control (dominance). Both Pearson and Spearman correlations are "
        "reported to ensure robustness to non-normality.",
        s['Body']))

    def sig(p):
        if p < 0.001: return '*** (p<0.001)'
        if p < 0.01:  return '** (p<0.01)'
        if p < 0.05:  return '* (p<0.05)'
        return 'ns (p>=0.05)'
    def effect(r):
        a = abs(r)
        if a >= 0.5: return 'Large'
        if a >= 0.3: return 'Medium'
        if a >= 0.1: return 'Small'
        return 'Negligible'

    stat_data = [
        ['Statistic', 'Value', 'p-value', 'Significance', 'Effect Size'],
        ['Pearson r',
         f"{rq3['pearson_r']:+.4f}",
         f"{rq3['pearson_p']:.4f}",
         sig(rq3['pearson_p']),
         effect(rq3['pearson_r'])],
        ['Spearman rho',
         f"{rq3['spearman_rho']:+.4f}",
         f"{rq3['spearman_p']:.4f}",
         sig(rq3['spearman_p']),
         effect(rq3['spearman_rho'])],
        ['N (observations)', str(rq3['n']), '—', '—', '—'],
    ]
    story.append(_tbl(stat_data, [4*cm, 3*cm, 3*cm, 4*cm, 2.5*cm]))
    story.append(Spacer(1, 4))

    # Interpretation
    pr, pp = rq3['pearson_r'], rq3['pearson_p']
    if pp < 0.05:
        finding = (f"A statistically significant {'positive' if pr>0 else 'negative'} "
                   f"correlation was found between FAA and dominance scores "
                   f"(r={pr:+.3f}, p={pp:.4f}). This supports RQ3: FAA functions "
                   f"as a meaningful neurophysiological proxy for perceived dominance, "
                   f"validating its use as a triage biomarker.")
        style = s['Finding']
    else:
        finding = (f"No statistically significant correlation was found between "
                   f"FAA and dominance scores (r={pr:+.3f}, p={pp:.4f}). "
                   f"FAA alone may be insufficient as a dominance triage marker; "
                   f"multi-modal or deep-learning approaches may be needed.")
        style = s['Warn']
    story.append(Paragraph(finding, style))
    story.append(Spacer(1, 4))
    story += _fig('results/fig4_rq3_faa_scatter.png', 12,
                  'Figure 4. FAA vs Dominance scatter plot with regression line.')
    story += _fig('results/fig5_rq3_faa_boxplot.png', 10,
                  'Figure 5. FAA distribution split by binary dominance class.')
    story.append(PageBreak())


def _detailed_results(story, s, rq2):
    story.append(Paragraph("5. Detailed Results", s['H1']))
    _hr(story)
    story += _fig('results/fig6_confusion_matrices.png', 16,
                  'Figure 6. Confusion matrices — RandomForest + Fused (best model).')
    story += _fig('results/fig7_per_subject_accuracy.png', 16,
                  'Figure 7. Per-subject LOSO accuracy distribution (fused features).')
    story += _fig('results/fig8_feature_importance.png', 14,
                  'Figure 8. Top 20 EEG feature importances (RF, Arousal target).')
    story.append(PageBreak())


def _terminal_section(story, s, log_text: str):
    story.append(Paragraph("6. Terminal Output Log", s['H1']))
    _hr(story)
    story.append(Paragraph(
        "The following is the complete terminal output captured during the pipeline run. "
        "This serves as evidence of pipeline execution, preprocessing progress, "
        "per-subject LOSO results, and statistical test outputs.",
        s['Body']))
    story.append(Spacer(1, 4))

    # Split into chunks to avoid single overly-long paragraph
    lines = log_text.split('\n')
    chunk = []
    for line in lines:
        # Escape XML special chars
        line = (line.replace('&', '&amp;')
                    .replace('<', '&lt;')
                    .replace('>', '&gt;'))
        chunk.append(line)
        if len(chunk) >= 40:
            story.append(Paragraph('<br/>'.join(chunk), s['Code']))
            story.append(Spacer(1, 3))
            chunk = []
    if chunk:
        story.append(Paragraph('<br/>'.join(chunk), s['Code']))
    story.append(PageBreak())


def _summary_section(story, s, all_results):
    story.append(Paragraph("7. Summary & Conclusions", s['H1']))
    _hr(story)
    rq1 = all_results['rq1']
    rq2 = all_results['rq2']
    rq3 = all_results['rq3']

    story.append(Paragraph("Research Question Answers", s['H2']))

    # RQ1
    best_val = max(rq1[f'RQ1_{m}_valence']['mean_accuracy'] for m in MODELS)
    best_aro = max(rq1[f'RQ1_{m}_arousal']['mean_accuracy'] for m in MODELS)
    d_val    = best_val - BASELINE['valence']
    d_aro    = best_aro - BASELINE['arousal']
    story.append(Paragraph(
        f"<b>RQ1:</b> EEG-only PSD+DE features achieved {best_val:.2f}% (Valence) "
        f"and {best_aro:.2f}% (Arousal) classification accuracy under LOSO-CV. "
        f"This represents a {'+' if d_val>=0 else ''}{d_val:.2f}% (Valence) and "
        f"{'+' if d_aro>=0 else ''}{d_aro:.2f}% (Arousal) change relative to the "
        f"DREAMER baseline, demonstrating the utility of low-cost EEG for affective "
        f"state classification.", s['Body']))

    # RQ2
    fus_aro = max(rq2[f'RQ2_Fused_{m}_arousal']['mean_accuracy'] for m in MODELS)
    eeg_aro = max(rq2[f'RQ2_EEG-only_{m}_arousal']['mean_accuracy'] for m in MODELS)
    ecg_aro = max(rq2[f'RQ2_ECG-only_{m}_arousal']['mean_accuracy'] for m in MODELS)
    story.append(Paragraph(
        f"<b>RQ2:</b> Multi-modal fusion (EEG+ECG) achieved {fus_aro:.2f}% Arousal "
        f"accuracy vs {eeg_aro:.2f}% (EEG-only) and {ecg_aro:.2f}% (ECG-only). "
        f"Fusion {'improved' if fus_aro>eeg_aro else 'did not consistently improve'} "
        f"classification over single-modality approaches, "
        f"{'supporting' if fus_aro>eeg_aro else 'partially supporting'} the "
        f"hypothesis that cardiac and neural signals provide complementary "
        f"affective information.", s['Body']))

    # RQ3
    pr, pp = rq3['pearson_r'], rq3['pearson_p']
    sig_str = 'significant' if pp < 0.05 else 'not significant'
    story.append(Paragraph(
        f"<b>RQ3:</b> The correlation between FAA and dominance scores was "
        f"Pearson r={pr:+.3f} (p={pp:.4f}), which is statistically {sig_str}. "
        f"{'This supports the use of FAA as a neurophysiological dominance proxy.' if pp<0.05 else 'Further investigation with larger samples or non-linear measures is recommended.'}",
        s['Body']))

    story.append(Spacer(1, 8))
    story.append(Paragraph("References", s['H2']))
    refs = [
        "Katsigiannis, S. and Ramzan, N. (2018) 'DREAMER: A Database for Emotion "
        "Recognition Through EEG and ECG Signals from Wireless Low-cost Off-the-Shelf "
        "Devices', IEEE Journal of Biomedical and Health Informatics, 22(1), pp. 98-107.",
        "Pan, J. and Tompkins, W.J. (1985) 'A Real-Time QRS Detection Algorithm', "
        "IEEE Transactions on Biomedical Engineering, 32(3), pp. 230-236.",
        "Davidson, R.J. (1992) 'Anterior cerebral asymmetry and the nature of emotion', "
        "Brain and Cognition, 20(1), pp. 125-151.",
        "Zheng, W.-L. and Lu, B.-L. (2015) 'Investigating Critical Frequency Bands and "
        "Channels for EEG-based Emotion Recognition with Deep Neural Networks', "
        "IEEE Transactions on Autonomous Mental Development, 7(3), pp. 162-175.",
    ]
    for ref in refs:
        story.append(Paragraph(ref, s['Small']))
        story.append(Spacer(1, 3))


# ── Master PDF builder ────────────────────────────────────────────────────────

def build_pdf(all_results: dict, data: dict, log_text: str,
              out_path: str = 'results/report.pdf'):
    os.makedirs('results', exist_ok=True)
    doc = SimpleDocTemplate(
        out_path,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2*cm,
        title='7151CEM Project Report – Shivarama Krishna Porandla',
        author='Shivarama Krishna Porandla (16453337)',
    )
    s     = _styles()
    story = []

    _cover(story, s)
    _overview(story, s)
    _rq1_section(story, s, all_results['rq1'])
    _rq2_section(story, s, all_results['rq2'])
    _rq3_section(story, s, all_results['rq3'])
    _detailed_results(story, s, all_results['rq2'])
    _terminal_section(story, s, log_text)
    _summary_section(story, s, all_results)

    doc.build(story)
    print(f"\n[Stage 6] PDF report saved → {out_path}")
    return out_path
