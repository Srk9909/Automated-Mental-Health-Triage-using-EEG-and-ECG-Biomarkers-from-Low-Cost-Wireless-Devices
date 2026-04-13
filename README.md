# 7151CEM – Automated Mental Health Triage Pipeline
**Student:** Shivarama Krishna Porandla (16453337)  
**Supervisor:** Sama Aleshaiker  
**Module:** Computing Individual Research Project, Coventry University

---

## Research Questions Addressed

| # | Research Question | Stage |
|---|------------------|-------|
| RQ1 | To what extent can PSD+DE features from low-cost EEG classify Valence and Arousal vs medical-grade benchmarks? | Stage 4 `run_rq1()` |
| RQ2 | How does EEG+ECG fusion improve high-risk state identification precision? | Stage 4 `run_rq2()` (ablation) |
| RQ3 | Is there a significant correlation between FAA indices and self-assessment dominance scores? | Stage 4 `run_rq3()` (Pearson + Spearman) |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download DREAMER.mat from Zenodo:
#    https://zenodo.org/record/546113
mkdir -p data
# Copy DREAMER.mat → data/DREAMER.mat

# 3. Run full pipeline
python main.py --mat_path data/DREAMER.mat
```

---

## Project Structure

```
dreamer_pipeline/
├── main.py                  ← Full pipeline + terminal capture + PDF
├── stage1_load_data.py      ← DREAMER.mat loading & label binarisation
├── stage2_preprocessing.py  ← EEG bandpass, baseline; ECG Pan-Tompkins
├── stage3_features.py       ← PSD, DE, FAA (EEG); HRV (ECG); fusion
├── stage4_model_training.py ← SVM+RF LOSO-CV; RQ1, RQ2, RQ3 analyses
├── stage5_results.py        ← 8 report figures
├── stage6_pdf_report.py     ← PDF report with all results + terminal log
├── requirements.txt
├── data/
│   └── DREAMER.mat          ← Download from Zenodo
└── results/                 ← All outputs created here
    ├── all_results.json
    ├── terminal_output.txt
    ├── report.pdf            ← Main deliverable
    ├── fig1_rq1_eeg_accuracy.png
    ├── fig2_rq2_ablation.png
    ├── fig3_rq2_fusion_gain.png
    ├── fig4_rq3_faa_scatter.png
    ├── fig5_rq3_faa_boxplot.png
    ├── fig6_confusion_matrices.png
    ├── fig7_per_subject_accuracy.png
    └── fig8_feature_importance.png
```

---

## Feature Engineering

| Feature | Dimensions | Description |
|---------|-----------|-------------|
| EEG PSD | 56 (14ch × 4 bands) | Power Spectral Density per frequency band |
| EEG DE  | 56 (14ch × 4 bands) | Differential Entropy (Zheng & Lu, 2015) |
| EEG FAA |  1 | Frontal Alpha Asymmetry (Davidson, 1992) |
| ECG HRV |  8 | SDNN, RMSSD, pNN50, LF, HF, LF/HF, meanRR, meanHR |
| **Fused** | **121** | EEG (113) + ECG (8) concatenated |

---

## Results

### RQ1: EEG Feature Classification Performance
![RQ1 Accuracy](results/fig1_rq1_eeg_accuracy.png)

### RQ2: Fusion Ablation & Gain Analysis
![Ablation Study](results/fig2_rq2_ablation.png)
![Fusion Gain](results/fig3_rq2_fusion_gain.png)

### RQ3: FAA Indices Analysis
![FAA Scatter](results/fig4_rq3_faa_scatter.png)
![FAA Boxplot](results/fig5_rq3_faa_boxplot.png)

### Model Performance
![Confusion Matrices](results/fig6_confusion_matrices.png)
![Per-Subject Accuracy](results/fig7_per_subject_accuracy.png)
![Feature Importance](results/fig8_feature_importance.png)

---

## DREAMER Baseline (Katsigiannis & Ramzan, 2018)

| Target    | Baseline Accuracy |
|-----------|-----------------|
| Valence   | 62.37%          |
| Arousal   | 62.49%          |
| Dominance | 72.11%          |

---

## Expected Runtime
~15–40 minutes on a standard laptop (no GPU required)

---

## Key References
- Katsigiannis & Ramzan (2018). DREAMER. *IEEE JBHI*. doi:10.1109/JBHI.2017.2688239
- Pan & Tompkins (1985). QRS Detection. *IEEE TBME*, 32(3).
- Davidson (1992). Anterior Cerebral Asymmetry. *Brain and Cognition*, 20(1).
- Zheng & Lu (2015). DE for EEG Emotion Recognition. *IEEE TAMD*, 7(3).
