"""
=============================================================================
MAIN PIPELINE RUNNER
Project: Automated Mental Health Triage using EEG and ECG Biomarkers
Module:  7151CEM – Computing Individual Research Project
Student: Shivarama Krishna Porandla (16453337)
Supervisor: Sama Aleshaiker
=============================================================================

Usage:
    python main.py --mat_path data/DREAMER.mat

All terminal output is captured live (printed AND logged), then embedded
into the final PDF report automatically.

Outputs in results/:
    all_results.json              — all numerical results
    fig1_rq1_eeg_accuracy.png    — RQ1 figure
    fig2_rq2_ablation.png        — RQ2 ablation
    fig3_rq2_fusion_gain.png     — RQ2 fusion gain heatmap
    fig4_rq3_faa_scatter.png     — RQ3 scatter plot
    fig5_rq3_faa_boxplot.png     — RQ3 FAA boxplot
    fig6_confusion_matrices.png  — Confusion matrices
    fig7_per_subject_accuracy.png— Per-subject accuracy
    fig8_feature_importance.png  — Feature importance
    terminal_output.txt          — Raw terminal log
    report.pdf                   — Complete PDF report
"""

import argparse
import sys
import os
import io
import time


# ── Tee: print to terminal AND capture into string ────────────────────────────
class _Tee(io.TextIOBase):
    def __init__(self, real_stream):
        self._real  = real_stream
        self._buf   = io.StringIO()

    def write(self, s):
        self._real.write(s)
        self._real.flush()
        self._buf.write(s)
        return len(s)

    def flush(self):
        self._real.flush()

    def getvalue(self):
        return self._buf.getvalue()


def _install_tee():
    tee        = _Tee(sys.stdout)
    sys.stdout = tee
    return tee


def _restore_tee(tee):
    sys.stdout = tee._real
    return tee.getvalue()


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='7151CEM DREAMER Mental Health Triage Pipeline')
    p.add_argument('--mat_path',    default='data/DREAMER.mat',
                   help='Path to DREAMER.mat')
    p.add_argument('--results_dir', default='results',
                   help='Output directory')
    p.add_argument('--threshold',   type=float, default=None,
                   help='Label binarisation threshold. Default=None uses '
                        'median-split per target (recommended — fixes class imbalance). '
                        'Pass e.g. --threshold 3.0 to use a fixed cutoff.')
    p.add_argument('--skip_pdf',    action='store_true',
                   help='Skip PDF generation (faster for debugging)')
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs('data', exist_ok=True)

    tee   = _install_tee()
    t_all = time.time()

    # ── Banner ────────────────────────────────────────────────────────────────
    print("=" * 65)
    print("  7151CEM – Automated Mental Health Triage Pipeline")
    print("  Student : Shivarama Krishna Porandla (16453337)")
    print("  Dataset : DREAMER (Katsigiannis & Ramzan, 2018)")
    print("  Date    :", time.strftime('%Y-%m-%d %H:%M:%S'))
    print("=" * 65)

    # ── Stage 1: Load ─────────────────────────────────────────────────────────
    from stage1_load_data import load_dreamer_data, binarise_labels
    print("\n▶  STAGE 1 — Loading DREAMER database")
    t0       = time.time()
    subjects = load_dreamer_data(args.mat_path)
    subjects = binarise_labels(subjects, threshold=args.threshold)
    print(f"   Completed in {time.time()-t0:.1f}s")

    # ── Stage 2: Preprocess ───────────────────────────────────────────────────
    from stage2_preprocessing import preprocess_all
    print("\n▶  STAGE 2 — Signal Preprocessing")
    t0       = time.time()
    subjects = preprocess_all(subjects)
    print(f"   Completed in {time.time()-t0:.1f}s")

    # ── Stage 3: Features ─────────────────────────────────────────────────────
    from stage3_features import build_feature_matrix, get_all_feature_names
    print("\n▶  STAGE 3 — Feature Extraction & Multi-Modal Fusion")
    t0   = time.time()
    data = build_feature_matrix(subjects)
    feat = get_all_feature_names()
    print(f"   EEG features  : {data['X_eeg'].shape[1]}")
    print(f"   ECG features  : {data['X_ecg'].shape[1]}")
    print(f"   Fused features: {data['X_fused'].shape[1]}")
    print(f"   Total samples : {data['X_fused'].shape[0]}  "
          f"(23 subjects × 18 clips)")
    print(f"   Completed in {time.time()-t0:.1f}s")

    # ── Stage 4: Models + RQ analysis ────────────────────────────────────────
    from stage4_model_training import run_all, print_final_summary
    print("\n▶  STAGE 4 — Classification, LOSO-CV & Research Question Analysis")
    t0          = time.time()
    all_results = run_all(data, results_dir=args.results_dir)
    print(f"   Completed in {time.time()-t0:.1f}s")
    print_final_summary(all_results)

    # ── Stage 5: Figures ──────────────────────────────────────────────────────
    from stage5_results import generate_all_figures
    print("\n▶  STAGE 5 — Generating Report Figures")
    t0 = time.time()
    generate_all_figures(all_results, data, feat[:113])  # EEG names only for fig8
    print(f"   Completed in {time.time()-t0:.1f}s")

    # ── Capture terminal log ──────────────────────────────────────────────────
    print("\n▶  Capturing terminal output ...")
    total_elapsed = time.time() - t_all
    print(f"\n{'='*65}")
    print(f"  Pipeline complete in {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"  Results saved to: {os.path.abspath(args.results_dir)}/")
    print(f"{'='*65}")

    log_text = _restore_tee(tee)

    # Save raw log
    log_path = os.path.join(args.results_dir, 'terminal_output.txt')
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(log_text)
    print(f"\nTerminal log saved → {log_path}")

    # ── Stage 6: PDF ──────────────────────────────────────────────────────────
    if not args.skip_pdf:
        try:
            from stage6_pdf_report import build_pdf
            print("▶  STAGE 6 — Building PDF Report")
            pdf_path = os.path.join(args.results_dir, 'report.pdf')
            build_pdf(all_results, data, log_text, out_path=pdf_path)
            print(f"   PDF report → {pdf_path}")
        except ModuleNotFoundError:
            print("\n▶  STAGE 6 — PDF skipped (reportlab not installed)")
            print("   To generate the PDF report, run:")
            print("     pip install reportlab")
            print("   Then re-run:  python main.py")
            print("   All other results (JSON, figures, terminal log) are complete.")

    print("\nAll done. Check the 'results/' folder.")


if __name__ == '__main__':
    main()
