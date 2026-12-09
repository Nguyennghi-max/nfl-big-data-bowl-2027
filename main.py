import argparse
from pathlib import Path
import time
import joblib

from src.data_pipeline import (
    ENGINEERED_ZSCORE_COLS,
    NGS_SCORE_COLS,
    PHYSICS_COLS,
    RAW_COMBINE_COLS,
    TARGET_STARTS_PER_SEASON_THRESHOLD,
    build_modeling_dataset,
    split_dataset,
)
from src.evaluator import (
    compute_baseline_vs_engineered_delta,
    export_evaluation_artifacts,
    extract_model_coefficients,
    generate_all_analysis_figures,
    select_best_model_row,
)
from src.model_trainer import run_no_ngs_ablation, train_all_pipelines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()

    root = Path(__file__).resolve().parent
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    model_dir = root / "artifacts" / "models"
    fig_dir = root / "artifacts" / "figures"
    report_dir = root / "artifacts" / "reports"

    df = build_modeling_dataset(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        force_recompute_tracking=args.recompute,
    )

    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.2, random_state=42)
    train_summary = train_all_pipelines(
        X_train,
        y_train,
        model_dir=model_dir,
        X_test=X_test,
        y_test=y_test,
        random_state=42,
    )
    ablation_df = run_no_ngs_ablation(
        X_train,
        y_train,
        X_test,
        y_test,
        random_state=42,
    )
    report_paths = export_evaluation_artifacts(
        summary_df=train_summary,
        X_test=X_test,
        y_test=y_test,
        report_dir=report_dir,
        df=df,
        ablation_df=ablation_df,
    )
    t_train_done = time.perf_counter() - t_start

    display_cols = [
        "feature_set",
        "tier",
        "model",
        "transformed_features",
        "Val_AUC",
        "Val_F1",
        "Threshold",
        "Test_AUC",
        "Test_PR_AUC",
        "Test_F1",
        "Test_Prec",
        "Test_Rec",
        "Test_Acc",
        "train_time_sec",
    ]
    best_row = select_best_model_row(train_summary)
    delta_df = compute_baseline_vs_engineered_delta(train_summary)
    best_pipe = joblib.load(best_row["artifact_path"])
    coef_df = extract_model_coefficients(best_pipe)

    print(f"Dataset shape: {df.shape}")
    print(f"Target definition: starts_per_season >= {TARGET_STARTS_PER_SEASON_THRESHOLD:.1f}")
    print(f"Train/Test split: {len(X_train)} train / {len(X_test)} test")
    print(f"Target rate -> Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}")
    print(
        f"Features -> Raw Combine: {len(RAW_COMBINE_COLS)} (NGS: {len(NGS_SCORE_COLS)}) | "
        f"10Hz Physics: {len(PHYSICS_COLS)} | "
        f"Position Z-Score Physical Group: {len(ENGINEERED_ZSCORE_COLS)}"
    )
    print("\nModel Evaluation Summary (5-Fold Stratified CV + Held-Out Test):")
    print(train_summary[display_cols].to_string(index=False))
    print("\nBaseline vs Engineered (+ L1 Selection) Delta:")
    print(delta_df.to_string(index=False))
    print("\nPure Physical / No-NGS Ablation Audit:")
    print(ablation_df.to_string(index=False))
    print(
        f"\nBest Model (by Val_AUC): {best_row['feature_set']} / {best_row['model']} ({best_row['tier']})"
        f"\n  Best Params    : {best_row['best_params']}"
        f"\n  Val / Train    : Val_AUC={best_row['Val_AUC']:.4f} (+/- {best_row['Val_AUC_std']:.4f}) | "
        f"Train_AUC={best_row['Train_AUC']:.4f} | Overfit_Gap={best_row['Overfit_Gap']:.4f} | OOF_Thr={best_row['Threshold']:.2f}"
        f"\n  Held-Out Test  : Test_AUC={best_row['Test_AUC']:.4f} | Test_PR_AUC={best_row['Test_PR_AUC']:.4f} | "
        f"Test_F1={best_row['Test_F1']:.4f} | Prec={best_row['Test_Prec']:.4f} | Rec={best_row['Test_Rec']:.4f} | Acc={best_row['Test_Acc']:.4f}"
        f"\n  Confusion (Te) : TN={int(best_row['TN'])} | FP={int(best_row['FP'])} | FN={int(best_row['FN'])} | TP={int(best_row['TP'])}"
    )
    if not coef_df.empty:
        print("\nBest Model Non-Zero Coefficients:")
        print(coef_df.to_string(index=False))
    print("\nSaved evaluation reports:")
    for p in report_paths.values():
        print(f" - {p}")
    print(f"Core pipeline + training + evaluation time: {t_train_done:.3f}s")

    if args.plots:
        t_plot = time.perf_counter()
        fig_paths = generate_all_analysis_figures(
            df=df,
            tracking_path=raw_dir / "combine_tracking.csv",
            fig_dir=fig_dir,
            summary_df=train_summary,
            X_test=X_test,
            y_test=y_test,
        )
        print(f"Generated {len(fig_paths)} analysis figures in {time.perf_counter() - t_plot:.3f}s:")
        for p in fig_paths:
            print(f" - {p}")


if __name__ == "__main__":
    main()
