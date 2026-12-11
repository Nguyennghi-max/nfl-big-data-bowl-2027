import argparse
from pathlib import Path
import time

from src.data_pipeline import (
    COT_CHUAN_HOA_ZSCORE_VI_TRI,
    COT_COMBINE_GOC,
    COT_DIEM_NGS,
    COT_VAT_LY_10HZ,
    NGUONG_TRAN_DA_CHINH_MOI_MUA,
    chia_tap_huan_luyen_va_kiem_tra,
    xay_dung_bo_du_lieu,
)
from src.evaluator import (
    chon_mo_hinh_tot_nhat,
    so_sanh_co_ban_va_nang_cao,
    xuat_bao_cao_danh_gia,
)
from src.model_trainer import chay_kiem_toan_bo_ngs, huan_luyen_tat_ca_mo_hinh
from src.visualizer import ve_tat_ca_9_bieu_do


def doc_tham_so_dong_lenh() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args()


def chay_he_thong() -> None:
    t_start = time.perf_counter()
    args = doc_tham_so_dong_lenh()

    root = Path(__file__).resolve().parent
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    model_dir = root / "artifacts" / "models"
    fig_dir = root / "artifacts" / "figures"
    report_dir = root / "artifacts" / "reports"

    df = xay_dung_bo_du_lieu(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        force_recompute_tracking=args.recompute,
    )
    X_train, X_test, y_train, y_test = chia_tap_huan_luyen_va_kiem_tra(
        df, test_size=0.2, random_state=42
    )
    train_summary = huan_luyen_tat_ca_mo_hinh(
        X_train,
        y_train,
        model_dir=model_dir,
        X_test=X_test,
        y_test=y_test,
        random_state=42,
    )
    ablation_df = chay_kiem_toan_bo_ngs(
        X_train,
        y_train,
        X_test,
        y_test,
        random_state=42,
    )
    report_paths = xuat_bao_cao_danh_gia(
        summary_df=train_summary,
        X_test=X_test,
        y_test=y_test,
        report_dir=report_dir,
        df=df,
        ablation_df=ablation_df,
    )
    t_train_done = time.perf_counter() - t_start

    cot_hien_thi = [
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
    best_row = chon_mo_hinh_tot_nhat(train_summary)
    delta_df = so_sanh_co_ban_va_nang_cao(train_summary)

    print(f"Dataset shape: {df.shape}")
    print(f"Target definition: starts_per_season >= {NGUONG_TRAN_DA_CHINH_MOI_MUA:.1f}")
    print(f"Train/Test split: {len(X_train)} train / {len(X_test)} test")
    print(f"Target rate -> Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}")
    print(
        f"Features -> Raw Combine: {len(COT_COMBINE_GOC)} (NGS: {len(COT_DIEM_NGS)}) | "
        f"10Hz Physics: {len(COT_VAT_LY_10HZ)} | "
        f"Position Z-Score Physical Group: {len(COT_CHUAN_HOA_ZSCORE_VI_TRI)}"
    )
    print("\nModel Evaluation Summary (5-Fold Stratified CV + Held-Out Test):")
    print(train_summary[cot_hien_thi].to_string(index=False))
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
    print("\nSaved evaluation reports:")
    for p in report_paths.values():
        print(f" - {p}")
    print(f"Core pipeline + training + evaluation time: {t_train_done:.3f}s")

    if args.plots:
        t_plot = time.perf_counter()
        fig_paths = ve_tat_ca_9_bieu_do(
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
    chay_he_thong()
