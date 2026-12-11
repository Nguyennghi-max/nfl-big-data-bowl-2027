from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)

from src.data_pipeline import NGUONG_TRAN_DA_CHINH_MOI_MUA


def chon_mo_hinh_tot_nhat(summary_df: pd.DataFrame) -> pd.Series:
    return summary_df.sort_values(
        by=["Val_AUC", "Val_F1"],
        ascending=[False, False],
    ).iloc[0]


def so_sanh_co_ban_va_nang_cao(summary_df: pd.DataFrame) -> pd.DataFrame:
    co_ban = summary_df[summary_df["feature_set"] == "baseline"].set_index("model")
    nang_cao = summary_df[summary_df["feature_set"] == "engineered"].set_index("model")
    ket_qua = []
    for ten_mo_hinh in co_ban.index:
        if ten_mo_hinh not in nang_cao.index:
            continue
        dong = {
            "model": ten_mo_hinh,
            "Base_Val_AUC": co_ban.loc[ten_mo_hinh, "Val_AUC"],
            "Eng_Val_AUC": nang_cao.loc[ten_mo_hinh, "Val_AUC"],
            "Delta_Val_AUC": round(nang_cao.loc[ten_mo_hinh, "Val_AUC"] - co_ban.loc[ten_mo_hinh, "Val_AUC"], 4),
        }
        if "Test_AUC" in summary_df.columns:
            dong.update(
                {
                    "Base_Test_AUC": co_ban.loc[ten_mo_hinh, "Test_AUC"],
                    "Eng_Test_AUC": nang_cao.loc[ten_mo_hinh, "Test_AUC"],
                    "Delta_Test_AUC": round(
                        nang_cao.loc[ten_mo_hinh, "Test_AUC"] - co_ban.loc[ten_mo_hinh, "Test_AUC"], 4
                    ),
                    "Base_Test_F1": co_ban.loc[ten_mo_hinh, "Test_F1"],
                    "Eng_Test_F1": nang_cao.loc[ten_mo_hinh, "Test_F1"],
                    "Delta_Test_F1": round(
                        nang_cao.loc[ten_mo_hinh, "Test_F1"] - co_ban.loc[ten_mo_hinh, "Test_F1"], 4
                    ),
                }
            )
        ket_qua.append(dong)
    return pd.DataFrame(ket_qua)


def phan_tich_theo_vi_tri(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    bang_tam = pd.DataFrame(
        {
            "combine_position": X_test["combine_position"].to_numpy(),
            "y_true": y_test.to_numpy(),
            "y_prob": y_prob,
            "y_pred": y_pred,
        }
    )
    ket_qua = []
    for vi_tri, nhom in bang_tam.groupby("combine_position"):
        auc_vi_tri = (
            round(float(roc_auc_score(nhom["y_true"], nhom["y_prob"])), 4)
            if nhom["y_true"].nunique() == 2
            else np.nan
        )
        ket_qua.append(
            {
                "position": vi_tri,
                "n_test": int(len(nhom)),
                "n_starters": int(nhom["y_true"].sum()),
                "Test_AUC": auc_vi_tri,
                "Test_Rec": round(float(recall_score(nhom["y_true"], nhom["y_pred"], zero_division=0)), 4),
                "Test_Acc": round(float(accuracy_score(nhom["y_true"], nhom["y_pred"])), 4),
            }
        )
    return pd.DataFrame(ket_qua).sort_values("position").reset_index(drop=True)


def trich_xuat_trong_so_mo_hinh(best_pipe) -> pd.DataFrame:
    clf = best_pipe.named_steps["classifier"]
    if not hasattr(clf, "coef_"):
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient", "direction"])

    prep = best_pipe.named_steps["preprocessor"]
    ten_cot = np.asarray(prep.get_feature_names_out(), dtype=object)
    if "selector" in best_pipe.named_steps:
        mat_na = best_pipe.named_steps["selector"].get_support()
        ten_cot = ten_cot[mat_na]

    trong_so = np.asarray(clf.coef_).ravel()
    ket_qua = []
    for cot, w in zip(ten_cot, trong_so):
        if abs(float(w)) > 1e-6:
            ten_sach = (
                str(cot)
                .replace("pos_z__", "")
                .replace("context__", "")
                .replace("raw_num__", "")
                .replace("pos_cat__", "")
            )
            ket_qua.append(
                {
                    "feature": ten_sach,
                    "coefficient": round(float(w), 4),
                    "abs_coefficient": round(abs(float(w)), 4),
                    "direction": "Positive (+)" if w > 0 else "Negative (-)",
                }
            )
    return pd.DataFrame(ket_qua).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def phan_loai_ket_qua_du_doan(y_true: int, y_pred: int) -> str:
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 0:
        return "TN"
    if y_true == 1 and y_pred == 0:
        return "FN"
    return "FP"


def phan_tich_loi_du_doan(
    df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    cot_thong_tin = [
        "nfl_id",
        "display_name",
        "combine_position",
        "draft_year",
        "career_games_started",
        "starts_per_season",
        "ngs_final_score",
    ]
    cot_hop_le = [c for c in cot_thong_tin if c in df.columns]
    bang_loi = df.loc[X_test.index, cot_hop_le].copy()
    bang_loi["y_true"] = y_test.to_numpy()
    bang_loi["y_prob"] = np.round(y_prob, 4)
    bang_loi["y_pred"] = y_pred
    if "starts_per_season" in bang_loi.columns:
        bang_loi["starts_per_season"] = bang_loi["starts_per_season"].round(2)

    bang_loi["outcome"] = [
        phan_loai_ket_qua_du_doan(int(t), int(p))
        for t, p in zip(bang_loi["y_true"], bang_loi["y_pred"])
    ]
    bang_loi["error_margin"] = np.round(np.abs(bang_loi["y_true"] - bang_loi["y_prob"]), 4)
    return (
        bang_loi[bang_loi["outcome"].isin(["FN", "FP"])]
        .sort_values(["outcome", "error_margin"], ascending=[True, False])
        .reset_index(drop=True)
    )


def xuat_bao_cao_danh_gia(
    summary_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    report_dir: Path,
    df: pd.DataFrame | None = None,
    ablation_df: pd.DataFrame | None = None,
) -> dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "model_evaluation_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    best_row = chon_mo_hinh_tot_nhat(summary_df)
    best_pipe = joblib.load(best_row["artifact_path"])
    best_prob = best_pipe.predict_proba(X_test)[:, 1]
    best_thr = float(best_row["Threshold"])
    best_pred = (best_prob >= best_thr).astype(int)

    pred_df = pd.DataFrame(
        {
            "combine_position": X_test["combine_position"].to_numpy(),
            "draft_year": X_test["draft_year"].to_numpy(),
            "y_true": y_test.to_numpy(),
            "y_prob": np.round(best_prob, 4),
            "y_pred": best_pred,
            "correct": (best_pred == y_test.to_numpy()).astype(int),
        },
        index=X_test.index,
    )
    pred_path = report_dir / "test_predictions.csv"
    pred_df.to_csv(pred_path, index_label="row_idx")

    coef_df = trich_xuat_trong_so_mo_hinh(best_pipe)
    coef_path = report_dir / "feature_coefficients.csv"
    coef_df.to_csv(coef_path, index=False)

    err_df = (
        phan_tich_loi_du_doan(df, X_test, y_test, best_prob, best_pred)
        if df is not None
        else pd.DataFrame()
    )
    err_path = report_dir / "error_analysis.csv"
    err_df.to_csv(err_path, index=False)

    delta_df = so_sanh_co_ban_va_nang_cao(summary_df)
    pos_df = phan_tich_theo_vi_tri(X_test, y_test, best_prob, best_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, best_pred, labels=[0, 1]).ravel()

    cot_hien_thi = [
        "feature_set",
        "tier",
        "model",
        "transformed_features",
        "Train_AUC",
        "Val_AUC",
        "Val_AUC_std",
        "Val_F1",
        "Threshold",
        "Test_AUC",
        "Test_PR_AUC",
        "Test_F1",
        "Test_Prec",
        "Test_Rec",
        "Test_Acc",
        "best_params",
    ]
    dong_md = [
        "# Model Evaluation Report",
        "",
        "## 1. Cross-Validation and Held-Out Test Summary",
        "",
        "```text",
        summary_df[cot_hien_thi].to_string(index=False),
        "```",
        "",
        "## 2. Best Model Selected Strictly by Validation ROC-AUC",
        "",
        f"- Target Definition: `starts_per_season = career_games_started / (2026 - draft_year) >= {NGUONG_TRAN_DA_CHINH_MOI_MUA:.1f}`",
        f"- Feature Set: `{best_row['feature_set']}` (Selected Features: `{int(best_row['transformed_features'])}`)",
        f"- Model: `{best_row['model']}` ({best_row['tier']})",
        f"- Best Hyperparameters: `{best_row['best_params']}`",
        f"- OOF Optimal Threshold: `{best_row['Threshold']:.2f}`",
        f"- Train AUC: `{best_row['Train_AUC']:.4f}` | Val AUC: `{best_row['Val_AUC']:.4f} +/- {best_row['Val_AUC_std']:.4f}` | Overfit Gap: `{best_row['Overfit_Gap']:.4f}`",
        f"- Test AUC: `{best_row['Test_AUC']:.4f}` | Test PR-AUC: `{best_row['Test_PR_AUC']:.4f}` | Test F1: `{best_row['Test_F1']:.4f}`",
        f"- Test Precision: `{best_row['Test_Prec']:.4f}` | Test Recall: `{best_row['Test_Rec']:.4f}` | Test Accuracy: `{best_row['Test_Acc']:.4f}`",
        f"- Test Confusion Matrix: `TN={tn}, FP={fp}, FN={fn}, TP={tp}`",
        "",
        "## 3. Baseline vs Engineered (+ L1 Selection) Comparison",
        "",
        "```text",
        delta_df.to_string(index=False),
        "```",
        "",
    ]

    if ablation_df is not None and not ablation_df.empty:
        dong_md.extend(
            [
                "## 4. Pure Physical / No-NGS Ablation Audit (Removing Pre-Draft NGS Scores)",
                "",
                "```text",
                ablation_df.to_string(index=False),
                "```",
                "",
            ]
        )

    if not coef_df.empty:
        dong_md.extend(
            [
                "## 5. Best Model Non-Zero Coefficients (Interpretability)",
                "",
                "```text",
                coef_df.to_string(index=False),
                "```",
                "",
            ]
        )

    dong_md.extend(
        [
            "## 6. Per-Position Held-Out Test Breakdown (Best Model)",
            "",
            "```text",
            pos_df.to_string(index=False),
            "```",
            "",
        ]
    )

    if not err_df.empty:
        fn_df = err_df[err_df["outcome"] == "FN"].head(10)
        fp_df = err_df[err_df["outcome"] == "FP"].head(10)
        dong_md.extend(
            [
                f"## 7. Automated Error Analysis (FN={int(fn)} Missed Starters, FP={int(fp)} Overestimated Reserves)",
                "",
                "### Top False Negatives (Actual Starters Predicted as Reserve)",
                "",
                "```text",
                fn_df.to_string(index=False) if not fn_df.empty else "None",
                "```",
                "",
                "### Top False Positives (Actual Reserves Predicted as Starter)",
                "",
                "```text",
                fp_df.to_string(index=False) if not fp_df.empty else "None",
                "```",
                "",
            ]
        )

    md_path = report_dir / "evaluation_report.md"
    md_path.write_text("\n".join(dong_md), encoding="utf-8")

    return {
        "summary_csv": csv_path,
        "predictions_csv": pred_path,
        "coefficients_csv": coef_path,
        "error_analysis_csv": err_path,
        "report_md": md_path,
    }
