from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_pipeline import (
    tao_bo_tien_xu_ly_co_ban,
    tao_bo_tien_xu_ly_nang_cao,
)


def khoi_tao_danh_sach_mo_hinh(random_state: int = 42) -> dict:
    return {
        "decision_tree": (
            "Basic",
            DecisionTreeClassifier(
                criterion="entropy",
                max_depth=3,
                min_samples_leaf=15,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "gaussian_nb": (
            "Basic",
            GaussianNB(),
        ),
        "svm_rbf": (
            "Basic",
            CalibratedClassifierCV(
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=random_state,
                ),
                cv=3,
                ensemble=False,
            ),
        ),
        "logistic_regression": (
            "Extended",
            LogisticRegression(
                solver="saga",
                max_iter=3000,
                tol=1e-3,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "random_forest": (
            "Extended",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
        ),
    }


def tao_luoi_sieu_tham_so() -> dict:
    return {
        "decision_tree": {
            "classifier__criterion": ["entropy", "gini"],
            "classifier__max_depth": [2, 3, 4],
            "classifier__min_samples_leaf": [10, 15, 25],
        },
        "gaussian_nb": {
            "classifier__var_smoothing": [1e-9, 1e-6, 1e-4, 1e-2, 1e-1, 0.5],
        },
        "svm_rbf": {
            "classifier__estimator__C": [0.3, 1.0, 3.0],
            "classifier__estimator__gamma": ["scale", 0.01, 0.03],
        },
        "logistic_regression": {
            "classifier__C": [0.03, 0.05, 0.1, 0.3, 1.0],
            "classifier__l1_ratio": [0.0, 0.5, 1.0],
        },
        "random_forest": {
            "classifier__max_depth": [3, 4, 6],
            "classifier__min_samples_leaf": [5, 10, 15],
        },
    }


def tao_bo_loc_dac_trung_l1(random_state: int = 42, max_features: int = 18) -> SelectFromModel:
    return SelectFromModel(
        LogisticRegression(
            solver="saga",
            max_iter=3000,
            tol=1e-3,
            C=0.1,
            l1_ratio=1.0,
            class_weight="balanced",
            random_state=random_state,
        ),
        max_features=max_features,
    )


def tim_nguong_f1_toi_uu(y_true: pd.Series, y_prob: np.ndarray) -> tuple[float, float]:
    cac_nguong = np.linspace(0.20, 0.75, 56)
    nguong_tot_nhat = 0.50
    f1_tot_nhat = -1.0
    for thr in cac_nguong:
        diem_f1 = f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)
        if diem_f1 > f1_tot_nhat:
            f1_tot_nhat = float(diem_f1)
            nguong_tot_nhat = float(thr)
    return nguong_tot_nhat, f1_tot_nhat


def dinh_dang_tham_so_toi_uu(params: dict) -> str:
    danh_sach = []
    for k, v in params.items():
        ten_ngan = k.replace("classifier__estimator__", "").replace("classifier__", "")
        danh_sach.append(f"{ten_ngan}={v}")
    return ", ".join(danh_sach)


def cham_diem_tap_kiem_tra(
    best_pipeline: Pipeline,
    nguong_cat: float,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= nguong_cat).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()
    return {
        "Test_AUC": round(float(roc_auc_score(y_test, test_prob)), 4),
        "Test_PR_AUC": round(float(average_precision_score(y_test, test_prob)), 4),
        "Test_F1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        "Test_Prec": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "Test_Rec": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
        "Test_Acc": round(float(accuracy_score(y_test, test_pred)), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def huan_luyen_tat_ca_mo_hinh(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_dir: Path,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
    random_state: int = 42,
    cv_splits: int = 5,
) -> pd.DataFrame:
    model_dir.mkdir(parents=True, exist_ok=True)
    danh_sach_mo_hinh = khoi_tao_danh_sach_mo_hinh(random_state=random_state)
    luoi_tham_so = tao_luoi_sieu_tham_so()
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cac_nhanh_dac_trung = {
        "baseline": tao_bo_tien_xu_ly_co_ban,
        "engineered": tao_bo_tien_xu_ly_nang_cao,
    }

    ket_qua = []
    for ten_nhanh, ham_tien_xu_ly in cac_nhanh_dac_trung.items():
        for ten_mo_hinh, (tang, bo_phan_loai) in danh_sach_mo_hinh.items():
            t0 = time.perf_counter()
            cac_buoc = [("preprocessor", ham_tien_xu_ly())]
            if ten_nhanh == "engineered":
                cac_buoc.append(("selector", tao_bo_loc_dac_trung_l1(random_state=random_state)))
            cac_buoc.append(("classifier", bo_phan_loai))
            pipeline_goc = Pipeline(steps=cac_buoc)

            search = GridSearchCV(
                estimator=pipeline_goc,
                param_grid=luoi_tham_so[ten_mo_hinh],
                cv=cv,
                scoring="roc_auc",
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train)
            mo_hinh_toi_uu = search.best_estimator_

            oof_prob = cross_val_predict(
                mo_hinh_toi_uu,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=1,
            )[:, 1]
            nguong_toi_uu, val_f1 = tim_nguong_f1_toi_uu(y_train, oof_prob)
            val_auc = float(search.best_score_)
            val_auc_std = float(search.cv_results_["std_test_score"][search.best_index_])
            val_pr_auc = float(average_precision_score(y_train, oof_prob))

            train_prob = mo_hinh_toi_uu.predict_proba(X_train)[:, 1]
            train_auc = float(roc_auc_score(y_train, train_prob))

            thoi_gian_chay = time.perf_counter() - t0
            so_dac_trung = mo_hinh_toi_uu[:-1].transform(X_train.iloc[:2]).shape[1]
            duong_dan_luu = model_dir / f"{ten_nhanh}_{ten_mo_hinh}.joblib"
            joblib.dump(mo_hinh_toi_uu, duong_dan_luu)

            ban_ghi = {
                "feature_set": ten_nhanh,
                "tier": tang,
                "model": ten_mo_hinh,
                "transformed_features": int(so_dac_trung),
                "Train_AUC": round(train_auc, 4),
                "Val_AUC": round(val_auc, 4),
                "Val_AUC_std": round(val_auc_std, 4),
                "Val_PR_AUC": round(val_pr_auc, 4),
                "Val_F1": round(val_f1, 4),
                "Threshold": round(nguong_toi_uu, 2),
                "Overfit_Gap": round(train_auc - val_auc, 4),
                "train_time_sec": round(thoi_gian_chay, 4),
                "best_params": dinh_dang_tham_so_toi_uu(search.best_params_),
                "artifact_path": str(duong_dan_luu),
            }
            if X_test is not None and y_test is not None:
                ban_ghi.update(cham_diem_tap_kiem_tra(mo_hinh_toi_uu, nguong_toi_uu, X_test, y_test))
            ket_qua.append(ban_ghi)
    return pd.DataFrame(ket_qua)


def chay_kiem_toan_bo_ngs(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
    cv_splits: int = 5,
) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    luoi_lr = {
        "classifier__C": [0.03, 0.05, 0.1, 0.3, 1.0],
        "classifier__l1_ratio": [0.0, 0.5, 1.0],
    }
    cac_kich_ban = [
        ("baseline_no_ngs", tao_bo_tien_xu_ly_co_ban(include_ngs=False), False),
        ("engineered_no_ngs", tao_bo_tien_xu_ly_nang_cao(include_ngs=False), True),
    ]
    ket_qua = []
    for ten_kich_ban, bo_tien_xu_ly, dung_loc_l1 in cac_kich_ban:
        cac_buoc = [("preprocessor", bo_tien_xu_ly)]
        if dung_loc_l1:
            cac_buoc.append(("selector", tao_bo_loc_dac_trung_l1(random_state=random_state)))
        cac_buoc.append(
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    max_iter=3000,
                    tol=1e-3,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            )
        )
        search = GridSearchCV(
            estimator=Pipeline(steps=cac_buoc),
            param_grid=luoi_lr,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        mo_hinh_tot = search.best_estimator_
        val_auc = float(search.best_score_)
        test_auc = float(roc_auc_score(y_test, mo_hinh_tot.predict_proba(X_test)[:, 1]))
        so_cot = mo_hinh_tot[:-1].transform(X_train.iloc[:2]).shape[1]
        ket_qua.append(
            {
                "ablation_set": ten_kich_ban,
                "selected_features": int(so_cot),
                "Val_AUC": round(val_auc, 4),
                "Test_AUC": round(test_auc, 4),
                "best_params": dinh_dang_tham_so_toi_uu(search.best_params_),
            }
        )
    return pd.DataFrame(ket_qua)
