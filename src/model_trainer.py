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
    create_baseline_preprocessor,
    create_engineered_preprocessor,
)


def build_model_specs(random_state: int = 42) -> dict:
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


def build_param_grids() -> dict:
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


def create_l1_feature_selector(random_state: int = 42, max_features: int = 18) -> SelectFromModel:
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


def find_optimal_f1_threshold(y_true: pd.Series, y_prob: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.20, 0.75, 56)
    best_thr = 0.50
    best_f1 = -1.0
    for thr in thresholds:
        score = f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = float(thr)
    return best_thr, best_f1


def format_best_params(params: dict) -> str:
    cleaned = []
    for k, v in params.items():
        short_k = k.replace("classifier__estimator__", "").replace("classifier__", "")
        cleaned.append(f"{short_k}={v}")
    return ", ".join(cleaned)


def train_all_pipelines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_dir: Path,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
    random_state: int = 42,
    cv_splits: int = 5,
) -> pd.DataFrame:
    model_dir.mkdir(parents=True, exist_ok=True)
    specs = build_model_specs(random_state=random_state)
    param_grids = build_param_grids()
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    feature_sets = {
        "baseline": create_baseline_preprocessor,
        "engineered": create_engineered_preprocessor,
    }

    records = []
    for set_name, prep_factory in feature_sets.items():
        for model_name, (tier, estimator) in specs.items():
            t0 = time.perf_counter()
            steps = [("preprocessor", prep_factory())]
            if set_name == "engineered":
                steps.append(("selector", create_l1_feature_selector(random_state=random_state)))
            steps.append(("classifier", estimator))
            base_pipeline = Pipeline(steps=steps)

            search = GridSearchCV(
                estimator=base_pipeline,
                param_grid=param_grids[model_name],
                cv=cv,
                scoring="roc_auc",
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_pipeline = search.best_estimator_

            oof_prob = cross_val_predict(
                best_pipeline,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=1,
            )[:, 1]
            best_thr, val_f1 = find_optimal_f1_threshold(y_train, oof_prob)
            val_auc = float(search.best_score_)
            val_auc_std = float(search.cv_results_["std_test_score"][search.best_index_])
            val_pr_auc = float(average_precision_score(y_train, oof_prob))

            train_prob = best_pipeline.predict_proba(X_train)[:, 1]
            train_auc = float(roc_auc_score(y_train, train_prob))

            elapsed = time.perf_counter() - t0
            n_transformed = best_pipeline[:-1].transform(X_train.iloc[:2]).shape[1]
            save_path = model_dir / f"{set_name}_{model_name}.joblib"
            joblib.dump(best_pipeline, save_path)

            record = {
                "feature_set": set_name,
                "tier": tier,
                "model": model_name,
                "transformed_features": int(n_transformed),
                "Train_AUC": round(train_auc, 4),
                "Val_AUC": round(val_auc, 4),
                "Val_AUC_std": round(val_auc_std, 4),
                "Val_PR_AUC": round(val_pr_auc, 4),
                "Val_F1": round(val_f1, 4),
                "Threshold": round(best_thr, 2),
                "Overfit_Gap": round(train_auc - val_auc, 4),
                "train_time_sec": round(elapsed, 4),
                "best_params": format_best_params(search.best_params_),
                "artifact_path": str(save_path),
            }

            if X_test is not None and y_test is not None:
                test_prob = best_pipeline.predict_proba(X_test)[:, 1]
                test_pred = (test_prob >= best_thr).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()
                record.update(
                    {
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
                )

            records.append(record)
    return pd.DataFrame(records)


def run_no_ngs_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
    cv_splits: int = 5,
) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    param_grid = {
        "classifier__C": [0.03, 0.05, 0.1, 0.3, 1.0],
        "classifier__l1_ratio": [0.0, 0.5, 1.0],
    }
    configs = [
        ("baseline_no_ngs", create_baseline_preprocessor(include_ngs=False), False),
        ("engineered_no_ngs", create_engineered_preprocessor(include_ngs=False), True),
    ]
    rows = []
    for name, prep, use_selector in configs:
        steps = [("preprocessor", prep)]
        if use_selector:
            steps.append(("selector", create_l1_feature_selector(random_state=random_state)))
        steps.append(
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
            estimator=Pipeline(steps=steps),
            param_grid=param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        val_auc = float(search.best_score_)
        test_auc = float(roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]))
        n_feat = best[:-1].transform(X_train.iloc[:2]).shape[1]
        rows.append(
            {
                "ablation_set": name,
                "selected_features": int(n_feat),
                "Val_AUC": round(val_auc, 4),
                "Test_AUC": round(test_auc, 4),
                "best_params": format_best_params(search.best_params_),
            }
        )
    return pd.DataFrame(rows)
