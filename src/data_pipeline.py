from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.tracking_extractor import get_or_extract_tracking_features


TARGET_STARTS_PER_SEASON_THRESHOLD = 6.0
REFERENCE_SEASON_YEAR = 2026

POWER_CONFERENCES = {
    "Southeastern Conference",
    "Big Ten Conference",
    "Atlantic Coast Conference",
    "Big Twelve Conference",
    "Pacific Twelve Conference",
}

RAW_PHYSICAL_COMBINE_COLS = [
    "combine_height",
    "combine_weight",
    "hand_size",
    "arm_length",
    "wing_span",
    "ten_yd_split",
    "forty",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
    "bench_reps",
]

NGS_SCORE_COLS = [
    "ngs_athleticism_score",
    "ngs_college_production_score",
    "ngs_final_score",
]

RAW_COMBINE_COLS = RAW_PHYSICAL_COMBINE_COLS + NGS_SCORE_COLS

TIMED_DRILL_COLS = [
    "ten_yd_split",
    "forty",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
    "bench_reps",
]

PHYSICS_COLS = [
    "v_max_mps",
    "v_p95_mps",
    "a_max_mps2",
    "explosive_acc_1s_max",
    "explosive_acc_1s_mean",
    "forty_explosive_acc_1s",
    "speed_after_1s_max",
    "decel_max_mps2",
    "cut_decel_max_mps2",
    "cut_decel_mean_mps2",
    "centripetal_acc_max",
    "max_turn_rate_deg_s",
    "kinetic_energy_max_j",
    "kinetic_energy_p95_j",
    "braking_force_cut_n",
    "braking_force_total_n",
    "explosive_force_1s_n",
    "peak_power_w",
    "momentum_max_kg_mps",
]

DERIVED_BIO_COLS = [
    "bmi",
    "wingspan_height_ratio",
    "arm_height_ratio",
]

CONTEXT_COLS = [
    "draft_year",
    "age_at_combine",
    "num_drills_completed",
    "is_power_conference",
    "miss_forty",
    "miss_three_cone",
    "miss_short_shuttle",
    "miss_bench_reps",
]

FORBIDDEN_LEAKAGE_COLS = {
    "draft_round",
    "draft_pick_within_round",
    "draft_overall_pick",
    "career_offensive_snaps",
    "career_defensive_snaps",
    "career_special_teams_snaps",
    "career_games_active",
    "career_games_started",
    "ap_all_pro_1st_team",
    "ap_all_pro_2nd_team",
    "pro_bowl_original_ballot",
    "starts_per_season",
    "is_starter",
}

ENGINEERED_ZSCORE_COLS = RAW_PHYSICAL_COMBINE_COLS + DERIVED_BIO_COLS + PHYSICS_COLS


class PositionZScoreTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, group_col: str, feature_cols: list[str], eps: float = 1e-6):
        self.group_col = group_col
        self.feature_cols = feature_cols
        self.eps = eps

    def fit(self, X: pd.DataFrame, y=None):
        df = X[[self.group_col] + self.feature_cols].copy()
        self.global_medians_ = df[self.feature_cols].median()
        self.group_medians_ = df.groupby(self.group_col)[self.feature_cols].median()

        imputed = self._impute_frame(df)
        self.global_means_ = imputed[self.feature_cols].mean()
        self.global_stds_ = imputed[self.feature_cols].std(ddof=0).replace(0.0, 1.0)
        self.group_means_ = imputed.groupby(self.group_col)[self.feature_cols].mean()
        self.group_stds_ = (
            imputed.groupby(self.group_col)[self.feature_cols]
            .std(ddof=0)
            .replace(0.0, 1.0)
            .fillna(1.0)
        )
        return self

    def _impute_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        vals = df[self.feature_cols].to_numpy(dtype=float, copy=True)
        groups = df[self.group_col].to_numpy()
        med_lookup = self.group_medians_.reindex(groups).to_numpy(dtype=float)
        global_med = self.global_medians_.to_numpy(dtype=float)
        fill_vals = np.where(np.isnan(med_lookup), global_med, med_lookup)
        nan_mask = np.isnan(vals)
        vals[nan_mask] = fill_vals[nan_mask]
        out = pd.DataFrame(vals, columns=self.feature_cols, index=df.index)
        out[self.group_col] = groups
        return out

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X[[self.group_col] + self.feature_cols].copy()
        imputed = self._impute_frame(df)
        vals = imputed[self.feature_cols].to_numpy(dtype=float)
        groups = imputed[self.group_col].to_numpy()
        mu_lookup = self.group_means_.reindex(groups).to_numpy(dtype=float)
        mu = np.where(np.isnan(mu_lookup), self.global_means_.to_numpy(dtype=float), mu_lookup)
        sd_lookup = self.group_stds_.reindex(groups).to_numpy(dtype=float)
        sigma = np.where(np.isnan(sd_lookup), self.global_stds_.to_numpy(dtype=float), sd_lookup)
        sigma = np.clip(sigma, a_min=self.eps, a_max=None)
        return (vals - mu) / sigma

    def get_feature_names_out(self, input_features=None):
        return np.array([f"z_{col}" for col in self.feature_cols], dtype=object)


def build_modeling_dataset(
    raw_dir: Path,
    processed_dir: Path,
    force_recompute_tracking: bool = False,
) -> pd.DataFrame:
    players = pd.read_csv(raw_dir / "players.csv")
    combine = pd.read_csv(raw_dir / "combine_results.csv")
    career = pd.read_csv(raw_dir / "player_career_successes.csv")

    tracking_cache = processed_dir / "tracking_features.csv"
    tracking_feats = get_or_extract_tracking_features(
        raw_dir / "combine_tracking.csv",
        combine,
        tracking_cache,
        force_recompute=force_recompute_tracking,
    )

    df = (
        players.merge(combine, on=["nfl_id", "draft_year"], how="inner")
        .merge(career, on="nfl_id", how="inner")
        .merge(tracking_feats, on="nfl_id", how="left")
    )

    seasons_elapsed = (REFERENCE_SEASON_YEAR - df["draft_year"]).clip(lower=1)
    df["starts_per_season"] = df["career_games_started"] / seasons_elapsed
    df["is_starter"] = (df["starts_per_season"] >= TARGET_STARTS_PER_SEASON_THRESHOLD).astype(int)

    birth_dt = pd.to_datetime(df["birth_date"], errors="coerce")
    combine_dt = pd.to_datetime(df["draft_year"].astype(str) + "-03-01")
    df["age_at_combine"] = (combine_dt - birth_dt).dt.days / 365.25

    height_m = df["combine_height"] * 0.0254
    weight_kg = df["combine_weight"] * 0.45359237
    df["bmi"] = weight_kg / (height_m ** 2)
    df["wingspan_height_ratio"] = df["wing_span"] / df["combine_height"]
    df["arm_height_ratio"] = df["arm_length"] / df["combine_height"]

    df["num_drills_completed"] = df[TIMED_DRILL_COLS].notna().sum(axis=1)
    df["is_power_conference"] = df["college_conference"].isin(POWER_CONFERENCES).astype(int)

    df["miss_forty"] = df["forty"].isna().astype(int)
    df["miss_three_cone"] = df["three_cone"].isna().astype(int)
    df["miss_short_shuttle"] = df["short_shuttle"].isna().astype(int)
    df["miss_bench_reps"] = df["bench_reps"].isna().astype(int)

    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_dir / "modeling_dataset.csv", index=False)
    return df


def compute_position_zscore_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    transformer = PositionZScoreTransformer(group_col="combine_position", feature_cols=cols)
    z_arr = transformer.fit_transform(df)
    z_cols = [f"z_{c}" for c in cols]
    return pd.DataFrame(z_arr, columns=z_cols, index=df.index)


def create_baseline_preprocessor(include_ngs: bool = True) -> ColumnTransformer:
    raw_cols = RAW_COMBINE_COLS if include_ngs else RAW_PHYSICAL_COMBINE_COLS
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("raw_num", numeric_pipe, raw_cols + ["draft_year"]),
            ("pos_cat", cat_pipe, ["combine_position"]),
        ],
        remainder="drop",
    )


def create_engineered_preprocessor(include_ngs: bool = True) -> ColumnTransformer:
    pos_z_pipe = Pipeline(
        steps=[
            (
                "pos_zscore",
                PositionZScoreTransformer(
                    group_col="combine_position",
                    feature_cols=ENGINEERED_ZSCORE_COLS,
                ),
            ),
        ]
    )
    ctx_cols = (NGS_SCORE_COLS + CONTEXT_COLS) if include_ngs else CONTEXT_COLS
    context_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("pos_z", pos_z_pipe, ["combine_position"] + ENGINEERED_ZSCORE_COLS),
            ("context", context_pipe, ctx_cols),
            ("pos_cat", cat_pipe, ["combine_position"]),
        ],
        remainder="drop",
    )


def split_dataset(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    feature_cols = list(
        dict.fromkeys(["combine_position"] + ENGINEERED_ZSCORE_COLS + NGS_SCORE_COLS + CONTEXT_COLS)
    )
    leaked = FORBIDDEN_LEAKAGE_COLS.intersection(feature_cols)
    if leaked:
        raise ValueError(f"Leakage columns detected in features: {sorted(leaked)}")
    X = df[feature_cols].copy()
    y = df["is_starter"].copy()
    strat_key = df["combine_position"].astype(str) + "_" + df["is_starter"].astype(str)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=strat_key)
