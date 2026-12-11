from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.tracking_extractor import lay_hoac_trich_xuat_cam_bien


NGUONG_TRAN_DA_CHINH_MOI_MUA = 6.0
NAM_MOC_QUAN_SAT = 2026

GIAI_DAI_HOC_MANH = {
    "Southeastern Conference",
    "Big Ten Conference",
    "Atlantic Coast Conference",
    "Big Twelve Conference",
    "Pacific Twelve Conference",
}

COT_THE_CHAT_COMBINE = [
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

COT_DIEM_NGS = [
    "ngs_athleticism_score",
    "ngs_college_production_score",
    "ngs_final_score",
]

COT_COMBINE_GOC = COT_THE_CHAT_COMBINE + COT_DIEM_NGS

COT_BAI_THI_THE_LUC = [
    "ten_yd_split",
    "forty",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
    "bench_reps",
]

COT_VAT_LY_10HZ = [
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

COT_TY_LE_CO_THE = [
    "bmi",
    "wingspan_height_ratio",
    "arm_height_ratio",
]

COT_NGU_CANH = [
    "draft_year",
    "age_at_combine",
    "num_drills_completed",
    "is_power_conference",
    "miss_forty",
    "miss_three_cone",
    "miss_short_shuttle",
    "miss_bench_reps",
]

COT_CAM_RO_RI_TUONG_LAI = {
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

COT_CHUAN_HOA_ZSCORE_VI_TRI = COT_THE_CHAT_COMBINE + COT_TY_LE_CO_THE + COT_VAT_LY_10HZ


class PositionZScoreTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, group_col: str, feature_cols: list[str], eps: float = 1e-6):
        self.group_col = group_col
        self.feature_cols = feature_cols
        self.eps = eps

    def _tra_cuu_theo_vi_tri(
        self,
        bang_theo_nhom: pd.DataFrame,
        du_phong_toan_cuc: pd.Series,
        cac_vi_tri: np.ndarray,
    ) -> np.ndarray:
        ket_qua_nhom = bang_theo_nhom.reindex(cac_vi_tri).to_numpy(dtype=float)
        gia_tri_toan_cuc = du_phong_toan_cuc.to_numpy(dtype=float)
        return np.where(np.isnan(ket_qua_nhom), gia_tri_toan_cuc, ket_qua_nhom)

    def _dien_khuyet_theo_vi_tri(self, df: pd.DataFrame) -> pd.DataFrame:
        gia_tri = df[self.feature_cols].to_numpy(dtype=float, copy=True)
        cac_vi_tri = df[self.group_col].to_numpy()
        trung_vi_dien = self._tra_cuu_theo_vi_tri(
            self.group_medians_, self.global_medians_, cac_vi_tri
        )
        vi_tri_trong = np.isnan(gia_tri)
        gia_tri[vi_tri_trong] = trung_vi_dien[vi_tri_trong]
        ket_qua = pd.DataFrame(gia_tri, columns=self.feature_cols, index=df.index)
        ket_qua[self.group_col] = cac_vi_tri
        return ket_qua

    def fit(self, X: pd.DataFrame, y=None):
        df = X[[self.group_col] + self.feature_cols].copy()
        self.global_medians_ = df[self.feature_cols].median()
        self.group_medians_ = df.groupby(self.group_col)[self.feature_cols].median()

        da_dien = self._dien_khuyet_theo_vi_tri(df)
        self.global_means_ = da_dien[self.feature_cols].mean()
        self.global_stds_ = da_dien[self.feature_cols].std(ddof=0).replace(0.0, 1.0)
        self.group_means_ = da_dien.groupby(self.group_col)[self.feature_cols].mean()
        self.group_stds_ = (
            da_dien.groupby(self.group_col)[self.feature_cols]
            .std(ddof=0)
            .replace(0.0, 1.0)
            .fillna(1.0)
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        da_dien = self._dien_khuyet_theo_vi_tri(X[[self.group_col] + self.feature_cols].copy())
        vals = da_dien[self.feature_cols].to_numpy(dtype=float)
        cac_vi_tri = da_dien[self.group_col].to_numpy()
        mu = self._tra_cuu_theo_vi_tri(self.group_means_, self.global_means_, cac_vi_tri)
        sigma = self._tra_cuu_theo_vi_tri(self.group_stds_, self.global_stds_, cac_vi_tri)
        sigma = np.clip(sigma, a_min=self.eps, a_max=None)
        return (vals - mu) / sigma

    def get_feature_names_out(self, input_features=None):
        return np.array([f"z_{col}" for col in self.feature_cols], dtype=object)


def them_nhan_muc_tieu_chuan_hoa(df: pd.DataFrame) -> pd.DataFrame:
    so_mua_thi_dau = (NAM_MOC_QUAN_SAT - df["draft_year"]).clip(lower=1)
    df["starts_per_season"] = df["career_games_started"] / so_mua_thi_dau
    df["is_starter"] = (df["starts_per_season"] >= NGUONG_TRAN_DA_CHINH_MOI_MUA).astype(int)
    return df


def them_dac_trung_combine_va_ngu_canh(df: pd.DataFrame) -> pd.DataFrame:
    ngay_sinh = pd.to_datetime(df["birth_date"], errors="coerce")
    ngay_combine = pd.to_datetime(df["draft_year"].astype(str) + "-03-01")
    df["age_at_combine"] = (ngay_combine - ngay_sinh).dt.days / 365.25

    chieu_cao_m = df["combine_height"] * 0.0254
    can_nang_kg = df["combine_weight"] * 0.45359237
    df["bmi"] = can_nang_kg / (chieu_cao_m ** 2)
    df["wingspan_height_ratio"] = df["wing_span"] / df["combine_height"]
    df["arm_height_ratio"] = df["arm_length"] / df["combine_height"]

    df["num_drills_completed"] = df[COT_BAI_THI_THE_LUC].notna().sum(axis=1)
    df["is_power_conference"] = df["college_conference"].isin(GIAI_DAI_HOC_MANH).astype(int)

    df["miss_forty"] = df["forty"].isna().astype(int)
    df["miss_three_cone"] = df["three_cone"].isna().astype(int)
    df["miss_short_shuttle"] = df["short_shuttle"].isna().astype(int)
    df["miss_bench_reps"] = df["bench_reps"].isna().astype(int)
    return df


def xay_dung_bo_du_lieu(
    raw_dir: Path,
    processed_dir: Path,
    force_recompute_tracking: bool = False,
) -> pd.DataFrame:
    players = pd.read_csv(raw_dir / "players.csv")
    combine = pd.read_csv(raw_dir / "combine_results.csv")
    career = pd.read_csv(raw_dir / "player_career_successes.csv")

    tracking_feats = lay_hoac_trich_xuat_cam_bien(
        raw_dir / "combine_tracking.csv",
        combine,
        processed_dir / "tracking_features.csv",
        force_recompute=force_recompute_tracking,
    )

    df = (
        players.merge(combine, on=["nfl_id", "draft_year"], how="inner")
        .merge(career, on="nfl_id", how="inner")
        .merge(tracking_feats, on="nfl_id", how="left")
    )
    df = them_nhan_muc_tieu_chuan_hoa(df)
    df = them_dac_trung_combine_va_ngu_canh(df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_dir / "modeling_dataset.csv", index=False)
    return df


def tinh_bang_zscore_theo_vi_tri(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    transformer = PositionZScoreTransformer(group_col="combine_position", feature_cols=cols)
    z_arr = transformer.fit_transform(df)
    z_cols = [f"z_{c}" for c in cols]
    return pd.DataFrame(z_arr, columns=z_cols, index=df.index)


def tao_bo_tien_xu_ly_co_ban(include_ngs: bool = True) -> ColumnTransformer:
    cot_so = COT_COMBINE_GOC if include_ngs else COT_THE_CHAT_COMBINE
    nhanh_so = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    nhanh_vi_tri = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("raw_num", nhanh_so, cot_so + ["draft_year"]),
            ("pos_cat", nhanh_vi_tri, ["combine_position"]),
        ],
        remainder="drop",
    )


def tao_bo_tien_xu_ly_nang_cao(include_ngs: bool = True) -> ColumnTransformer:
    nhanh_zscore = Pipeline(
        steps=[
            (
                "pos_zscore",
                PositionZScoreTransformer(
                    group_col="combine_position",
                    feature_cols=COT_CHUAN_HOA_ZSCORE_VI_TRI,
                ),
            ),
        ]
    )
    cot_ngu_canh = (COT_DIEM_NGS + COT_NGU_CANH) if include_ngs else COT_NGU_CANH
    nhanh_ngu_canh = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    nhanh_vi_tri = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("pos_z", nhanh_zscore, ["combine_position"] + COT_CHUAN_HOA_ZSCORE_VI_TRI),
            ("context", nhanh_ngu_canh, cot_ngu_canh),
            ("pos_cat", nhanh_vi_tri, ["combine_position"]),
        ],
        remainder="drop",
    )


def chia_tap_huan_luyen_va_kiem_tra(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    cot_dau_vao = list(
        dict.fromkeys(["combine_position"] + COT_CHUAN_HOA_ZSCORE_VI_TRI + COT_DIEM_NGS + COT_NGU_CANH)
    )
    cot_bi_ro_ri = COT_CAM_RO_RI_TUONG_LAI.intersection(cot_dau_vao)
    if cot_bi_ro_ri:
        raise ValueError(f"Phat hien cot ro ri tuong lai trong dau vao: {sorted(cot_bi_ro_ri)}")

    X = df[cot_dau_vao].copy()
    y = df["is_starter"].copy()
    khoa_phan_tang = df["combine_position"].astype(str) + "_" + df["is_starter"].astype(str)
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=khoa_phan_tang
    )
