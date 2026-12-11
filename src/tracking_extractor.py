from pathlib import Path
import numpy as np
import pandas as pd


YD_TO_M = 0.9144
LB_TO_KG = 0.45359237
DT_SEC = 0.1

COT_CAM_BIEN = [
    "nfl_id",
    "event_id",
    "entity_type",
    "time",
    "drill_type",
    "s",
    "a",
    "dis",
    "dir",
]


def loc_du_lieu_cau_thu(tracking_path: Path) -> pd.DataFrame:
    tr = pd.read_csv(tracking_path, usecols=COT_CAM_BIEN)
    tr = tr[tr["entity_type"] == "PLAYER"].copy()
    tr["ts"] = pd.to_datetime(tr["time"])
    return tr.sort_values(["nfl_id", "event_id", "ts"], kind="mergesort").reset_index(drop=True)


def tinh_dong_hoc_tung_khung(tr: pd.DataFrame) -> pd.DataFrame:
    tr["s_mps"] = tr["s"] * YD_TO_M
    tr["a_mps2"] = tr["a"] * YD_TO_M

    cung_su_kien = tr["event_id"].eq(tr["event_id"].shift(1))
    delta_v = tr["s_mps"] - tr["s_mps"].shift(1)
    tr["a_long_mps2"] = np.where(cung_su_kien, delta_v / DT_SEC, 0.0)
    tr["decel_mps2"] = np.where(tr["a_long_mps2"] < 0.0, -tr["a_long_mps2"], 0.0)

    goc_lech_tho = np.abs(tr["dir"] - tr["dir"].shift(1))
    goc_xoay = np.minimum(goc_lech_tho, 360.0 - goc_lech_tho)
    tr["dtheta_deg"] = np.where(cung_su_kien, goc_xoay, 0.0)
    tr["omega_rad_s"] = np.deg2rad(tr["dtheta_deg"]) / DT_SEC

    la_pha_cat_huong = (tr["dtheta_deg"] >= 8.0) & (tr["s_mps"] >= 1.0)
    tr["is_cut"] = la_pha_cat_huong
    tr["cut_decel_mps2"] = np.where(la_pha_cat_huong, tr["decel_mps2"], 0.0)
    tr["centripetal_acc_mps2"] = np.where(la_pha_cat_huong, tr["s_mps"] * tr["omega_rad_s"], 0.0)
    tr["frame_idx"] = tr.groupby("event_id", sort=False).cumcount()
    return tr


def tong_hop_chi_so_cau_thu(tr: pd.DataFrame) -> pd.DataFrame:
    khung_1s_dau = tr[tr["frame_idx"] < 10]
    but_toc_tung_bai = khung_1s_dau.groupby(["nfl_id", "event_id", "drill_type"], sort=False).agg(
        ev_acc_1s_mean=("a_mps2", "mean"),
        ev_acc_1s_max=("a_mps2", "max"),
        ev_speed_1s_end=("s_mps", "max"),
    ).reset_index()

    but_toc_chung = but_toc_tung_bai.groupby("nfl_id", sort=False).agg(
        explosive_acc_1s_max=("ev_acc_1s_max", "max"),
        explosive_acc_1s_mean=("ev_acc_1s_mean", "max"),
        speed_after_1s_max=("ev_speed_1s_end", "max"),
    )

    but_toc_40yd = but_toc_tung_bai[but_toc_tung_bai["drill_type"] == "FORTY_YARD_DASH"].groupby(
        "nfl_id", sort=False
    ).agg(
        forty_explosive_acc_1s=("ev_acc_1s_mean", "max"),
    )

    khung_phanh_cat = tr[tr["is_cut"] & (tr["decel_mps2"] > 0.0)]
    thong_ke_cat = khung_phanh_cat.groupby("nfl_id", sort=False).agg(
        cut_decel_mean_mps2=("decel_mps2", "mean"),
        cut_frame_count=("decel_mps2", "size"),
    )

    tong_hop_chung = tr.groupby("nfl_id", sort=False).agg(
        v_max_mps=("s_mps", "max"),
        v_p95_mps=("s_mps", lambda x: np.percentile(x, 95)),
        a_max_mps2=("a_mps2", "max"),
        decel_max_mps2=("decel_mps2", "max"),
        cut_decel_max_mps2=("cut_decel_mps2", "max"),
        centripetal_acc_max=("centripetal_acc_mps2", "max"),
        max_turn_rate_deg_s=("dtheta_deg", lambda x: x.max() / DT_SEC),
        total_tracking_events=("event_id", "nunique"),
        total_tracking_frames=("frame_idx", "size"),
    )

    bang_chi_so = (
        tong_hop_chung.join(but_toc_chung, how="left")
        .join(but_toc_40yd, how="left")
        .join(thong_ke_cat, how="left")
        .reset_index()
    )
    bang_chi_so["forty_explosive_acc_1s"] = bang_chi_so["forty_explosive_acc_1s"].fillna(
        bang_chi_so["explosive_acc_1s_mean"]
    )
    bang_chi_so["cut_decel_mean_mps2"] = bang_chi_so["cut_decel_mean_mps2"].fillna(0.0)
    bang_chi_so["cut_frame_count"] = bang_chi_so["cut_frame_count"].fillna(0.0)
    return bang_chi_so


def them_dac_trung_co_sinh_hoc(bang_chi_so: pd.DataFrame, combine_df: pd.DataFrame) -> pd.DataFrame:
    khoi_luong = combine_df[["nfl_id", "combine_weight"]].drop_duplicates("nfl_id").copy()
    khoi_luong["mass_kg"] = khoi_luong["combine_weight"] * LB_TO_KG
    feats = bang_chi_so.merge(khoi_luong[["nfl_id", "mass_kg"]], on="nfl_id", how="left")

    feats["kinetic_energy_max_j"] = 0.5 * feats["mass_kg"] * (feats["v_max_mps"] ** 2)
    feats["kinetic_energy_p95_j"] = 0.5 * feats["mass_kg"] * (feats["v_p95_mps"] ** 2)
    feats["braking_force_cut_n"] = feats["mass_kg"] * feats["cut_decel_max_mps2"]
    feats["braking_force_total_n"] = feats["mass_kg"] * feats["decel_max_mps2"]
    feats["explosive_force_1s_n"] = feats["mass_kg"] * feats["explosive_acc_1s_max"]
    feats["peak_power_w"] = feats["mass_kg"] * feats["a_max_mps2"] * feats["v_p95_mps"]
    feats["momentum_max_kg_mps"] = feats["mass_kg"] * feats["v_max_mps"]
    return feats.drop(columns=["mass_kg"])


def trich_xuat_dac_trung_cam_bien(tracking_path: Path, combine_df: pd.DataFrame) -> pd.DataFrame:
    du_lieu_cau_thu = loc_du_lieu_cau_thu(tracking_path)
    dong_hoc = tinh_dong_hoc_tung_khung(du_lieu_cau_thu)
    chi_so_cau_thu = tong_hop_chi_so_cau_thu(dong_hoc)
    return them_dac_trung_co_sinh_hoc(chi_so_cau_thu, combine_df)


def lay_hoac_trich_xuat_cam_bien(
    tracking_path: Path,
    combine_df: pd.DataFrame,
    cache_path: Path,
    force_recompute: bool = False,
) -> pd.DataFrame:
    if cache_path.exists() and not force_recompute:
        return pd.read_csv(cache_path)
    feats = trich_xuat_dac_trung_cam_bien(tracking_path, combine_df)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(cache_path, index=False)
    return feats
