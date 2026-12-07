from pathlib import Path
import numpy as np
import pandas as pd


YD_TO_M = 0.9144
LB_TO_KG = 0.45359237
DT_SEC = 0.1


def extract_tracking_features(tracking_path: Path, combine_df: pd.DataFrame) -> pd.DataFrame:
    use_cols = [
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
    tr = pd.read_csv(tracking_path, usecols=use_cols)
    tr = tr[tr["entity_type"] == "PLAYER"].copy()
    tr["ts"] = pd.to_datetime(tr["time"])
    tr = tr.sort_values(["nfl_id", "event_id", "ts"], kind="mergesort").reset_index(drop=True)

    tr["s_mps"] = tr["s"] * YD_TO_M
    tr["a_mps2"] = tr["a"] * YD_TO_M

    event_keys = tr["event_id"]
    same_event = event_keys.eq(event_keys.shift(1))

    ds = tr["s_mps"] - tr["s_mps"].shift(1)
    tr["a_long_mps2"] = np.where(same_event, ds / DT_SEC, 0.0)
    tr["decel_mps2"] = np.where(tr["a_long_mps2"] < 0.0, -tr["a_long_mps2"], 0.0)

    raw_dtheta = np.abs(tr["dir"] - tr["dir"].shift(1))
    dtheta = np.minimum(raw_dtheta, 360.0 - raw_dtheta)
    tr["dtheta_deg"] = np.where(same_event, dtheta, 0.0)
    tr["omega_rad_s"] = np.deg2rad(tr["dtheta_deg"]) / DT_SEC

    is_cut = (tr["dtheta_deg"] >= 8.0) & (tr["s_mps"] >= 1.0)
    tr["cut_decel_mps2"] = np.where(is_cut, tr["decel_mps2"], 0.0)
    tr["centripetal_acc_mps2"] = np.where(is_cut, tr["s_mps"] * tr["omega_rad_s"], 0.0)

    tr["frame_idx"] = tr.groupby("event_id", sort=False).cumcount()
    first_1s = tr[tr["frame_idx"] < 10]

    event_first_1s = first_1s.groupby(["nfl_id", "event_id", "drill_type"], sort=False).agg(
        ev_acc_1s_mean=("a_mps2", "mean"),
        ev_acc_1s_max=("a_mps2", "max"),
        ev_speed_1s_end=("s_mps", "max"),
    ).reset_index()

    burst_overall = event_first_1s.groupby("nfl_id", sort=False).agg(
        explosive_acc_1s_max=("ev_acc_1s_max", "max"),
        explosive_acc_1s_mean=("ev_acc_1s_mean", "max"),
        speed_after_1s_max=("ev_speed_1s_end", "max"),
    )

    forty_first = event_first_1s[event_first_1s["drill_type"] == "FORTY_YARD_DASH"]
    burst_forty = forty_first.groupby("nfl_id", sort=False).agg(
        forty_explosive_acc_1s=("ev_acc_1s_mean", "max"),
    )

    cut_only = tr[is_cut & (tr["decel_mps2"] > 0.0)]
    cut_stats = cut_only.groupby("nfl_id", sort=False).agg(
        cut_decel_mean_mps2=("decel_mps2", "mean"),
        cut_frame_count=("decel_mps2", "size"),
    )

    player_agg = tr.groupby("nfl_id", sort=False).agg(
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

    feats = (
        player_agg.join(burst_overall, how="left")
        .join(burst_forty, how="left")
        .join(cut_stats, how="left")
        .reset_index()
    )
    feats["forty_explosive_acc_1s"] = feats["forty_explosive_acc_1s"].fillna(
        feats["explosive_acc_1s_mean"]
    )
    feats["cut_decel_mean_mps2"] = feats["cut_decel_mean_mps2"].fillna(0.0)
    feats["cut_frame_count"] = feats["cut_frame_count"].fillna(0.0)

    mass_map = combine_df[["nfl_id", "combine_weight"]].drop_duplicates("nfl_id").copy()
    mass_map["mass_kg"] = mass_map["combine_weight"] * LB_TO_KG
    feats = feats.merge(mass_map[["nfl_id", "mass_kg"]], on="nfl_id", how="left")

    feats["kinetic_energy_max_j"] = 0.5 * feats["mass_kg"] * (feats["v_max_mps"] ** 2)
    feats["kinetic_energy_p95_j"] = 0.5 * feats["mass_kg"] * (feats["v_p95_mps"] ** 2)
    feats["braking_force_cut_n"] = feats["mass_kg"] * feats["cut_decel_max_mps2"]
    feats["braking_force_total_n"] = feats["mass_kg"] * feats["decel_max_mps2"]
    feats["explosive_force_1s_n"] = feats["mass_kg"] * feats["explosive_acc_1s_max"]
    feats["peak_power_w"] = feats["mass_kg"] * feats["a_max_mps2"] * feats["v_p95_mps"]
    feats["momentum_max_kg_mps"] = feats["mass_kg"] * feats["v_max_mps"]

    return feats.drop(columns=["mass_kg"])


def get_or_extract_tracking_features(
    tracking_path: Path,
    combine_df: pd.DataFrame,
    cache_path: Path,
    force_recompute: bool = False,
) -> pd.DataFrame:
    if cache_path.exists() and not force_recompute:
        return pd.read_csv(cache_path)
    feats = extract_tracking_features(tracking_path, combine_df)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(cache_path, index=False)
    return feats
