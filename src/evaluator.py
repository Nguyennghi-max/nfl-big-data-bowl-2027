from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data_pipeline import (
    ENGINEERED_ZSCORE_COLS,
    NGS_SCORE_COLS,
    TARGET_STARTS_PER_SEASON_THRESHOLD,
    TIMED_DRILL_COLS,
    compute_position_zscore_frame,
)
from src.tracking_extractor import DT_SEC, YD_TO_M


PALETTE_PRIMARY = "#1D4ED8"
PALETTE_ACCENT = "#D97706"
PALETTE_RESERVE = "#64748B"
PALETTE_STARTER = "#059669"
PALETTE_DANGER = "#DC2626"
POS_COLORS = {
    "DB": "#2563EB",
    "WR": "#0EA5E9",
    "TE": "#10B981",
    "DL": "#F59E0B",
    "OL": "#EF4444",
}


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def plot_data_overview_and_cohort(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    counts = df["is_starter"].value_counts().sort_index()
    thr_label = f"{TARGET_STARTS_PER_SEASON_THRESHOLD:.0f}"
    labels = [
        f"Reserve (0)\n< {thr_label} Starts/Season",
        f"Starter (1)\n>= {thr_label} Starts/Season",
    ]
    colors = [PALETTE_RESERVE, PALETTE_STARTER]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55, edgecolor="#1E293B")
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 8,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[0].set_ylim(0, counts.max() * 1.2)
    axes[0].set_ylabel("Number of Players")
    axes[0].set_title(f"A. Target Class Balance (N = {len(df)})")

    raw_flag = (df["career_games_started"] >= 10).astype(int)
    yr_df = df[["draft_year", "is_starter"]].copy()
    yr_df["raw_ge10"] = raw_flag
    yr_stats = (
        yr_df.groupby("draft_year")
        .agg(
            count=("is_starter", "count"),
            raw_rate=("raw_ge10", "mean"),
            norm_rate=("is_starter", "mean"),
        )
        .reset_index()
    )
    x_yr = np.arange(len(yr_stats))
    w_yr = 0.36
    bars_raw = axes[1].bar(
        x_yr - w_yr / 2,
        yr_stats["raw_rate"] * 100.0,
        color="#94A3B8",
        width=w_yr,
        edgecolor="#1E293B",
        label="Raw: Total Starts >= 10",
    )
    bars_norm = axes[1].bar(
        x_yr + w_yr / 2,
        yr_stats["norm_rate"] * 100.0,
        color=PALETTE_PRIMARY,
        width=w_yr,
        edgecolor="#1E293B",
        label=f"Normalized: Starts/Season >= {thr_label}",
    )
    for bar in bars_raw:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.9,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
            fontweight="bold",
        )
    for bar in bars_norm:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.9,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=PALETTE_PRIMARY,
            fontweight="bold",
        )
    axes[1].set_xticks(x_yr)
    axes[1].set_xticklabels(
        [f"{int(r.draft_year)}\n(n={int(r.count)})" for r in yr_stats.itertuples()]
    )
    axes[1].set_ylim(0, 52)
    axes[1].set_ylabel("Starter Rate (%)")
    axes[1].set_xlabel("Draft Year Cohort")
    axes[1].set_title("B. Cohort Bias Removal via Starts/Season")
    axes[1].legend(loc="upper right", fontsize=8)

    pos_stats = (
        df.groupby("combine_position")["is_starter"]
        .agg(["count", "sum", "mean"])
        .sort_values("mean", ascending=True)
        .reset_index()
    )
    y_pos = np.arange(len(pos_stats))
    bar_colors = [POS_COLORS.get(p, PALETTE_PRIMARY) for p in pos_stats["combine_position"]]
    bars_pos = axes[2].barh(
        y_pos,
        pos_stats["mean"] * 100.0,
        color=bar_colors,
        height=0.6,
        edgecolor="#1E293B",
    )
    for bar, row in zip(bars_pos, pos_stats.itertuples()):
        axes[2].text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{row.mean * 100:.1f}% ({row.sum}/{row.count})",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(pos_stats["combine_position"])
    axes[2].set_xlim(0, 55)
    axes[2].set_xlabel("Starter Rate (%)")
    axes[2].set_title("C. Starter Rate by Combine Position")

    fig.suptitle(
        "Exploratory Analysis: Target Imbalance, Draft Cohort Effect & Positional Heterogeneity",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig1_data_overview_cohort.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cleaning_and_missingness(
    df: pd.DataFrame,
    tracking_path: Path,
    out_dir: Path,
) -> Path:
    tr = pd.read_csv(tracking_path, usecols=["entity_type", "s", "a"])
    player_s = tr.loc[tr["entity_type"] == "PLAYER", "s"].to_numpy() * YD_TO_M
    ball_s = tr.loc[tr["entity_type"] == "BALL", "s"].to_numpy() * YD_TO_M

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    bins = np.linspace(0, 25, 45)
    axes[0].hist(
        player_s,
        bins=bins,
        density=True,
        alpha=0.75,
        color=PALETTE_PRIMARY,
        label=f"PLAYER (n={len(player_s):,}, max={player_s.max():.1f} m/s)",
    )
    axes[0].hist(
        ball_s,
        bins=bins,
        density=True,
        alpha=0.55,
        color=PALETTE_DANGER,
        label=f"BALL Noise (n={len(ball_s):,}, max={ball_s.max():.1f} m/s)",
    )
    axes[0].axvline(
        player_s.max(),
        color="#1E293B",
        linestyle="--",
        linewidth=1.4,
        label="Human Max Speed Cutoff (~10.8 m/s)",
    )
    axes[0].set_xlabel("Instantaneous Speed (m/s)")
    axes[0].set_ylabel("Probability Density")
    axes[0].set_title("A. Data Cleaning: Filtering BALL Entities from 10Hz Tracking")
    axes[0].legend(loc="upper right")

    pos_order = ["DB", "WR", "TE", "DL", "OL"]
    miss_matrix = (
        df.groupby("combine_position")[TIMED_DRILL_COLS]
        .apply(lambda g: g.isna().mean() * 100.0)
        .reindex(pos_order)
    )
    im = axes[1].imshow(miss_matrix.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=80)
    axes[1].grid(False)
    axes[1].set_xticks(np.arange(len(TIMED_DRILL_COLS)))
    axes[1].set_xticklabels(TIMED_DRILL_COLS, rotation=30, ha="right")
    axes[1].set_yticks(np.arange(len(pos_order)))
    axes[1].set_yticklabels(pos_order)
    for i in range(miss_matrix.shape[0]):
        for j in range(miss_matrix.shape[1]):
            val = miss_matrix.values[i, j]
            txt_color = "white" if val > 48 else "#0F172A"
            axes[1].text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Missing Rate (%)")
    axes[1].set_title("B. Structural Missingness (%) Across Combine Drills by Position")

    fig.suptitle(
        "Data Quality & Preprocessing Diagnostics: Entity Filtering & Positional Missingness",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig2_data_cleaning_missingness.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_tracking_physics_signals(tracking_path: Path, out_dir: Path) -> Path:
    use_cols = ["nfl_id", "event_id", "entity_type", "time", "drill_type", "x", "y", "s", "a", "dir"]
    tr = pd.read_csv(tracking_path, usecols=use_cols)
    tr = tr[tr["entity_type"] == "PLAYER"].copy()

    forty_ev = tr.loc[tr["drill_type"] == "FORTY_YARD_DASH", "event_id"].iloc[0]
    ev_forty = tr[tr["event_id"] == forty_ev].sort_values("time").reset_index(drop=True)
    t_forty = np.arange(len(ev_forty)) * DT_SEC
    v_forty = ev_forty["s"].to_numpy() * YD_TO_M
    a_forty = ev_forty["a"].to_numpy() * YD_TO_M

    cone_ev = tr.loc[tr["drill_type"] == "THREE_CONE_DRILL", "event_id"].iloc[0]
    ev_cone = tr[tr["event_id"] == cone_ev].sort_values("time").reset_index(drop=True)
    t_cone = np.arange(len(ev_cone)) * DT_SEC
    v_cone = ev_cone["s"].to_numpy() * YD_TO_M
    a_long = np.concatenate([[0.0], np.diff(v_cone) / DT_SEC])
    raw_dtheta = np.concatenate([[0.0], np.abs(np.diff(ev_cone["dir"].to_numpy()))])
    dtheta = np.minimum(raw_dtheta, 360.0 - raw_dtheta)
    cut_mask = (dtheta >= 8.0) & (v_cone >= 1.0) & (a_long < 0.0)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    axes[0].axvspan(0.0, 1.0, color="#FEF3C7", alpha=0.85, label="First 1.0s Explosive Window")
    axes[0].plot(t_forty, v_forty, color=PALETTE_PRIMARY, linewidth=2.2, label="Speed v(t) [m/s]")
    axes[0].plot(t_forty, a_forty, color=PALETTE_ACCENT, linewidth=2.0, linestyle="--", label="Accel a(t) [m/s^2]")
    peak_idx = int(np.argmax(v_forty))
    axes[0].scatter([t_forty[peak_idx]], [v_forty[peak_idx]], color=PALETTE_DANGER, s=60, zorder=5)
    axes[0].annotate(
        f"v_max = {v_forty[peak_idx]:.2f} m/s",
        xy=(t_forty[peak_idx], v_forty[peak_idx]),
        xytext=(t_forty[peak_idx] - 1.6, v_forty[peak_idx] - 1.3),
        arrowprops={"arrowstyle": "->", "color": PALETTE_DANGER},
        fontweight="bold",
        color=PALETTE_DANGER,
    )
    axes[0].set_xlabel("Time Since Start (s)")
    axes[0].set_ylabel("Magnitude (m/s or m/s^2)")
    axes[0].set_title("A. 40-Yard Dash: 1s Burst & Peak Speed")
    axes[0].legend(loc="lower right")

    axes[1].plot(t_cone, v_cone, color=PALETTE_PRIMARY, linewidth=2.0, label="Speed v(t) [m/s]")
    axes[1].plot(t_cone, a_long, color=PALETTE_STARTER, linewidth=1.8, label="Signed a_long = dv/dt [m/s^2]")
    axes[1].axhline(0.0, color="#475569", linewidth=1.0, linestyle=":")
    axes[1].fill_between(
        t_cone,
        a_long,
        0.0,
        where=(a_long < 0.0),
        color="#FCA5A5",
        alpha=0.45,
        label="Deceleration Zone (Braking)",
    )
    if np.any(cut_mask):
        axes[1].scatter(
            t_cone[cut_mask],
            a_long[cut_mask],
            color=PALETTE_DANGER,
            s=40,
            zorder=5,
            label="Cut Braking Frames (dTheta >= 8 deg)",
        )
    axes[1].set_xlabel("Time Since Start (s)")
    axes[1].set_ylabel("Speed / Signed Accel")
    axes[1].set_title("B. 3-Cone Drill: Braking Deceleration on Cuts")
    axes[1].legend(loc="lower left", fontsize=8)

    sc = axes[2].scatter(
        ev_cone["x"],
        ev_cone["y"],
        c=v_cone,
        cmap="viridis",
        s=36,
        zorder=3,
    )
    axes[2].plot(ev_cone["x"], ev_cone["y"], color="#94A3B8", linewidth=1.0, zorder=2)
    if np.any(cut_mask):
        axes[2].scatter(
            ev_cone.loc[cut_mask, "x"],
            ev_cone.loc[cut_mask, "y"],
            facecolors="none",
            edgecolors=PALETTE_DANGER,
            s=110,
            linewidths=2.0,
            zorder=4,
            label="High-Force Cut Braking",
        )
    axes[2].scatter(
        [ev_cone["x"].iloc[0]],
        [ev_cone["y"].iloc[0]],
        color=PALETTE_STARTER,
        marker="^",
        s=100,
        zorder=5,
        label="Start",
    )
    cbar = fig.colorbar(sc, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label("Speed (m/s)")
    axes[2].set_xlabel("Field X (yards)")
    axes[2].set_ylabel("Field Y (yards)")
    axes[2].set_title("C. 2D Spatial Trajectory & Direction-Change Points")
    axes[2].legend(loc="best", fontsize=8)

    fig.suptitle(
        "10Hz Tracking Signal Physics Extraction: From Raw (x, y, s, a, dir) to Biomechanical Features",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig3_tracking_10hz_physics_signal.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_position_zscore_effect(df: pd.DataFrame, out_dir: Path) -> Path:
    z_df = compute_position_zscore_frame(df, ["v_max_mps", "kinetic_energy_max_j"])
    plot_df = pd.concat([df[["combine_position", "is_starter", "v_max_mps", "kinetic_energy_max_j"]], z_df], axis=1)
    pos_order = ["OL", "DL", "TE", "WR", "DB"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    configs = [
        (0, 0, "v_max_mps", "Before Z-Score: Raw Max Speed v_max (m/s)", "v_max (m/s)"),
        (0, 1, "kinetic_energy_max_j", "Before Z-Score: Raw Max Kinetic Energy E_k (Joules)", "E_k = 0.5 * m * v^2 (J)"),
        (1, 0, "z_v_max_mps", "After Position Z-Score: Normalized v_max (Aligned to mu=0)", "Z-Score within Position"),
        (1, 1, "z_kinetic_energy_max_j", "After Position Z-Score: Normalized E_k (Aligned to mu=0)", "Z-Score within Position"),
    ]

    for row_i, col_i, col_name, title, ylabel in configs:
        ax = axes[row_i, col_i]
        positions_r = []
        positions_s = []
        data_r = []
        data_s = []
        for idx, pos in enumerate(pos_order):
            sub_r = plot_df.loc[(plot_df["combine_position"] == pos) & (plot_df["is_starter"] == 0), col_name].dropna()
            sub_s = plot_df.loc[(plot_df["combine_position"] == pos) & (plot_df["is_starter"] == 1), col_name].dropna()
            positions_r.append(idx * 2.2 - 0.35)
            positions_s.append(idx * 2.2 + 0.35)
            data_r.append(sub_r.to_numpy())
            data_s.append(sub_s.to_numpy())

        bp_r = ax.boxplot(
            data_r,
            positions=positions_r,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0F172A", "linewidth": 1.6},
        )
        bp_s = ax.boxplot(
            data_s,
            positions=positions_s,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0F172A", "linewidth": 1.6},
        )
        for box in bp_r["boxes"]:
            box.set(facecolor="#CBD5E1", edgecolor="#475569")
        for box in bp_s["boxes"]:
            box.set(facecolor="#6EE7B7", edgecolor="#065F46")
        if row_i == 1:
            ax.axhline(0.0, color=PALETTE_DANGER, linestyle="--", linewidth=1.2)
        ax.set_xticks([idx * 2.2 for idx in range(len(pos_order))])
        ax.set_xticklabels(pos_order, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(
            [bp_r["boxes"][0], bp_s["boxes"][0]],
            ["Reserve (0)", "Starter (1)"],
            loc="upper left" if col_i == 0 else "upper right",
        )

    fig.suptitle(
        "Effect of Position-Wise Z-Score Normalization: Removing Positional Confounding",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = out_dir / "fig4_position_zscore_effect.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_engineered_feature_analysis(df: pd.DataFrame, out_dir: Path) -> Path:
    z_df = compute_position_zscore_frame(df, ENGINEERED_ZSCORE_COLS + NGS_SCORE_COLS)
    y = df["is_starter"].to_numpy()

    effect_rows = []
    for col in z_df.columns:
        vals = z_df[col].to_numpy()
        g1 = vals[y == 1]
        g0 = vals[y == 0]
        pooled_sd = np.sqrt(((len(g1) - 1) * np.var(g1, ddof=1) + (len(g0) - 1) * np.var(g0, ddof=1)) / (len(vals) - 2))
        cohen_d = (np.mean(g1) - np.mean(g0)) / max(pooled_sd, 1e-6)
        effect_rows.append({"feature": col, "cohen_d": cohen_d, "abs_d": abs(cohen_d)})

    eff_df = pd.DataFrame(effect_rows).sort_values("abs_d", ascending=False).head(15)
    eff_df = eff_df.sort_values("cohen_d", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    colors = [PALETTE_STARTER if v >= 0 else PALETTE_DANGER for v in eff_df["cohen_d"]]
    axes[0].barh(eff_df["feature"], eff_df["cohen_d"], color=colors, edgecolor="#1E293B", height=0.68)
    axes[0].axvline(0.0, color="#0F172A", linewidth=1.0)
    for idx, val in enumerate(eff_df["cohen_d"]):
        offset = 0.02 if val >= 0 else -0.02
        ha = "left" if val >= 0 else "right"
        axes[0].text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(eff_df["cohen_d"].min() - 0.18, eff_df["cohen_d"].max() + 0.18)
    axes[0].set_xlabel("Standardized Effect Size (Cohen's d: Starter vs Reserve)")
    axes[0].set_title("A. Top 15 Position-Normalized Features Separating Starters")

    core_physics_z = [
        "z_v_max_mps",
        "z_explosive_acc_1s_max",
        "z_forty_explosive_acc_1s",
        "z_cut_decel_max_mps2",
        "z_braking_force_cut_n",
        "z_kinetic_energy_max_j",
        "z_peak_power_w",
        "z_ngs_athleticism_score",
        "z_ngs_final_score",
    ]
    corr = z_df[core_physics_z].corr()
    short_labels = [c.replace("z_", "") for c in core_physics_z]
    im = axes[1].imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[1].grid(False)
    axes[1].set_xticks(np.arange(len(short_labels)))
    axes[1].set_xticklabels(short_labels, rotation=38, ha="right", fontsize=8.5)
    axes[1].set_yticks(np.arange(len(short_labels)))
    axes[1].set_yticklabels(short_labels, fontsize=8.5)
    for i in range(len(short_labels)):
        for j in range(len(short_labels)):
            v = corr.values[i, j]
            txt_c = "white" if abs(v) > 0.55 else "#0F172A"
            axes[1].text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_c, fontsize=8)
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)")
    axes[1].set_title("B. Correlation Matrix of Engineered Physics & NGS Z-Scores")

    fig.suptitle(
        "Feature Signal & Redundancy Analysis: Discriminative Power of Engineered Physics Features",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig5_engineered_features_analysis.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pipeline_architecture(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(16, 7.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h / 2 - 0.22, body, ha="center", va="center", fontsize=8.2, color="#1E293B")

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.55", "color": "#334155", "lw": 1.8},
        )

    draw_box(0.3, 5.1, 2.7, 1.5, "1. Raw Tabular CSVs", "players.csv (510)\ncombine_results.csv (510)\ncareer_successes.csv (510)", "#EFF6FF", "#2563EB")
    draw_box(0.3, 1.0, 2.7, 2.2, "1B. 10Hz Tracking CSV", "combine_tracking.csv\n463,189 rows (83.8 MB)\nFilter entity == PLAYER\n(Remove 32,095 BALL rows)", "#FEF3C7", "#D97706")

    draw_box(3.7, 1.0, 3.0, 2.2, "2. Physics Feature Engine", "Convert yd/s, lb -> SI\nv_max, 1s Burst Accel\nSigned Decel + Cut dTheta\nF_brake, E_k = 0.5*m*v^2", "#FFFBEB", "#B45309")
    draw_box(3.7, 5.1, 3.0, 1.5, "2B. Leakage Guard", "Target: starts/season >= 6\nDrop career_* & draft_*\nAdd Age, BMI, Ratios,\nDrill Missingness Flags", "#FEF2F2", "#DC2626")

    draw_box(7.3, 3.0, 2.5, 2.2, "3. Stratified Split", "Merged Player Matrix\nN = 510 Players\n80% Train / 20% Test\nStratify by Position x Target", "#F0FDF4", "#059669")

    draw_box(10.3, 4.4, 2.2, 2.0, "4A. Baseline Path", "Raw Combine Only\nGlobal Median Impute\nStandardScaler\nOneHot(Position) [21]", "#F1F5F9", "#475569")
    draw_box(10.3, 1.2, 2.2, 2.4, "4B. Engineered Path", "PositionZScore (34 Phys)\nStandardScaler (NGS/Ctx)\nL1 SelectFromModel\n50 -> <=18 Features", "#ECFDF5", "#047857")

    draw_box(13.5, 4.4, 2.2, 2.0, "5A. Basic (Syllabus)", "Decision Tree (Ent/Gini)\nGaussian Naive Bayes\nSVM (RBF + Platt)", "#EEF2FF", "#4338CA")
    draw_box(13.5, 1.2, 2.2, 2.4, "5B. Extended Models", "Logistic Regression\n(ElasticNet / L1)\nRandom Forest (200)", "#FAF5FF", "#7E22CE")

    draw_arrow(3.0, 2.1, 3.7, 2.1)
    draw_arrow(3.0, 5.85, 3.7, 5.85)
    draw_arrow(6.7, 5.6, 7.3, 4.6)
    draw_arrow(6.7, 2.4, 7.3, 3.6)
    draw_arrow(9.8, 4.5, 10.3, 5.3)
    draw_arrow(9.8, 3.6, 10.3, 2.5)
    draw_arrow(12.55, 5.5, 13.45, 5.5)
    draw_arrow(12.55, 5.0, 13.45, 2.8)
    draw_arrow(12.55, 2.8, 13.45, 5.0)
    draw_arrow(12.55, 2.3, 13.45, 2.3)

    ax.text(
        8.0,
        6.9,
        "End-to-End Machine Learning System Architecture: NFL Starter Potential Prediction",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        8.0,
        0.35,
        "Zero Data Leakage Guarantee: Position medians, means, and stds are fit strictly inside X_train pipelines.",
        ha="center",
        va="center",
        fontsize=9.5,
        style="italic",
        color="#475569",
    )

    out_path = out_dir / "fig6_ml_pipeline_architecture.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def select_best_model_row(summary_df: pd.DataFrame) -> pd.Series:
    return summary_df.sort_values(
        by=["Val_AUC", "Val_F1"],
        ascending=[False, False],
    ).iloc[0]


def compute_baseline_vs_engineered_delta(summary_df: pd.DataFrame) -> pd.DataFrame:
    base = summary_df[summary_df["feature_set"] == "baseline"].set_index("model")
    eng = summary_df[summary_df["feature_set"] == "engineered"].set_index("model")
    rows = []
    for model_name in base.index:
        if model_name not in eng.index:
            continue
        row = {
            "model": model_name,
            "Base_Val_AUC": base.loc[model_name, "Val_AUC"],
            "Eng_Val_AUC": eng.loc[model_name, "Val_AUC"],
            "Delta_Val_AUC": round(eng.loc[model_name, "Val_AUC"] - base.loc[model_name, "Val_AUC"], 4),
        }
        if "Test_AUC" in summary_df.columns:
            row.update(
                {
                    "Base_Test_AUC": base.loc[model_name, "Test_AUC"],
                    "Eng_Test_AUC": eng.loc[model_name, "Test_AUC"],
                    "Delta_Test_AUC": round(eng.loc[model_name, "Test_AUC"] - base.loc[model_name, "Test_AUC"], 4),
                    "Base_Test_F1": base.loc[model_name, "Test_F1"],
                    "Eng_Test_F1": eng.loc[model_name, "Test_F1"],
                    "Delta_Test_F1": round(eng.loc[model_name, "Test_F1"] - base.loc[model_name, "Test_F1"], 4),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compute_position_breakdown(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    eval_df = pd.DataFrame(
        {
            "combine_position": X_test["combine_position"].to_numpy(),
            "y_true": y_test.to_numpy(),
            "y_prob": y_prob,
            "y_pred": y_pred,
        }
    )
    rows = []
    for pos, grp in eval_df.groupby("combine_position"):
        auc_val = (
            round(float(roc_auc_score(grp["y_true"], grp["y_prob"])), 4)
            if grp["y_true"].nunique() == 2
            else np.nan
        )
        rows.append(
            {
                "position": pos,
                "n_test": int(len(grp)),
                "n_starters": int(grp["y_true"].sum()),
                "Test_AUC": auc_val,
                "Test_Rec": round(float(recall_score(grp["y_true"], grp["y_pred"], zero_division=0)), 4),
                "Test_Acc": round(float(accuracy_score(grp["y_true"], grp["y_pred"])), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("position").reset_index(drop=True)


def extract_model_coefficients(best_pipe) -> pd.DataFrame:
    clf = best_pipe.named_steps["classifier"]
    if not hasattr(clf, "coef_"):
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient", "direction"])

    prep = best_pipe.named_steps["preprocessor"]
    names = np.asarray(prep.get_feature_names_out(), dtype=object)
    if "selector" in best_pipe.named_steps:
        mask = best_pipe.named_steps["selector"].get_support()
        names = names[mask]

    coefs = np.asarray(clf.coef_).ravel()
    rows = []
    for feat, w in zip(names, coefs):
        if abs(float(w)) > 1e-6:
            clean_name = (
                str(feat)
                .replace("pos_z__", "")
                .replace("context__", "")
                .replace("raw_num__", "")
                .replace("pos_cat__", "")
            )
            rows.append(
                {
                    "feature": clean_name,
                    "coefficient": round(float(w), 4),
                    "abs_coefficient": round(abs(float(w)), 4),
                    "direction": "Positive (+)" if w > 0 else "Negative (-)",
                }
            )
    return pd.DataFrame(rows).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def compute_error_analysis(
    df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    meta_cols = [
        "nfl_id",
        "display_name",
        "combine_position",
        "draft_year",
        "career_games_started",
        "starts_per_season",
        "ngs_final_score",
    ]
    available_cols = [c for c in meta_cols if c in df.columns]
    err_df = df.loc[X_test.index, available_cols].copy()
    err_df["y_true"] = y_test.to_numpy()
    err_df["y_prob"] = np.round(y_prob, 4)
    err_df["y_pred"] = y_pred
    if "starts_per_season" in err_df.columns:
        err_df["starts_per_season"] = err_df["starts_per_season"].round(2)

    outcomes = np.where(
        (err_df["y_true"] == 1) & (err_df["y_pred"] == 1),
        "TP",
        np.where(
            (err_df["y_true"] == 0) & (err_df["y_pred"] == 0),
            "TN",
            np.where((err_df["y_true"] == 1) & (err_df["y_pred"] == 0), "FN", "FP"),
        ),
    )
    err_df["outcome"] = outcomes
    err_df["error_margin"] = np.round(np.abs(err_df["y_true"] - err_df["y_prob"]), 4)
    return (
        err_df[err_df["outcome"].isin(["FN", "FP"])]
        .sort_values(["outcome", "error_margin"], ascending=[True, False])
        .reset_index(drop=True)
    )


def export_evaluation_artifacts(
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

    best_row = select_best_model_row(summary_df)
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

    coef_df = extract_model_coefficients(best_pipe)
    coef_path = report_dir / "feature_coefficients.csv"
    coef_df.to_csv(coef_path, index=False)

    err_df = (
        compute_error_analysis(df, X_test, y_test, best_prob, best_pred)
        if df is not None
        else pd.DataFrame()
    )
    err_path = report_dir / "error_analysis.csv"
    err_df.to_csv(err_path, index=False)

    delta_df = compute_baseline_vs_engineered_delta(summary_df)
    pos_df = compute_position_breakdown(X_test, y_test, best_prob, best_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, best_pred, labels=[0, 1]).ravel()

    display_cols = [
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
    md_lines = [
        "# Model Evaluation Report",
        "",
        "## 1. Cross-Validation and Held-Out Test Summary",
        "",
        "```text",
        summary_df[display_cols].to_string(index=False),
        "```",
        "",
        "## 2. Best Model Selected Strictly by Validation ROC-AUC",
        "",
        f"- Target Definition: `starts_per_season = career_games_started / (2026 - draft_year) >= {TARGET_STARTS_PER_SEASON_THRESHOLD:.1f}`",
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
        md_lines.extend(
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
        md_lines.extend(
            [
                "## 5. Best Model Non-Zero Coefficients (Interpretability)",
                "",
                "```text",
                coef_df.to_string(index=False),
                "```",
                "",
            ]
        )

    md_lines.extend(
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
        md_lines.extend(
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
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "summary_csv": csv_path,
        "predictions_csv": pred_path,
        "coefficients_csv": coef_path,
        "error_analysis_csv": err_path,
        "report_md": md_path,
    }


def plot_model_performance_comparison(summary_df: pd.DataFrame, out_dir: Path) -> Path:
    models = ["decision_tree", "gaussian_nb", "svm_rbf", "logistic_regression", "random_forest"]
    short_names = ["DecTree", "GaussNB", "SVM-RBF", "LogReg", "RandForest"]
    base = summary_df[summary_df["feature_set"] == "baseline"].set_index("model").reindex(models)
    eng = summary_df[summary_df["feature_set"] == "engineered"].set_index("model").reindex(models)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    x = np.arange(len(models))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, base["Val_AUC"], width=w, color=PALETTE_RESERVE, edgecolor="#1E293B", label="Baseline Val AUC")
    b2 = axes[0].bar(x + w / 2, eng["Val_AUC"], width=w, color=PALETTE_PRIMARY, edgecolor="#1E293B", label="Engineered Val AUC")
    axes[0].errorbar(x - w / 2, base["Val_AUC"], yerr=base["Val_AUC_std"], fmt="none", ecolor="#0F172A", capsize=3, lw=1.1)
    axes[0].errorbar(x + w / 2, eng["Val_AUC"], yerr=eng["Val_AUC_std"], fmt="none", ecolor="#0F172A", capsize=3, lw=1.1)
    for bar, std_val in zip(b1, base["Val_AUC_std"]):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + std_val + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar, std_val in zip(b2, eng["Val_AUC_std"]):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + std_val + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].set_ylim(0.55, 0.98)
    axes[0].set_ylabel("5-Fold Stratified CV ROC-AUC")
    axes[0].set_title("A. Validation ROC-AUC (+/- 1 SD)")
    axes[0].legend(loc="lower right")

    b3 = axes[1].bar(x - w / 2, base["Test_AUC"], width=w, color="#94A3B8", edgecolor="#1E293B", label="Baseline Test AUC")
    b4 = axes[1].bar(x + w / 2, eng["Test_AUC"], width=w, color=PALETTE_STARTER, edgecolor="#1E293B", label="Engineered Test AUC")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names)
    axes[1].set_ylim(0.55, 0.98)
    axes[1].set_ylabel("Held-Out Test ROC-AUC")
    axes[1].set_title("B. Held-Out Test ROC-AUC (N = 102)")
    axes[1].legend(loc="lower right")

    short_map = {
        "decision_tree": "DecTree",
        "gaussian_nb": "GaussNB",
        "svm_rbf": "SVM-RBF",
        "logistic_regression": "LogReg",
        "random_forest": "RandForest",
    }
    labels_all = [
        f"{'Eng' if r.feature_set == 'engineered' else 'Base'} {short_map.get(r.model, r.model)}"
        for r in summary_df.itertuples()
    ]
    y_pos = np.arange(len(summary_df))
    axes[2].plot(summary_df["Train_AUC"], y_pos, "o-", color=PALETTE_DANGER, label="Train AUC", lw=1.6)
    axes[2].plot(summary_df["Val_AUC"], y_pos, "s-", color=PALETTE_PRIMARY, label="Val AUC (5-Fold)", lw=1.6)
    axes[2].plot(summary_df["Test_AUC"], y_pos, "^-", color=PALETTE_STARTER, label="Test AUC", lw=1.6)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(labels_all, fontsize=8.5)
    axes[2].set_xlim(0.70, 1.02)
    axes[2].set_xlabel("ROC-AUC Score")
    axes[2].set_title("C. Generalization Audit: Train vs Val vs Test")
    axes[2].legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Model Benchmark Comparison: Validation Stability, Held-Out Generalization & Overfitting Control",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig7_model_performance_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_and_pr_curves(
    summary_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_dir: Path,
) -> Path:
    model_colors = {
        "decision_tree": "#D97706",
        "gaussian_nb": "#DC2626",
        "svm_rbf": "#7C3AED",
        "logistic_regression": "#1D4ED8",
        "random_forest": "#059669",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    pos_rate = float(y_test.mean())

    for row in summary_df.itertuples():
        pipe = joblib.load(row.artifact_path)
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        color = model_colors.get(row.model, PALETTE_PRIMARY)
        ls = "-" if row.feature_set == "engineered" else "--"
        lw = 2.2 if row.feature_set == "engineered" else 1.5
        tag = f"{row.feature_set[:3].upper()} {row.model}"

        axes[0].plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{tag} (AUC={auc_val:.3f})")
        axes[1].plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{tag} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], color="#64748B", linestyle=":", linewidth=1.3, label="Random (AUC=0.500)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("A. Held-Out Test ROC Curves (Solid=Engineered, Dashed=Baseline)")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].axhline(pos_rate, color="#64748B", linestyle=":", linewidth=1.3, label=f"No-Skill Prevalence ({pos_rate:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("B. Held-Out Test Precision-Recall Curves")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Held-Out Test Discrimination Curves Across All {len(summary_df)} Model Pipelines",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig8_roc_pr_curves.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_best_model_diagnostics(
    summary_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_dir: Path,
) -> Path:
    best_row = select_best_model_row(summary_df)
    best_pipe = joblib.load(best_row["artifact_path"])
    y_prob = best_pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= float(best_row["Threshold"])).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance": perm.importances_mean,
                "std": perm.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .head(10)
        .sort_values("importance", ascending=True)
    )

    pos_df = compute_position_breakdown(X_test, y_test, y_prob, y_pred)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].grid(False)
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Pred Reserve (0)", "Pred Starter (1)"])
    axes[0].set_yticklabels(["True Reserve (0)", "True Starter (1)"])
    for i in range(2):
        for j in range(2):
            txt_color = "white" if cm[i, j] > cm.max() * 0.55 else "#0F172A"
            axes[0].text(
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=11,
                fontweight="bold",
            )
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title(
        f"A. Confusion Matrix (thr={best_row['Threshold']:.2f})\n"
        f"F1={best_row['Test_F1']:.3f} | Prec={best_row['Test_Prec']:.3f} | Rec={best_row['Test_Rec']:.3f}"
    )

    bar_colors = [PALETTE_STARTER if v >= 0 else PALETTE_DANGER for v in perm_df["importance"]]
    axes[1].barh(
        perm_df["feature"],
        perm_df["importance"],
        xerr=perm_df["std"],
        color=bar_colors,
        edgecolor="#1E293B",
        capsize=2.5,
        height=0.65,
    )
    axes[1].axvline(0.0, color="#0F172A", linewidth=1.0)
    axes[1].set_xlabel("Mean ROC-AUC Drop When Permuted")
    axes[1].set_title("B. Top 10 Test Permutation Feature Importance")

    xp = np.arange(len(pos_df))
    w = 0.27
    axes[2].bar(xp - w, pos_df["Test_AUC"].fillna(0.0), width=w, color=PALETTE_PRIMARY, edgecolor="#1E293B", label="Test AUC")
    axes[2].bar(xp, pos_df["Test_Rec"], width=w, color=PALETTE_STARTER, edgecolor="#1E293B", label="Test Recall")
    axes[2].bar(xp + w, pos_df["Test_Acc"], width=w, color=PALETTE_ACCENT, edgecolor="#1E293B", label="Test Acc")
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels([f"{r.position}\n(n={r.n_test})" for r in pos_df.itertuples()])
    axes[2].set_ylim(0.0, 1.16)
    axes[2].set_ylabel("Score")
    axes[2].set_title("C. Per-Position Held-Out Test Performance")
    axes[2].legend(loc="upper center", ncol=3, fontsize=8.5)

    fig.suptitle(
        f"Best Model Error & Interpretability Diagnostics: {best_row['feature_set']} / {best_row['model']} (Test AUC={best_row['Test_AUC']:.4f})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig9_best_model_diagnostics.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_analysis_figures(
    df: pd.DataFrame,
    tracking_path: Path,
    fig_dir: Path,
    summary_df: pd.DataFrame | None = None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    setup_plot_style()
    paths = [
        plot_data_overview_and_cohort(df, fig_dir),
        plot_cleaning_and_missingness(df, tracking_path, fig_dir),
        plot_tracking_physics_signals(tracking_path, fig_dir),
        plot_position_zscore_effect(df, fig_dir),
        plot_engineered_feature_analysis(df, fig_dir),
        plot_pipeline_architecture(fig_dir),
    ]
    if summary_df is not None and X_test is not None and y_test is not None:
        paths.extend(
            [
                plot_model_performance_comparison(summary_df, fig_dir),
                plot_roc_and_pr_curves(summary_df, X_test, y_test, fig_dir),
                plot_best_model_diagnostics(summary_df, X_test, y_test, fig_dir),
            ]
        )
    return paths
