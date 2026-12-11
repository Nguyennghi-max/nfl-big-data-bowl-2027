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
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data_pipeline import (
    COT_BAI_THI_THE_LUC,
    COT_CHUAN_HOA_ZSCORE_VI_TRI,
    COT_DIEM_NGS,
    NGUONG_TRAN_DA_CHINH_MOI_MUA,
    tinh_bang_zscore_theo_vi_tri,
)
from src.evaluator import chon_mo_hinh_tot_nhat, phan_tich_theo_vi_tri
from src.tracking_extractor import DT_SEC, YD_TO_M


MAU_CHINH = "#1D4ED8"
MAU_NHAN = "#D97706"
MAU_DU_BI = "#64748B"
MAU_TRU_COT = "#059669"
MAU_CANH_BAO = "#DC2626"
MAU_VI_TRI = {
    "DB": "#2563EB",
    "WR": "#0EA5E9",
    "TE": "#10B981",
    "DL": "#F59E0B",
    "OL": "#EF4444",
}


def thiet_lap_phong_cach_bieu_do() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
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


def ve_hinh1_tong_quan_va_chuan_hoa_khoa(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    dem_nhan = df["is_starter"].value_counts().sort_index()
    moc_nguong = f"{NGUONG_TRAN_DA_CHINH_MOI_MUA:.0f}"
    nhan_truc = [
        f"Dự bị (0)\n< {moc_nguong} trận đá chính/mùa",
        f"Trụ cột (1)\n>= {moc_nguong} trận đá chính/mùa",
    ]
    bars = axes[0].bar(nhan_truc, dem_nhan.values, color=[MAU_DU_BI, MAU_TRU_COT], width=0.55, edgecolor="#1E293B")
    for bar, val in zip(bars, dem_nhan.values):
        pct = 100.0 * val / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 8,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[0].set_ylim(0, dem_nhan.max() * 1.22)
    axes[0].set_ylabel("Số lượng cầu thủ")
    axes[0].set_title(f"A. Phân bố nhãn mục tiêu (N = {len(df)})")

    yr_df = df[["draft_year", "is_starter"]].copy()
    yr_df["raw_ge10"] = (df["career_games_started"] >= 10).astype(int)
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
        label="Gốc: Tổng đá chính >= 10",
    )
    bars_norm = axes[1].bar(
        x_yr + w_yr / 2,
        yr_stats["norm_rate"] * 100.0,
        color=MAU_CHINH,
        width=w_yr,
        edgecolor="#1E293B",
        label=f"Chuẩn hóa: >= {moc_nguong} trận/mùa",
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
            color=MAU_CHINH,
            fontweight="bold",
        )
    axes[1].set_xticks(x_yr)
    axes[1].set_xticklabels([f"{int(r.draft_year)}\n(n={int(r.count)})" for r in yr_stats.itertuples()])
    axes[1].set_ylim(0, 52)
    axes[1].set_ylabel("Tỷ lệ Trụ cột (%)")
    axes[1].set_xlabel("Khóa tuyển quân (Draft Year)")
    axes[1].set_title("B. Khử thiên lệch khóa bằng số trận/mùa")
    axes[1].legend(loc="upper right", fontsize=8)

    pos_stats = (
        df.groupby("combine_position")["is_starter"]
        .agg(["count", "sum", "mean"])
        .sort_values("mean", ascending=True)
        .reset_index()
    )
    y_pos = np.arange(len(pos_stats))
    bar_colors = [MAU_VI_TRI.get(p, MAU_CHINH) for p in pos_stats["combine_position"]]
    bars_pos = axes[2].barh(y_pos, pos_stats["mean"] * 100.0, color=bar_colors, height=0.6, edgecolor="#1E293B")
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
    axes[2].set_xlim(0, 56)
    axes[2].set_xlabel("Tỷ lệ Trụ cột (%)")
    axes[2].set_title("C. Tỷ lệ Trụ cột theo từng vị trí thi đấu")

    fig.suptitle(
        "Phân tích khám phá: Mất cân bằng lớp, Khử thiên lệch khóa Draft & Khác biệt vị trí",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig1_data_overview_cohort.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh2_lam_sach_va_du_lieu_thieu(
    df: pd.DataFrame,
    tracking_path: Path,
    out_dir: Path,
) -> Path:
    tr = pd.read_csv(tracking_path, usecols=["entity_type", "s", "a"])
    player_s = tr.loc[tr["entity_type"] == "PLAYER", "s"].to_numpy() * YD_TO_M
    ball_s = tr.loc[tr["entity_type"] == "BALL", "s"].to_numpy() * YD_TO_M

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    bins = np.linspace(0, 25, 45)
    axes[0].hist(
        player_s,
        bins=bins,
        density=True,
        alpha=0.75,
        color=MAU_CHINH,
        label=f"Cầu thủ PLAYER (n={len(player_s):,}, max={player_s.max():.1f} m/s)",
    )
    axes[0].hist(
        ball_s,
        bins=bins,
        density=True,
        alpha=0.55,
        color=MAU_CANH_BAO,
        label=f"Nhiễu bóng BALL (n={len(ball_s):,}, max={ball_s.max():.1f} m/s)",
    )
    axes[0].axvline(
        player_s.max(),
        color="#1E293B",
        linestyle="--",
        linewidth=1.4,
        label="Ngưỡng tốc độ tối đa con người (~10.8 m/s)",
    )
    axes[0].set_xlabel("Tốc độ tức thời (m/s)")
    axes[0].set_ylabel("Mật độ xác suất")
    axes[0].set_title("A. Làm sạch cảm biến 10Hz: Lọc bỏ thực thể bóng (BALL)")
    axes[0].legend(loc="upper right", fontsize=8.5)

    pos_order = ["DB", "WR", "TE", "DL", "OL"]
    miss_matrix = (
        df.groupby("combine_position")[COT_BAI_THI_THE_LUC]
        .apply(lambda g: g.isna().mean() * 100.0)
        .reindex(pos_order)
    )
    im = axes[1].imshow(miss_matrix.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=80)
    axes[1].grid(False)
    axes[1].set_xticks(np.arange(len(COT_BAI_THI_THE_LUC)))
    axes[1].set_xticklabels(COT_BAI_THI_THE_LUC, rotation=30, ha="right")
    axes[1].set_yticks(np.arange(len(pos_order)))
    axes[1].set_yticklabels(pos_order)
    for i in range(miss_matrix.shape[0]):
        for j in range(miss_matrix.shape[1]):
            val = miss_matrix.values[i, j]
            txt_color = "white" if val > 48 else "#0F172A"
            axes[1].text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ thiếu dữ liệu (%)")
    axes[1].set_title("B. Tỷ lệ bỏ thi / thiếu dữ liệu (%) theo bài đo & vị trí")

    fig.suptitle(
        "Chẩn đoán chất lượng dữ liệu: Lọc nhiễu cảm biến & Thiếu dữ liệu có cấu trúc (MNAR)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig2_data_cleaning_missingness.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh3_tin_hieu_vat_ly_10hz(tracking_path: Path, out_dir: Path) -> Path:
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

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.3))

    axes[0].axvspan(0.0, 1.0, color="#FEF3C7", alpha=0.85, label="Cửa sổ bứt tốc 1.0 giây đầu")
    axes[0].plot(t_forty, v_forty, color=MAU_CHINH, linewidth=2.2, label="Vận tốc v(t) [m/s]")
    axes[0].plot(t_forty, a_forty, color=MAU_NHAN, linewidth=2.0, linestyle="--", label="Gia tốc a(t) [m/s²]")
    peak_idx = int(np.argmax(v_forty))
    axes[0].scatter([t_forty[peak_idx]], [v_forty[peak_idx]], color=MAU_CANH_BAO, s=60, zorder=5)
    axes[0].annotate(
        f"v_max = {v_forty[peak_idx]:.2f} m/s",
        xy=(t_forty[peak_idx], v_forty[peak_idx]),
        xytext=(t_forty[peak_idx] - 1.7, v_forty[peak_idx] - 1.3),
        arrowprops={"arrowstyle": "->", "color": MAU_CANH_BAO},
        fontweight="bold",
        color=MAU_CANH_BAO,
    )
    axes[0].set_xlabel("Thời gian từ lúc xuất phát (giây)")
    axes[0].set_ylabel("Độ lớn (m/s hoặc m/s²)")
    axes[0].set_title("A. Chạy 40-Yard: Bứt tốc 1s đầu & Vận tốc đỉnh")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].plot(t_cone, v_cone, color=MAU_CHINH, linewidth=2.0, label="Vận tốc v(t) [m/s]")
    axes[1].plot(t_cone, a_long, color=MAU_TRU_COT, linewidth=1.8, label="Gia tốc dọc a_long = dv/dt")
    axes[1].axhline(0.0, color="#475569", linewidth=1.0, linestyle=":")
    axes[1].fill_between(
        t_cone,
        a_long,
        0.0,
        where=(a_long < 0.0),
        color="#FCA5A5",
        alpha=0.45,
        label="Vùng giảm tốc / Phanh",
    )
    if np.any(cut_mask):
        axes[1].scatter(
            t_cone[cut_mask],
            a_long[cut_mask],
            color=MAU_CANH_BAO,
            s=40,
            zorder=5,
            label="Khung phanh đổi hướng (dTheta >= 8°)",
        )
    axes[1].set_xlabel("Thời gian từ lúc xuất phát (giây)")
    axes[1].set_ylabel("Vận tốc / Gia tốc dọc")
    axes[1].set_title("B. Bài 3-Cone: Phanh giảm tốc khi đổi hướng")
    axes[1].legend(loc="lower left", fontsize=8)

    sc = axes[2].scatter(ev_cone["x"], ev_cone["y"], c=v_cone, cmap="viridis", s=36, zorder=3)
    axes[2].plot(ev_cone["x"], ev_cone["y"], color="#94A3B8", linewidth=1.0, zorder=2)
    if np.any(cut_mask):
        axes[2].scatter(
            ev_cone.loc[cut_mask, "x"],
            ev_cone.loc[cut_mask, "y"],
            facecolors="none",
            edgecolors=MAU_CANH_BAO,
            s=110,
            linewidths=2.0,
            zorder=4,
            label="Điểm phanh cắt hướng mạnh",
        )
    axes[2].scatter(
        [ev_cone["x"].iloc[0]],
        [ev_cone["y"].iloc[0]],
        color=MAU_TRU_COT,
        marker="^",
        s=100,
        zorder=5,
        label="Xuất phát",
    )
    cbar = fig.colorbar(sc, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label("Vận tốc (m/s)")
    axes[2].set_xlabel("Tọa độ X trên sân (yard)")
    axes[2].set_ylabel("Tọa độ Y trên sân (yard)")
    axes[2].set_title("C. Quỹ đạo 2D & Điểm bẻ cua đổi hướng")
    axes[2].legend(loc="best", fontsize=8)

    fig.suptitle(
        "Trích xuất đặc trưng vật lý cảm biến 10Hz: Từ tín hiệu thô (x, y, s, a, dir) sang chỉ số cơ sinh học",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig3_tracking_10hz_physics_signal.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh4_hieu_qua_chuan_hoa_zscore(df: pd.DataFrame, out_dir: Path) -> Path:
    z_df = tinh_bang_zscore_theo_vi_tri(df, ["v_max_mps", "kinetic_energy_max_j"])
    plot_df = pd.concat([df[["combine_position", "is_starter", "v_max_mps", "kinetic_energy_max_j"]], z_df], axis=1)
    pos_order = ["OL", "DL", "TE", "WR", "DB"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))

    configs = [
        (0, 0, "v_max_mps", "Trước Z-Score: Vận tốc đỉnh thô v_max (m/s)", "v_max (m/s)"),
        (0, 1, "kinetic_energy_max_j", "Trước Z-Score: Động năng cực đại thô E_k (Joule)", "E_k = 0.5 * m * v² (J)"),
        (1, 0, "z_v_max_mps", "Sau Z-Score vị trí: v_max đã căn chỉnh về μ = 0", "Z-Score nội vị trí"),
        (1, 1, "z_kinetic_energy_max_j", "Sau Z-Score vị trí: E_k đã căn chỉnh về μ = 0", "Z-Score nội vị trí"),
    ]

    for row_i, col_i, col_name, title, ylabel in configs:
        ax = axes[row_i, col_i]
        positions_r, positions_s, data_r, data_s = [], [], [], []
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
            ax.axhline(0.0, color=MAU_CANH_BAO, linestyle="--", linewidth=1.2)
        ax.set_xticks([idx * 2.2 for idx in range(len(pos_order))])
        ax.set_xticklabels(pos_order, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(
            [bp_r["boxes"][0], bp_s["boxes"][0]],
            ["Dự bị (0)", "Trụ cột (1)"],
            loc="upper left" if col_i == 0 else "upper right",
        )

    fig.suptitle(
        "Hiệu quả chuẩn hóa Z-Score theo từng vị trí: Khử nhiễu chênh lệch thể hình giữa 5 vị trí",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = out_dir / "fig4_position_zscore_effect.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh5_phan_tich_dac_trung_va_tuong_quan(df: pd.DataFrame, out_dir: Path) -> Path:
    z_df = tinh_bang_zscore_theo_vi_tri(df, COT_CHUAN_HOA_ZSCORE_VI_TRI + COT_DIEM_NGS)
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

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))

    colors = [MAU_TRU_COT if v >= 0 else MAU_CANH_BAO for v in eff_df["cohen_d"]]
    axes[0].barh(eff_df["feature"], eff_df["cohen_d"], color=colors, edgecolor="#1E293B", height=0.68)
    axes[0].axvline(0.0, color="#0F172A", linewidth=1.0)
    for idx, val in enumerate(eff_df["cohen_d"]):
        offset = 0.02 if val >= 0 else -0.02
        ha = "left" if val >= 0 else "right"
        axes[0].text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    axes[0].set_xlim(eff_df["cohen_d"].min() - 0.18, eff_df["cohen_d"].max() + 0.18)
    axes[0].set_xlabel("Độ phân tách chuẩn hóa (Cohen's d: Trụ cột vs Dự bị)")
    axes[0].set_title("A. Top 15 đặc trưng Z-Score phân tách Trụ cột mạnh nhất")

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
    cbar.set_label("Hệ số tương quan Pearson (r)")
    axes[1].set_title("B. Ma trận tương quan giữa các đặc trưng vật lý 10Hz & NGS")

    fig.suptitle(
        "Phân tích tín hiệu & Đa cộng tuyến: Sức mạnh phân tách của đặc trưng cơ sinh học",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig5_engineered_features_analysis.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh6_kien_truc_he_thong_ml(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(17.2, 7.5))
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    def ve_hop(x, y, w, h, tieu_de, noi_dung, mau_nen, mau_vien):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=mau_nen,
            edgecolor=mau_vien,
            linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.30, tieu_de, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h / 2 - 0.22, noi_dung, ha="center", va="center", fontsize=7.9, color="#1E293B")

    def ve_mui_ten(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.55", "color": "#334155", "lw": 1.8},
        )

    ve_hop(0.3, 5.1, 2.8, 1.6, "1A. Dữ liệu bảng gốc", "players.csv (510)\ncombine_results.csv (510)\ncareer_successes.csv (510)", "#EFF6FF", "#2563EB")
    ve_hop(0.3, 1.0, 2.8, 2.3, "1B. Cảm biến 10Hz", "combine_tracking.csv\n463.189 dòng (83.8 MB)\nLọc chỉ giữ PLAYER\n(Loại 32.095 dòng BALL)", "#FEF3C7", "#D97706")

    ve_hop(3.8, 1.0, 3.1, 2.3, "2A. Trích xuất vật lý 10Hz", "Đổi yard, lb -> hệ SI\nv_max, bứt tốc 1s đầu\nPhanh đổi hướng (dTheta>=8°)\nĐộng năng E_k, Lực phanh F", "#FFFBEB", "#B45309")
    ve_hop(3.8, 5.1, 3.1, 1.6, "2B. Chuẩn hóa & Chống rò rỉ", "Nhãn: đá chính/mùa >= 6.0\nChặn 13 cột tương lai\nThêm Tuổi, BMI, Tỷ lệ,\n4 cờ bỏ thi (miss_*)", "#FEF2F2", "#DC2626")

    ve_hop(7.5, 3.0, 2.5, 2.3, "3. Chia tập phân tầng", "Bảng tổng hợp (510 x 68)\n80% Train (408 mẫu)\n20% Test (102 mẫu)\nPhân tầng: Vị trí x Nhãn", "#F0FDF4", "#059669")

    ve_hop(10.6, 4.5, 2.6, 2.1, "4A. Nhánh Cơ bản", "15 cột Combine + năm\nĐiền trung vị toàn cục\nStandardScaler\nOneHot vị trí [21 cột]", "#F1F5F9", "#475569")
    ve_hop(10.6, 1.1, 2.6, 2.5, "4B. Nhánh Nâng cao", "Z-Score vị trí (34 vật lý)\nStandardScaler (NGS & Ngữ cảnh)\nLọc L1 SelectFromModel\nRút gọn 50 -> 10 cột", "#ECFDF5", "#047857")

    ve_hop(13.9, 4.5, 2.9, 2.1, "5A. Tầng Cơ bản (Giáo trình)", "Decision Tree (Entropy/Gini)\nGaussian Naïve Bayes\nSVM (RBF + Platt Scaling)", "#EEF2FF", "#4338CA")
    ve_hop(13.9, 1.1, 2.9, 2.5, "5B. Tầng Mở rộng", "Logistic Regression\n(ElasticNet / L1 — Vô địch)\nRandom Forest (200 cây)", "#FAF5FF", "#7E22CE")

    ve_mui_ten(3.15, 2.15, 3.75, 2.15)
    ve_mui_ten(3.15, 5.9, 3.75, 5.9)
    ve_mui_ten(6.95, 5.65, 7.45, 4.65)
    ve_mui_ten(6.95, 2.45, 7.45, 3.65)
    ve_mui_ten(10.05, 4.6, 10.55, 5.45)
    ve_mui_ten(10.05, 3.65, 10.55, 2.55)
    ve_mui_ten(13.25, 5.6, 13.85, 5.6)
    ve_mui_ten(13.25, 5.05, 13.85, 2.85)
    ve_mui_ten(13.25, 2.85, 13.85, 5.05)
    ve_mui_ten(13.25, 2.25, 13.85, 2.25)

    ax.text(
        8.6,
        7.18,
        "Kiến trúc Hệ thống Học máy Tổng thể: Dự đoán Tiềm năng Cầu thủ Trụ cột NFL",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        8.6,
        0.35,
        "Cam kết chống rò rỉ dữ liệu (Zero Data Leakage): Mọi thống kê Z-Score & bộ lọc L1 chỉ fit bên trong X_train của từng fold 5-Fold CV.",
        ha="center",
        va="center",
        fontsize=9.2,
        style="italic",
        color="#475569",
    )

    out_path = out_dir / "fig6_ml_pipeline_architecture.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh7_so_sanh_hieu_nang_mo_hinh(summary_df: pd.DataFrame, out_dir: Path) -> Path:
    models = ["decision_tree", "gaussian_nb", "svm_rbf", "logistic_regression", "random_forest"]
    short_names = ["DecTree", "GaussNB", "SVM-RBF", "LogReg", "RandForest"]
    base = summary_df[summary_df["feature_set"] == "baseline"].set_index("model").reindex(models)
    eng = summary_df[summary_df["feature_set"] == "engineered"].set_index("model").reindex(models)

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.5))
    x = np.arange(len(models))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, base["Val_AUC"], width=w, color=MAU_DU_BI, edgecolor="#1E293B", label="Cơ bản (Baseline)")
    b2 = axes[0].bar(x + w / 2, eng["Val_AUC"], width=w, color=MAU_CHINH, edgecolor="#1E293B", label="Nâng cao + L1 (Engineered)")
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
    axes[0].set_ylabel("ROC-AUC kiểm định chéo 5-Fold")
    axes[0].set_title("A. Điểm Validation ROC-AUC (± 1 SD)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    b3 = axes[1].bar(x - w / 2, base["Test_AUC"], width=w, color="#94A3B8", edgecolor="#1E293B", label="Cơ bản (Test AUC)")
    b4 = axes[1].bar(x + w / 2, eng["Test_AUC"], width=w, color=MAU_TRU_COT, edgecolor="#1E293B", label="Nâng cao + L1 (Test AUC)")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names)
    axes[1].set_ylim(0.55, 0.98)
    axes[1].set_ylabel("ROC-AUC tập Kiểm tra độc lập")
    axes[1].set_title("B. Điểm Held-Out Test ROC-AUC (N = 102)")
    axes[1].legend(loc="lower right", fontsize=8.5)

    short_map = {
        "decision_tree": "DecTree",
        "gaussian_nb": "GaussNB",
        "svm_rbf": "SVM-RBF",
        "logistic_regression": "LogReg",
        "random_forest": "RandForest",
    }
    labels_all = [
        f"{'Nâng cao' if r.feature_set == 'engineered' else 'Cơ bản'} {short_map.get(r.model, r.model)}"
        for r in summary_df.itertuples()
    ]
    y_pos = np.arange(len(summary_df))
    axes[2].plot(summary_df["Train_AUC"], y_pos, "o-", color=MAU_CANH_BAO, label="Train AUC", lw=1.6)
    axes[2].plot(summary_df["Val_AUC"], y_pos, "s-", color=MAU_CHINH, label="Val AUC (5-Fold)", lw=1.6)
    axes[2].plot(summary_df["Test_AUC"], y_pos, "^-", color=MAU_TRU_COT, label="Test AUC", lw=1.6)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(labels_all, fontsize=8.5)
    axes[2].set_xlim(0.70, 1.02)
    axes[2].set_xlabel("Điểm ROC-AUC")
    axes[2].set_title("C. Kiểm toán quá khớp: Train vs Val vs Test")
    axes[2].legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "So sánh hiệu năng 10 Pipeline: Độ ổn định CV, Tổng quát hóa tập Test & Kiểm soát Quá khớp",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig7_model_performance_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh8_duong_cong_roc_va_pr(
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

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    pos_rate = float(y_test.mean())

    for row in summary_df.itertuples():
        pipe = joblib.load(row.artifact_path)
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        color = model_colors.get(row.model, MAU_CHINH)
        ls = "-" if row.feature_set == "engineered" else "--"
        lw = 2.2 if row.feature_set == "engineered" else 1.5
        tag = f"{'NC' if row.feature_set == 'engineered' else 'CB'} {row.model}"

        axes[0].plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{tag} (AUC={auc_val:.3f})")
        axes[1].plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{tag} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], color="#64748B", linestyle=":", linewidth=1.3, label="Đoán ngẫu nhiên (AUC=0.500)")
    axes[0].set_xlabel("Tỷ lệ báo động giả (False Positive Rate)")
    axes[0].set_ylabel("Độ nhạy / Bắt trúng Trụ cột (Recall)")
    axes[0].set_title("A. Đường cong ROC (Nét liền=Nâng cao, Nét đứt=Cơ bản)")
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].axhline(pos_rate, color="#64748B", linestyle=":", linewidth=1.3, label=f"Mốc ngẫu nhiên ({pos_rate:.3f})")
    axes[1].set_xlabel("Độ phủ (Recall)")
    axes[1].set_ylabel("Độ chính xác dự báo dương (Precision)")
    axes[1].set_title("B. Đường cong Precision–Recall trên tập Test")
    axes[1].legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Đường cong đánh giá khả năng phân tách trên tập Test của toàn bộ {len(summary_df)} Pipeline",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig8_roc_pr_curves.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_hinh9_chan_doan_mo_hinh_tot_nhat(
    summary_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_dir: Path,
) -> Path:
    best_row = chon_mo_hinh_tot_nhat(summary_df)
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

    pos_df = phan_tich_theo_vi_tri(X_test, y_test, y_prob, y_pred)

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.5))

    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].grid(False)
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Dự đoán Dự bị (0)", "Dự đoán Trụ cột (1)"])
    axes[0].set_yticklabels(["Thực tế Dự bị (0)", "Thực tế Trụ cột (1)"])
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
        f"A. Ma trận nhầm lẫn (ngưỡng={best_row['Threshold']:.2f})\n"
        f"F1={best_row['Test_F1']:.3f} | Prec={best_row['Test_Prec']:.3f} | Rec={best_row['Test_Rec']:.3f}"
    )

    bar_colors = [MAU_TRU_COT if v >= 0 else MAU_CANH_BAO for v in perm_df["importance"]]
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
    axes[1].set_xlabel("Mức giảm ROC-AUC trung bình khi xáo trộn cột")
    axes[1].set_title("B. Top 10 độ quan trọng đặc trưng (Permutation)")

    xp = np.arange(len(pos_df))
    w = 0.27
    axes[2].bar(xp - w, pos_df["Test_AUC"].fillna(0.0), width=w, color=MAU_CHINH, edgecolor="#1E293B", label="Test AUC")
    axes[2].bar(xp, pos_df["Test_Rec"], width=w, color=MAU_TRU_COT, edgecolor="#1E293B", label="Test Recall")
    axes[2].bar(xp + w, pos_df["Test_Acc"], width=w, color=MAU_NHAN, edgecolor="#1E293B", label="Test Acc")
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels([f"{r.position}\n(n={r.n_test})" for r in pos_df.itertuples()])
    axes[2].set_ylim(0.0, 1.16)
    axes[2].set_ylabel("Điểm đánh giá")
    axes[2].set_title("C. Hiệu năng tập Test theo từng vị trí thi đấu")
    axes[2].legend(loc="upper center", ncol=3, fontsize=8.5)

    fig.suptitle(
        f"Chẩn đoán lỗi & Giải thích mô hình vô địch: {best_row['feature_set']} / {best_row['model']} (Test AUC={best_row['Test_AUC']:.4f})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "fig9_best_model_diagnostics.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def ve_tat_ca_9_bieu_do(
    df: pd.DataFrame,
    tracking_path: Path,
    fig_dir: Path,
    summary_df: pd.DataFrame | None = None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    thiet_lap_phong_cach_bieu_do()
    paths = [
        ve_hinh1_tong_quan_va_chuan_hoa_khoa(df, fig_dir),
        ve_hinh2_lam_sach_va_du_lieu_thieu(df, tracking_path, fig_dir),
        ve_hinh3_tin_hieu_vat_ly_10hz(tracking_path, fig_dir),
        ve_hinh4_hieu_qua_chuan_hoa_zscore(df, fig_dir),
        ve_hinh5_phan_tich_dac_trung_va_tuong_quan(df, fig_dir),
        ve_hinh6_kien_truc_he_thong_ml(fig_dir),
    ]
    if summary_df is not None and X_test is not None and y_test is not None:
        paths.extend(
            [
                ve_hinh7_so_sanh_hieu_nang_mo_hinh(summary_df, fig_dir),
                ve_hinh8_duong_cong_roc_va_pr(summary_df, X_test, y_test, fig_dir),
                ve_hinh9_chan_doan_mo_hinh_tot_nhat(summary_df, X_test, y_test, fig_dir),
            ]
        )
    return paths
