import glob
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ==========================================
# 設定：PDFの計算ロジックに基づく定数
# ==========================================
V = 2830  # 吸引容量 (mL) : PDF Source 3 の分母 2830 を採用
BINS = np.array([0.3, 0.5, 1.0, 2.0, 5.0])  # 計算対象の粒径境界 [um]

# 粒径の代表値（幾何平均径）の計算
# sqrt(0.3 * 0.5) = 0.387 など
MID_BINS = np.sqrt(BINS[:-1] * BINS[1:])

# 各区間の幅 Δlog10(d) の計算 [cite: 1]
# log10(0.5) - log10(0.3) = 0.2218...
DLOG = np.diff(np.log10(BINS))


def parse_opc(filename):
    data = []
    with open(filename, encoding="cp932", errors="replace") as f:
        for line in f:
            if line.startswith("DATA1:"):
                parts = line.strip().split("\t")
                try:
                    dt_str = f"{parts[1]} {parts[2]}"
                    dt = None
                    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"]:
                        try:
                            dt = datetime.strptime(dt_str, fmt)
                            break
                        except ValueError:
                            continue
                    if dt is None:
                        continue
                    counts = [float(parts[i]) for i in [6, 8, 10, 12, 14]]
                    data.append([dt] + counts)
                except (ValueError, IndexError):
                    continue
    return pd.DataFrame(
        data, columns=pd.Index(["DateTime", "N03", "N05", "N10", "N20", "N50"])
    )


def calc_junge_params(df):
    """PDF Source 3, 4, 53 のロジックで分布とスロープを計算"""
    # 1. 各区間の粒子数 ΔN = N(di) - N(di+1) を計算
    n_counts = df[["N03", "N05", "N10", "N20", "N50"]].mean()
    delta_n = np.array(
        [
            n_counts["N03"] - n_counts["N05"],
            n_counts["N05"] - n_counts["N10"],
            n_counts["N10"] - n_counts["N20"],
            n_counts["N20"] - n_counts["N50"],
        ]
    )

    # 2. dN/dlogD の計算: (ΔN / V) / Δlog10(d)
    dist = (delta_n / V) / DLOG

    # 3. ユンゲスロープ β の計算 (log-log回帰)
    # log10(dN/dlogD) = -β * log10(Dp) + C
    log_x = np.log10(MID_BINS)
    log_y = np.log10(dist)

    slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_y)
    return dist, -slope, r_value**2


# --- データ読み込みと処理 ---
file_north = "20251202(No5)_north/134822.TSV"
file_south = "20251202(No2)_south/134821.TSV"
fixed_point_files = glob.glob("OPC-data_2023/**/*.TSV", recursive=True)

df_n = parse_opc(file_north)
df_s = parse_opc(file_south)
df_f = pd.concat([parse_opc(f) for f in fixed_point_files])

print(f"データ行数 - 北: {len(df_n)}, 南: {len(df_s)}, 定点: {len(df_f)}")

dist_n, beta_n, r2_n = calc_junge_params(df_n)
dist_s, beta_s, r2_s = calc_junge_params(df_s)
dist_f, beta_f, r2_f = calc_junge_params(df_f)

# --- 統計検定：南北の濃度差 ---
# >0.3umの濃度(N/V)でt検定
if len(df_n) > 0 and len(df_s) > 0:
    t_stat, p_val = stats.ttest_ind(df_n["N03"] / V, df_s["N03"] / V)
else:
    t_stat, p_val = np.nan, np.nan

# --- 結果の出力 ---
print("【解析結果】")
print(f"北コース: β={beta_n:.3f}, R^2={r2_n:.4f}")
print(f"南コース: β={beta_s:.3f}, R^2={r2_s:.4f}")
print(f"2023定点: β={beta_f:.3f}, R^2={r2_f:.4f}")
print(f"南北濃度差のt検定 p-value: {p_val:.4f}")

# --- 描画 ---
plt.figure(figsize=(8, 6))
plt.loglog(
    MID_BINS, dist_n, "bo-", label=f"North ($\\beta$={beta_n:.2f}, $R^2$={r2_n:.2f})"
)
plt.loglog(
    MID_BINS, dist_s, "ro-", label=f"South ($\\beta$={beta_s:.2f}, $R^2$={r2_s:.2f})"
)
plt.loglog(
    MID_BINS, dist_f, "k--", alpha=0.5, label=f"2023 Fixed ($\\beta$={beta_f:.2f})"
)

plt.xlabel(r"Particle Diameter $D_p$ [$\mu$m]")
plt.ylabel(r"$dN/d\log D_p$ [#/cm$^3$]")
plt.title("Aerosol Size Distribution")
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.savefig("junge_distribution_final.png", dpi=300)
