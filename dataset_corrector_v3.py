import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline, UnivariateSpline, PchipInterpolator

# ==============================
# Configuration
# ==============================
input_file = r"C:\Users\Eleus\Downloads\Untitled spreadsheet - Sheet1.csv"
output_file = "filtered_energy_data_lnds_fixed_segment_corrected.csv"
smooth_output_file = "filtered_energy_data_smoothed_spline.csv"

segment_size = 15
tolerance = 0.0
column_name = "NAE"

# ==============================
# Step 1: Load and preprocess
# ==============================
df = pd.read_csv(input_file)
time = df["time(s)"]
energy = df[column_name]


# IQR filtering
Q1, Q3 = energy.quantile(0.30), energy.quantile(0.70)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
filtered_df = df[(energy >= lower) & (energy <= upper)].copy()
print(f"Detected valid range: {lower:.6f} to {upper:.6f}")
print(f"Samples after IQR filtering: {len(filtered_df)}")


# ==============================
# Step 2: Lexicographically smallest LNDS
# ==============================
def lnds_lexicographically_smallest(arr, tol=0.0):
    n = len(arr)
    if n == 0:
        return []
    dp_len = [1] * n
    seqs = [[(float(arr[i]), i)] for i in range(n)]
    for i in range(n):
        ai = float(arr[i])
        for j in range(i):
            aj = float(arr[j])
            if aj <= ai + tol:
                cand_len = dp_len[j] + 1
                if cand_len > dp_len[i]:
                    dp_len[i] = cand_len
                    seqs[i] = seqs[j] + [(ai, i)]
                elif cand_len == dp_len[i]:
                    cand_seq = seqs[j] + [(ai, i)]
                    if cand_seq < seqs[i]:
                        seqs[i] = cand_seq
    L = max(dp_len)
    best = None
    for i in range(n):
        if dp_len[i] == L:
            if best is None or seqs[i] < best:
                best = seqs[i]
    result = [idx for (_v, idx) in best] if best else []

    # return [result[0], result[-1]] if result else []
    return result

def process_fixed_segments_lnds(df_in, seg_size=12, tol=0.0):
    total = len(df_in)
    sel_idx = []
    for start in range(0, total, seg_size):
        end = min(start + seg_size, total)
        seg = df_in.iloc[start:end]
        if len(seg) == 0:
            continue
        seq = seg[column_name].values.astype(float)
        idx_local = lnds_lexicographically_smallest(seq, tol)
        idx_global = [seg.index[i] for i in idx_local]
        sel_idx.extend(idx_global)
    return df_in.loc[sel_idx].sort_index().reset_index(drop=True)


# ==============================
# Step 3: Apply LNDS
# ==============================
lnds_df = process_fixed_segments_lnds(filtered_df, seg_size=segment_size, tol=tolerance)
lnds_df.to_csv(output_file, index=False)
print(f"Samples after LNDS filtering: {len(lnds_df)}")
print(f"✅ LNDS-filtered data saved to: {output_file}")

# ==============================
# Step 4: Spline smoothing
# ==============================
x = lnds_df["time(s)"].values
y = lnds_df[column_name].values
idx_sort = np.argsort(x)
x, y = x[idx_sort], y[idx_sort]

num_points = 500

# # === Cubic Spline ===
x_smooth = np.linspace(x.min(), x.max(), num_points)
spline = make_interp_spline(x, y, k=3)  # cubic spline
y_smooth = spline(x_smooth)

# === UnivariateSpline ===
# smoothing_factor = len(x) * np.var(y) * 0.001
# spline = UnivariateSpline(x, y, k=3, s=smoothing_factor)
# x_smooth = np.linspace(x.min(), x.max(), num_points)
# y_smooth = spline(x_smooth)


# === PCHIP Smoothing ===
# pchip = PchipInterpolator(x, y)
# x_smooth = np.linspace(x.min(), x.max(), num_points)
# y_smooth = pchip(x_smooth)


# Save smoothed data
smooth_df = pd.DataFrame({"time(s)": x_smooth, f"{column_name}_smooth": y_smooth})
smooth_df.to_csv(smooth_output_file, index=False)
print(f"✅ Smooth spline data saved to: {smooth_output_file}")

# ==============================
# Step 5: Plot results
# ==============================
plt.figure(figsize=(16, 4))
plt.plot(x, y, 'o', label="LNDS Filtered Data", alpha=0.5, markersize=3)
plt.plot(x_smooth, y_smooth, '-', label="Smooth Curve (Cubic Spline)", linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel(column_name)
plt.title("Smoothed Energy vs Time (Spline Interpolation)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
