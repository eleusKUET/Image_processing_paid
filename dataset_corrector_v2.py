import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================
# Configuration
# ==============================
input_file = r"C:\Users\Eleus\Downloads\Untitled spreadsheet - Sheet1.csv"
output_file = "filtered_energy_data_lnds_fixed_segment_corrected.csv"

segment_size = 15         # fixed segment size (must be >= 1)
tolerance = 0.0           # tolerance used for non-decreasing check (arr[j] <= arr[i] + tol)

# ==============================
# Step 1: Load the dataset
# ==============================
column_name = "NAE"
df = pd.read_csv(input_file)
df = df.dropna()
time = df["time(s)"]
energy = df[column_name]

# ==============================
# Step 2: Outlier filtering using IQR
# ==============================
Q1 = energy.quantile(0.30)
Q3 = energy.quantile(0.70)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

filtered_df = df[(energy >= lower_bound) & (energy <= upper_bound)].copy()

print(f"Detected valid range: {lower_bound:.6f} to {upper_bound:.6f}")
print(f"Samples after IQR filtering: {len(filtered_df)}")

# ==============================
# Step 3: Correct DP LNDS that keeps lexicographically smallest sequence
# ==============================
def lnds_lexicographically_smallest(arr, tol=0.0):
    """
    Given arr (1D numpy array or list of numbers), find indices of:
      - a longest non-decreasing subsequence (LNDS)
      - among all LNDS, the lexicographically smallest sequence by values
        (if values tie, the sequence with earlier indices is preferred)
    Returns: list of indices (relative positions 0..len(arr)-1) forming that subsequence.
    Complexity: O(n^2) time, O(n^2) worst-case memory due to storing sequences; OK for moderate n (e.g., segment_size up to few hundreds).
    """
    n = len(arr)
    if n == 0:
        return []

    # dp_len[i] = length of best LNDS ending at i
    dp_len = [1] * n

    # seqs[i] = best subsequence ending at i, stored as list of tuples (value, index)
    # Using tuples (value, index) lets us do lexicographic comparisons that break ties by index automatically.
    seqs = [[(float(arr[i]), i)] for i in range(n)]

    for i in range(n):
        ai = float(arr[i])
        # Try to extend subsequences ending before i
        for j in range(i):
            aj = float(arr[j])
            if aj <= ai + tol:
                candidate_len = dp_len[j] + 1
                if candidate_len > dp_len[i]:
                    # strictly longer -> take it
                    dp_len[i] = candidate_len
                    # build new seq by copying seqs[j] and appending current (value,index)
                    seqs[i] = seqs[j] + [(ai, i)]
                elif candidate_len == dp_len[i]:
                    # same length -> pick lexicographically smaller sequence between existing seqs[i] and seqs[j] + current
                    candidate_seq = seqs[j] + [(ai, i)]
                    # Python compares lists lexicographically elementwise; tuples compare by first element (value), then index.
                    # That exactly matches: primary compare by value, tie-break by index.
                    if candidate_seq < seqs[i]:
                        seqs[i] = candidate_seq
        # also consider the single-element sequence (already initialized)

    # Find the maximum length L
    L = max(dp_len)

    # Among all indices with dp_len == L, select the sequence seqs[i] that is lexicographically smallest.
    best_seq = None
    best_idx = None
    for i in range(n):
        if dp_len[i] == L:
            if best_seq is None or seqs[i] < best_seq:
                best_seq = seqs[i]
                best_idx = i

    # best_seq is list of (value,index). Extract the indices (relative positions)
    result_indices = [idx for (_val, idx) in best_seq] if best_seq is not None else []
    return result_indices

# ==============================
# Step 4: Process fixed-size segments and extract LNDS per segment
# ==============================
def process_fixed_segments_lnds_lex(df_in, segment_size=12, tol=0.0):
    """
    Process the dataframe in fixed-size contiguous segments and extract
    the lexicographically smallest LNDS from each segment.
    Returns concatenated selected rows preserving original global order.
    """
    total = len(df_in)
    if segment_size <= 0:
        raise ValueError("segment_size must be >= 1")

    selected_global_indices = []

    for start in range(0, total, segment_size):
        end = min(start + segment_size, total)
        segment = df_in.iloc[start:end]
        if len(segment) == 0:
            continue

        seq = segment[column_name].values.astype(float)
        lnds_local_indices = lnds_lexicographically_smallest(seq, tol=tol)

        # convert local indices to global indices (segment.index is array-like of global indices)
        # lnds_local_indices are 0-based indices within the segment
        global_indices = [segment.index[i] for i in lnds_local_indices]
        selected_global_indices.extend(global_indices)

    # Keep order by index (original order) and reset index for output DF
    result_df = df_in.loc[selected_global_indices].sort_index().reset_index(drop=True)
    return result_df

# ==============================
# Step 5: Apply processing
# ==============================
lnds_filtered_df = process_fixed_segments_lnds_lex(filtered_df, segment_size=segment_size, tol=tolerance)
print(f"Samples after fixed-segment LNDS filtering: {len(lnds_filtered_df)}")

# ==============================
# Step 6: Plot Results
# ==============================

# Plot 1: IQR Filtered Data
plt.figure(figsize=(16, 3))
plt.plot(filtered_df["time(s)"], filtered_df[column_name],
         label="IQR Filtered Data", alpha=0.7, linewidth=1)
plt.xlabel("Time (s)")
plt.ylabel(column_name)
plt.title("IQR Filtered Energy vs Time (Original Data)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 2: LNDS Filtered Data (from fixed segments)
plt.figure(figsize=(16, 3))
plt.plot(lnds_filtered_df["time(s)"], lnds_filtered_df[column_name],
         label="LNDS Filtered Data", alpha=0.9, marker='o',
         markersize=4, linewidth=1.5)
plt.xlabel("Time (s)")
plt.ylabel(column_name)
plt.title(f"LNDS Filtered Energy vs Time")
plt.legend()
plt.grid(True, alpha=0.3)

# Expand x-axis limits slightly if there is data
if len(lnds_filtered_df) > 0:
    x_min = lnds_filtered_df["time(s)"].min()
    x_max = lnds_filtered_df["time(s)"].max()
    x_range = x_max - x_min if x_max != x_min else 1.0
    plt.xlim(x_min - 0.05 * x_range, x_max + 0.05 * x_range)

plt.tight_layout()
plt.show()

# ==============================
# Step 7: Save Final Filtered Dataset
# ==============================
lnds_filtered_df.to_csv(output_file, index=False)

print("\n✅ Final LNDS-filtered data saved to:", output_file)
print(f"Total samples before filtering: {len(df)}")
print(f"Samples after IQR filtering: {len(filtered_df)}")
print(f"Samples after LNDS filtering: {len(lnds_filtered_df)}")
print(f"Fixed segment size: {segment_size}")
print(f"Tolerance used: {tolerance}")
