import pandas as pd

# Load the three Excel files
df1 = pd.read_excel("processed_image_info_22.xlsx")
df2 = pd.read_excel("processed_image_info_20.xlsx")
df3 = pd.read_excel("processed_image_info_18.xlsx")

# Ensure all files have the same number of rows
min_len = min(len(df1), len(df2), len(df3))
df1 = df1.iloc[:min_len]
df2 = df2.iloc[:min_len]
df3 = df3.iloc[:min_len]

# Range bounds
LOWER = 70000
UPPER = 110000

selected_rows = []

# Process each row index
for i in range(min_len):
    rows = [df1.iloc[i], df2.iloc[i], df3.iloc[i]]
    values = [row.iloc[3] for row in rows]

    # Filter values within range and keep index
    valid = [(idx, val) for idx, val in enumerate(values) if LOWER <= val <= UPPER]

    if valid:
        # Find the index of the row with the minimum value within range
        min_idx = min(valid, key=lambda x: x[1])[0]

        # Work on a copy to avoid SettingWithCopyWarning
        selected_row = rows[min_idx].copy()
        selected_row.iloc[3] *= 0.6  # apply 0.6 multiplier
        selected_rows.append(selected_row)
    else:
        print(f"Skipped row {i}")

# Save the result
result_df = pd.DataFrame(selected_rows)
result_df.to_excel("selected_rows_in_range.xlsx", index=False)
print("✅ Output saved to 'selected_rows_in_range.xlsx'")
