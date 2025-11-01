import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

# pip install statsmodels

# Configuration
input_file = r"C:\Users\eleus\Downloads\processed_image_info_60(mix).xlsx"
output_file = "filtered_energy_data.xlsx"
lower_bound = 40000
upper_bound = 100000

# Step 1: Load the dataset
df = pd.read_excel(input_file)

# Step 2: Extract columns
time = df["time(s)"]
energy = df["A*h(mm^3)"]

# Step 3: Automatically detect valid range using IQR
Q1 = energy.quantile(0.25)
Q3 = energy.quantile(0.75)
IQR = Q3 - Q1

# Define limits for filtering (tunable multiplier)
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print(f"Detected valid range: {lower_bound:.2f} to {upper_bound:.2f}")

# Step 4: Filter out outliers based on IQR range
filtered_df = df[(energy >= lower_bound) & (energy <= upper_bound)].copy()

# Step 5: Compute smooth trend using LOWESS (for visualization only)
trend = lowess(filtered_df["A*h(mm^3)"].values,
               filtered_df["time(s)"].values,
               frac=0.08)[:, 1]

# Step 6: Plot the filtered energy data with trend
plt.figure(figsize=(10,6))
plt.plot(filtered_df["time(s)"], filtered_df["A*h(mm^3)"],
         label='Filtered Energy Data', alpha=0.7)
plt.plot(filtered_df["time(s)"], trend,
         label='Trend (LOWESS)', color='red', linewidth=2)
plt.xlabel('Time (s)')
plt.ylabel('A*h (mm³)')
plt.title('Filtered Energy vs Time (Automatic Outlier Detection)')
plt.legend()
plt.tight_layout()
plt.show()

filtered_df.to_excel(output_file, index=False)

print("\nFiltered data saved successfully.")
print(f"Total samples before filtering: {len(df)}")
print(f"Samples after filtering: {len(filtered_df)}")