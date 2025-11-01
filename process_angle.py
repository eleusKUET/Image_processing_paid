import pandas as pd

def process_excel(file_path, column_to_process, transform_start, transform_end):
    # Read Excel file
    df = pd.read_excel(file_path)

    # Step 1: Apply abs(360 - value) in the given range
    df.loc[transform_start:transform_end, column_to_process] = df.loc[transform_start:transform_end, column_to_process].apply(
        lambda x: abs(360 - x)
    )

    # Step 2: Replace entire column with prefix maximums
    df[column_to_process] = df[column_to_process].cummax()

    return df

# Example usage
if __name__ == "__main__":
    file_path = "processed_angle_info.xlsx"  # Your Excel file
    column = "angle"

    # Configuration
    transform_start = 267   # Start index (inclusive)
    transform_end = 572     # End index (inclusive)

    updated_df = process_excel(file_path, column, transform_start, transform_end)
    print(updated_df)

    # Optional: Save to Excel
    updated_df.to_excel("processed_data.xlsx", index=False)
