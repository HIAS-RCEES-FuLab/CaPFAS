import os
import glob
import pandas as pd

# ===============================
# Path settings
# ===============================
base_dir = r"Neg_result_qk"
input_csv = os.path.join(base_dir, "identification_level2.csv")
details_dir = os.path.join(base_dir, "level2_details")
output_csv = os.path.join(base_dir, "identification_level2_filtered.csv")

# ===============================
# Read input data
# ===============================
df = pd.read_csv(input_csv, encoding="utf-8-sig")

# Add original row numbers
df.insert(0, "Row_Number", range(1, len(df) + 1))

# ===============================
# Retain rows with corresponding feature files
# ===============================
keep_indices = []
for i in range(len(df)):
    row_num = df.iloc[i]["Row_Number"]
    pattern = os.path.join(details_dir, f"feature_{row_num}_mz*.csv")
    if glob.glob(pattern):
        keep_indices.append(i)

# ===============================
# Save filtered results
# ===============================
df_filtered = df.iloc[keep_indices].copy()
df_filtered.to_csv(output_csv, index=False, encoding="utf-8-sig")

print(f"Original rows: {len(df)}")
print(f"Filtered rows: {len(df_filtered)}")
print(f"Output file: {output_csv}")