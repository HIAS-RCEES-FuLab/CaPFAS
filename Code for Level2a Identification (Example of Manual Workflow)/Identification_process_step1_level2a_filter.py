import os
import re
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
existing_rows = {
    int(match.group(1))
    for filename in os.listdir(details_dir)
    if (match := re.match(r"feature_(\d+)_mz.*\.csv$", filename))
}

# ===============================
# Save filtered results
# ===============================
df_filtered = df[df["Row_Number"].isin(existing_rows)].copy()
df_filtered.to_csv(output_csv, index=False, encoding="utf-8-sig")

print(f"Original rows: {len(df)}")
print(f"Filtered rows: {len(df_filtered)}")
print(f"Output file: {output_csv}")
