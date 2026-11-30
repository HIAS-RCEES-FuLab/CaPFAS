import os
import glob
import ast
import re
import pandas as pd
from rdkit import Chem

# ===============================
# Path settings
# ===============================
base_dir = r"Neg_result_qk"
input_csv = os.path.join(base_dir, "identification_level2_filtered.csv")
details_dir = os.path.join(base_dir, "level2_details")
output_csv = os.path.join(base_dir, "identification_level2_filtered_detail.csv")

df = pd.read_csv(input_csv, encoding="utf-8-sig")

if "Level2_HighestSimilarity" in df.columns:
    df.drop(columns=["Level2_HighestSimilarity"], inplace=True)

# ===============================
# MS2 data cleaning and normalization
# ===============================
def parse_array(value):
    if pd.isna(value):
        return []
    value = re.sub(r"np\.float(?:32|64)\(([^()]*)\)", r"\1", str(value))
    try:
        return [float(x) for x in ast.literal_eval(value)]
    except Exception:
        return []

for i, row in df.iterrows():
    mz_list = parse_array(row["MS2_mz"])
    intensity_list = parse_array(row["MS2_Intensity"])
    if not mz_list or len(mz_list) != len(intensity_list):
        continue
    max_intensity = max(intensity_list)
    if max_intensity <= 0:
        continue
    normalized = [x / max_intensity * 100 for x in intensity_list]
    keep = [j for j, x in enumerate(normalized) if x >= 1]
    df.at[i, "MS2_mz"] = str([mz_list[j] for j in keep])
    df.at[i, "MS2_Intensity"] = str([round(normalized[j], 2) for j in keep])

# ===============================
# Initialize result columns
# ===============================
result_cols = ["Name", "Formula", "SMILES", "Precursor_mz", "reference_spectrum", "SIMILARITY"]
for col in result_cols:
    if col not in df.columns:
        df[col] = None

# ===============================
# Retrieve corresponding detail files
# ===============================
for i, row in df.iterrows():
    row_num = int(row["Row_Number"])
    files = glob.glob(os.path.join(details_dir, f"feature_{row_num}_mz*.csv"))
    if not files:
        continue

    try:
        detail_df = pd.read_csv(files[0], encoding="utf-8-sig")
        detail_df["SIMILARITY"] = pd.to_numeric(detail_df["SIMILARITY"], errors="coerce")
        detail_df = detail_df.dropna(subset=["SIMILARITY"])
        detail_df = detail_df[
            detail_df["SMILES"].notna() &
            (detail_df["SMILES"].astype(str).str.strip() != "")
        ].sort_values("SIMILARITY", ascending=False)

        # Check SMILES candidates in descending order of similarity
        best_row = None
        for _, candidate in detail_df.iterrows():
            mol = Chem.MolFromSmiles(str(candidate["SMILES"]).strip())
            if mol is not None:
                best_row = candidate
                break

        if best_row is None:
            continue

        for col in result_cols:
            if col in detail_df.columns:
                df.at[i, col] = best_row[col]

        # Normalize and filter reference spectrum intensities
        spectrum = ast.literal_eval(str(best_row["reference_spectrum"]))
        if spectrum:
            max_intensity = max(float(p[1]) for p in spectrum)
            if max_intensity > 0:
                spectrum = [
                    [float(p[0]), round(float(p[1]) / max_intensity * 100, 2)]
                    for p in spectrum
                    if float(p[1]) / max_intensity * 100 >= 1
                ]
                df.at[i, "reference_spectrum"] = str(spectrum)

    except Exception as e:
        print(f"Processing failed for Row_Number={row_num}: {e}")

# ===============================
# Retain records with valid SMILES
# ===============================
df = df[
    df["SMILES"].notna() &
    (df["SMILES"].astype(str).str.strip() != "") &
    df["SMILES"].astype(str).apply(lambda x: Chem.MolFromSmiles(x) is not None)
].copy()

# ===============================
# Save results
# ===============================
df.to_csv(output_csv, index=False, encoding="utf-8-sig")
print(f"Final retained rows: {len(df)}")
print(f"Rows with valid SMILES: {df['SMILES'].notna().sum()}")
print(f"Output file: {output_csv}")