
import os
import pandas as pd

dirs = {
    "NIST23": r"NIST23_processed",
    "NIST20": r"NIST20_not_in_NIST23",
    "MONA": r"MONA",
    "GNPS": r"GNPS"
}
output_dir = r"Database_filtered_split"
os.makedirs(output_dir, exist_ok=True)

precursor_map = {
    "M+H": "[M+H]+", "[M+H]": "[M+H]+",
    "M-H": "[M-H]-", "[M-H]": "[M-H]-"
}

for name, folder in dirs.items():
    print(f"\nProcess: {name}")
    result = []

    for file in os.listdir(folder):
        if not file.lower().endswith(".csv"):
            continue
        try:
            df = pd.read_csv(os.path.join(folder, file), dtype=str, low_memory=False)

            # Precursor
            if "Precursor_type" not in df.columns:
                continue
            df["Precursor_type"] = df["Precursor_type"].replace(precursor_map).astype(str).str.strip()
            df = df[df["Precursor_type"].isin(["[M+H]+", "[M-H]-"])]

            # Ion mode
            if "Ion_mode" not in df.columns:
                continue
            if name == "GNPS":
                df["Ion_mode"] = df["Ion_mode"].fillna("").astype(str).str.strip().str.lower().replace({
                    "positive": "P", "negative": "N"
                })
                df = df[df["Ion_mode"].isin(["P", "N"])]
            else:
                df["Ion_mode"] = df["Ion_mode"].fillna("").astype(str).str.strip()
                df = df[df["Ion_mode"] != ""]

            # Canonical SMILES
            if "Canonical_SMILES" not in df.columns:
                continue
            df["Canonical_SMILES"] = df["Canonical_SMILES"].fillna("").astype(str).str.strip()
            df = df[~df["Canonical_SMILES"].str.lower().isin(["", "nan", "none"])]

            if len(df) > 0:
                result.append(df)

        except Exception as e:
            print(f"{file} fail: {e}")

    if result:
        out_df = pd.concat(result, ignore_index=True)

        for mode, mode_df in out_df.groupby("Ion_mode"):
            split_dir = os.path.join(output_dir, name, str(mode))
            os.makedirs(split_dir, exist_ok=True)

            for i, start in enumerate(range(0, len(mode_df), 100000), 1):
                chunk = mode_df.iloc[start:start + 100000]
                out_file = os.path.join(split_dir, f"{name}_{mode}_{i}.csv")
                chunk.to_csv(out_file, index=False, encoding="utf-8-sig")
                print(f"Save: {out_file} ({len(chunk)}条)")

            print(f"{name}-{mode}: {len(mode_df)}条")

print("All finish")
