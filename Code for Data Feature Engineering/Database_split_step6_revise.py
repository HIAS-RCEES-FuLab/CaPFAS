
import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

input_dir = r"MS2_feature_processed_I_1_down_sampling_result_12_to_1"
output_dir = r"MS2_dataset_split_SMILES_type5_12_to_1_CV5"
databases = ["GNPS", "MONA", "NIST20", "NIST23"]
random_state = 42

def add_split_label(df):
    df = df.copy()
    df["Scaffold_type"] = df["Scaffold"].apply(lambda x: "Acyclic" if str(x) == "Acyclic" else "Other")
    df["Feature_Mass_scale"] = df["Feature_Mass_scale"].astype(str)
    df["split_label"] = df["CF2"].astype(str) + "_" + df["Scaffold_type"] + "_" + df["Feature_Mass_scale"]
    return df

def split_test_cv(df):
    df = add_split_label(df)
    sgkf_test = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=random_state)
    splits = list(sgkf_test.split(df, y=df["split_label"], groups=df["Canonical_SMILES"]))
    _, test_idx = splits[9]
    test_df = df.iloc[test_idx].copy()
    remain_df = df.drop(df.index[test_idx]).reset_index(drop=True)

    sgkf_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    folds = []
    for fold, (train_idx, val_idx) in enumerate(sgkf_cv.split(remain_df, y=remain_df["split_label"], groups=remain_df["Canonical_SMILES"]), 1):
        train = remain_df.iloc[train_idx].drop(columns=["split_label"])
        val = remain_df.iloc[val_idx].drop(columns=["split_label"])
        folds.append((fold, train, val))

    return folds, test_df.drop(columns=["split_label"])

def save_csv(df, split_name, ion_mode):
    save_dir = os.path.join(output_dir, split_name, ion_mode)
    os.makedirs(save_dir, exist_ok=True)
    for i, start in enumerate(range(0, len(df), 100000), 1):
        df.iloc[start:start + 100000].to_csv(os.path.join(save_dir, f"{i}.csv"), index=False)

# 1. Load and merge positive and negative ion mode data
dfs = []
for ion_mode in ["N", "P"]:
    for db in databases:
        path = os.path.join(input_dir, ion_mode, db)
        if not os.path.exists(path):
            continue
        for file in sorted(os.listdir(path)):
            if file.endswith(".csv"):
                df = pd.read_csv(os.path.join(path, file), low_memory=False)
                df["Ion_mode"] = ion_mode
                dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
data = data.dropna(subset=["Canonical_SMILES"]).reset_index(drop=True)
print("Total spectra:", len(data))

# 2. Classify compounds according to ion mode availability
mode_set = data.groupby("Canonical_SMILES")["Ion_mode"].agg(lambda x: frozenset(x))
mode_type = mode_set.map({
    frozenset(["P"]): "Positive_only",
    frozenset(["N"]): "Negative_only",
    frozenset(["P", "N"]): "Both"
})
data["Mode_type"] = data["Canonical_SMILES"].map(mode_type)

print("\nCompound mode distribution:")
print(mode_type.value_counts())
print("\nSpectrum mode distribution:")
print(data.groupby("Mode_type")["Ion_mode"].value_counts())

# 3. Split the three compound groups separately
all_folds = {i: {"train": [], "val": []} for i in range(1, 6)}
all_test = []

for mode_type_name in ["Positive_only", "Negative_only", "Both"]:
    subset = data[data["Mode_type"] == mode_type_name].copy()
    print(f"\nProcessing: {mode_type_name}")
    print("Spectra:", len(subset))
    print("Unique SMILES:", subset["Canonical_SMILES"].nunique())

    if subset["Canonical_SMILES"].nunique() < 10:
        raise ValueError(f"{mode_type_name} has fewer than 10 unique SMILES.")

    folds, test_df = split_test_cv(subset)
    all_test.append(test_df)
    for fold, train, val in folds:
        all_folds[fold]["train"].append(train)
        all_folds[fold]["val"].append(val)

# 4. Merge split results, check data leakage, and save datasets
test_df = pd.concat(all_test, ignore_index=True)
for fold in range(1, 6):
    train = pd.concat(all_folds[fold]["train"], ignore_index=True)
    val = pd.concat(all_folds[fold]["val"], ignore_index=True)

    print(f"\n========== Fold {fold} ==========")
    train_s = set(train["Canonical_SMILES"])
    val_s = set(val["Canonical_SMILES"])
    test_s = set(test_df["Canonical_SMILES"])
    print("SMILES overlap:")
    print("Train-Val:", len(train_s & val_s), "Train-Test:", len(train_s & test_s), "Val-Test:", len(val_s & test_s))

    total = len(train) + len(val) + len(test_df)
    print("Sample ratio (%):", round(len(train) / total * 100, 2), round(len(val) / total * 100, 2), round(len(test_df) / total * 100, 2))

    for name, df in {"Train": train, "Val": val, "Test": test_df}.items():
        print(name, "PFAS:", (df["CF2"] == 1).sum(), "Non-PFAS:", (df["CF2"] == 0).sum())

    # Save training and validation sets separately by ion mode
    for split_name, df in [(f"fold{fold}/train", train), (f"fold{fold}/val", val)]:
        for ion_mode in ["N", "P"]:
            subset = df[df["Ion_mode"] == ion_mode].drop(columns=["Ion_mode", "Mode_type"])
            save_csv(subset, split_name, ion_mode)

# Save the independent test set separately by ion mode
for ion_mode in ["N", "P"]:
    subset = test_df[test_df["Ion_mode"] == ion_mode].drop(columns=["Ion_mode", "Mode_type"])
    save_csv(subset, "test", ion_mode)

print("\nAll finish")
