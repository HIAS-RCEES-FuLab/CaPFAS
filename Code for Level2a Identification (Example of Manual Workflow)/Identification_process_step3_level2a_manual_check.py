import os
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

base_dir = r"Neg_result_qk"
input_csv = os.path.join(base_dir, "identification_level2_filtered_detail.csv")
output_csv = os.path.join(base_dir, "identification_level2_filtered_detail_check.csv")
final_csv = os.path.join(base_dir, "identification_level2_filtered_detail_final.csv")

# ===============================
# Load data and review status
# ===============================
if os.path.exists(output_csv):
    df = pd.read_csv(output_csv, encoding="utf-8-sig")
    print("Existing review records loaded. Resuming previous progress.")
else:
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df["Review_Status"] = "Pending"
    print("Starting a new review.")

df = df.reset_index(drop=True)

# Ensure compatibility with existing files containing unreviewed records
if "Review_Status" not in df.columns:
    df["Review_Status"] = "Pending"

df["Review_Status"] = df["Review_Status"].fillna("Pending")

# ===============================
# Parse mass spectrometry data
# ===============================
def parse_list(value):
    if pd.isna(value):
        return []
    try:
        return ast.literal_eval(value) if isinstance(value, str) else value
    except (ValueError, SyntaxError):
        return []

# ===============================
# Identify pending records
# ===============================
pending_indices = df.index[df["Review_Status"] == "Pending"].tolist()
current_pos = [0]

# ===============================
# Plot mirror mass spectra
# ===============================
fig, ax = plt.subplots(figsize=(11, 6))
plt.subplots_adjust(bottom=0.22)

def draw_spectrum(pos):
    ax.clear()
    index = pending_indices[pos]
    row = df.iloc[index]

    precursor_mz = row["Precursor_mz"]
    sample_precursor_mz = row["m/z"]
    sample_mz = parse_list(row["MS2_mz"])
    sample_int = parse_list(row["MS2_Intensity"])
    reference = parse_list(row["reference_spectrum"])

    # Process sample spectrum
    sample = []
    for mz, intensity in zip(sample_mz, sample_int):
        try:
            sample.append((float(mz), float(intensity)))
        except (ValueError, TypeError):
            continue

    # Process reference spectrum
    ref = []
    for peak in reference:
        try:
            ref.append((float(peak[0]), float(peak[1])))
        except (ValueError, TypeError, IndexError):
            continue

    # Normalize both spectra to 100%
    if sample:
        max_int = max(x[1] for x in sample)
        if max_int > 0:
            sample = [(mz, intensity / max_int * 100) for mz, intensity in sample]

    if ref:
        max_int = max(x[1] for x in ref)
        if max_int > 0:
            ref = [(mz, intensity / max_int * 100) for mz, intensity in ref]

    # Plot sample spectrum
    if sample:
        ax.vlines(
            [x[0] for x in sample], 0, [x[1] for x in sample],
            color="#2878B5", linewidth=1.5, label="Sample"
        )

    # Plot reference spectrum
    if ref:
        ax.vlines(
            [x[0] for x in ref], 0, [-x[1] for x in ref],
            color="#E28E5C", linewidth=1.5, label="Reference"
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-120, 120)
    ax.set_xlabel("m/z", fontsize=11)
    ax.set_ylabel("Relative intensity (%)", fontsize=11)

    reviewed = len(df) - len(pending_indices) + pos + 1

    ax.set_title(
        f"Row {index + 1}/{len(df)} | "
        f"Progress: {reviewed}/{len(df)} | "
        f"Reference Precursor_mz: {precursor_mz} | "
        f"Sample m/z: {sample_precursor_mz}",
        fontsize=11
    )

    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="x", linestyle="--", alpha=0.2)
    fig.canvas.draw_idle()

# ===============================
# Save review progress
# ===============================
def save_progress():
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

# ===============================
# Button callbacks
# ===============================
def next_row():
    current_pos[0] += 1

    if current_pos[0] < len(pending_indices):
        draw_spectrum(current_pos[0])
    else:
        plt.close(fig)

def keep_row(event):
    index = pending_indices[current_pos[0]]
    df.at[index, "Review_Status"] = "Keep"
    save_progress()
    next_row()

def remove_row(event):
    index = pending_indices[current_pos[0]]
    df.at[index, "Review_Status"] = "Remove"
    save_progress()
    next_row()

# ===============================
# Create review buttons
# ===============================
ax_keep = plt.axes([0.32, 0.06, 0.15, 0.07])
ax_remove = plt.axes([0.53, 0.06, 0.15, 0.07])

btn_keep = Button(ax_keep, "Keep")
btn_remove = Button(ax_remove, "Remove")

btn_keep.on_clicked(keep_row)
btn_remove.on_clicked(remove_row)

# ===============================
# Start review
# ===============================
if len(pending_indices) > 0:
    print(f"Total rows: {len(df)}")
    print(f"Reviewed: {len(df) - len(pending_indices)}")
    print(f"Pending: {len(pending_indices)}")

    draw_spectrum(0)
    plt.show()
else:
    print("All records have been reviewed.")

# ===============================
# Save final results
# ===============================
save_progress()

df_keep = df[df["Review_Status"] == "Keep"].copy()
df_keep.to_csv(final_csv, index=False, encoding="utf-8-sig")

print("\nReview status summary:")
print(df["Review_Status"].value_counts())
print(f"\nFinal retained rows: {len(df_keep)}")
print(f"Review records: {output_csv}")
print(f"Final results: {final_csv}")