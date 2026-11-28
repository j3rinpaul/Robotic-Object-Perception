
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Change this to the actual results.csv location
RESULTS_CSV = Path(
    r"runs\segment\outputs\day09\augmented\results.csv"
)

OUTPUT_DIR = Path("outputs/day10/analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not RESULTS_CSV.exists():
    raise FileNotFoundError(
        f"Cannot find: {RESULTS_CSV}"
    )

df = pd.read_csv(RESULTS_CSV)

# Remove accidental whitespace from column names
df.columns = df.columns.str.strip()

print("\nAvailable columns:")
for column in df.columns:
    print(column)

# --------------------------------
# Plot training and validation loss
# --------------------------------

loss_types = [
    "box_loss",
    "seg_loss",
    "cls_loss",
    "dfl_loss"
]

for loss in loss_types:

    train_col = f"train/{loss}"
    val_col = f"val/{loss}"

    if train_col not in df.columns:
        continue

    plt.figure(figsize=(8, 5))

    plt.plot(
        df.index + 1,
        df[train_col],
        label="Training"
    )

    if val_col in df.columns:
        plt.plot(
            df.index + 1,
            df[val_col],
            label="Validation"
        )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{loss} over epochs")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        OUTPUT_DIR / f"{loss}_curve.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------
# Plot mask evaluation metrics
# --------------------------------

mask_metrics = [
    "metrics/precision(M)",
    "metrics/recall(M)",
    "metrics/mAP50(M)",
    "metrics/mAP50-95(M)"
]

available_metrics = [
    col for col in mask_metrics
    if col in df.columns
]

if available_metrics:

    plt.figure(figsize=(9, 5))

    for metric in available_metrics:
        plt.plot(
            df.index + 1,
            df[metric],
            label=metric
        )

    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.title("Segmentation metrics over epochs")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        OUTPUT_DIR / "mask_metrics.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

print("\nAnalysis complete.")
print("Plots saved to:", OUTPUT_DIR)
