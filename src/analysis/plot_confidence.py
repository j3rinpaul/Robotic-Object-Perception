
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "outputs/day13/confidence_comparison.csv"
)

plt.figure(figsize=(9, 5))

plt.plot(
    df["confidence"],
    df["mask_precision"],
    marker="o",
    label="Mask Precision"
)

plt.plot(
    df["confidence"],
    df["mask_recall"],
    marker="o",
    label="Mask Recall"
)

plt.plot(
    df["confidence"],
    df["mask_f1"],
    marker="o",
    label="Mask F1"
)

plt.xlabel("Confidence Threshold")
plt.ylabel("Score")

plt.title("Segmentation Metrics vs Confidence")

plt.xticks(df["confidence"])
plt.grid(True)
plt.legend()

plt.savefig(
    "outputs/day13/confidence_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
