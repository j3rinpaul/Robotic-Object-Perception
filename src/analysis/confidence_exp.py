
from ultralytics import YOLO
from pathlib import Path
import csv
import torch


MODEL_PATH = (
    r"runs\segment\outputs\day05\yolo11n_seg_experiment\weights\best.pt"
)

DATA_YAML = (
    "datasets/processed/coco128-seg/data.yaml"
)

OUTPUT_DIR = Path("outputs/day13")

THRESHOLDS = [0.10, 0.25, 0.50, 0.75]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {MODEL_PATH}"
    )

model = YOLO(MODEL_PATH)

device = 0 if torch.cuda.is_available() else "cpu"

print("Device:", device)



results = []

for conf in THRESHOLDS:

    print(f"\nEvaluating confidence: {conf}")

    metrics = model.val(
        data=DATA_YAML,
        split="val",
        imgsz=640,
        batch=4,
        device=device,
        workers=0,
        conf=conf,
        plots=False,
        project=str(OUTPUT_DIR),
        name=f"conf_{conf:.2f}",
        exist_ok=True
    )

    # Box metrics
    box_precision = metrics.box.mp
    box_recall = metrics.box.mr

    # Segmentation metrics
    seg_precision = metrics.seg.mp
    seg_recall = metrics.seg.mr

    # F1 calculation
    def calculate_f1(p, r):
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    box_f1 = calculate_f1(
        box_precision,
        box_recall
    )

    seg_f1 = calculate_f1(
        seg_precision,
        seg_recall
    )

    results.append({
        "confidence": conf,
        "box_precision": box_precision,
        "box_recall": box_recall,
        "box_f1": box_f1,
        "mask_precision": seg_precision,
        "mask_recall": seg_recall,
        "mask_f1": seg_f1
    })

    print(f"Mask Precision: {seg_precision:.4f}")
    print(f"Mask Recall:    {seg_recall:.4f}")
    print(f"Mask F1:        {seg_f1:.4f}")



csv_path = OUTPUT_DIR / "confidence_comparison.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\n========== FINAL COMPARISON ==========")

for row in results:
    print(
        f"Conf: {row['confidence']:.2f} | "
        f"Mask P: {row['mask_precision']:.4f} | "
        f"Mask R: {row['mask_recall']:.4f} | "
        f"Mask F1: {row['mask_f1']:.4f}"
    )

best = max(results, key=lambda x: x["mask_f1"])

print("\nBest threshold by aggregate mask F1:")
print("Confidence:", best["confidence"])
print("Mask F1:", round(best["mask_f1"], 4))
