
from ultralytics import YOLO
import csv
from pathlib import Path

DATA_YAML = "datasets/processed/coco128-seg/data.yaml"

MODELS = {
    "baseline": r"runs\segment\outputs\day09\baseline\weights\best.pt",
    "augmented": r"runs\segment\outputs\day09\augmented\weights\best.pt"
}

OUTPUT_DIR = Path("outputs/day09/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(name, checkpoint):

    if not Path(checkpoint).exists():
        raise FileNotFoundError(checkpoint)

    model = YOLO(checkpoint)

    metrics = model.val(
        data=DATA_YAML,
        split="val",
        imgsz=640,
        batch=4,
        workers=0,
        plots=True,
        project=str(OUTPUT_DIR),
        name=name,
        exist_ok=True
    )

    return {
        "experiment": name,
        "box_precision": float(metrics.box.mp),
        "box_recall": float(metrics.box.mr),
        "box_map50": float(metrics.box.map50),
        "box_map50_95": float(metrics.box.map),
        "mask_precision": float(metrics.seg.mp),
        "mask_recall": float(metrics.seg.mr),
        "mask_map50": float(metrics.seg.map50),
        "mask_map50_95": float(metrics.seg.map)
    }


def main():

    results = []

    for name, checkpoint in MODELS.items():
        results.append(evaluate(name, checkpoint))

    csv_path = OUTPUT_DIR / "augmentation_comparison.csv"

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    for row in results:
        print("\n", row["experiment"])

        for key, value in row.items():
            if key != "experiment":
                print(f"{key}: {value:.4f}")

    print("\nSaved:", csv_path)


if __name__ == "__main__":
    main()
