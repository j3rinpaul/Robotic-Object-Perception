
from pathlib import Path
from ultralytics import YOLO
import csv



DATA_YAML = "datasets/processed/coco128-seg/data.yaml"

PRETRAINED_MODEL = "yolo11n-seg.pt"

# Change this to the actual location of your best.pt
FINETUNED_MODEL = (
    r"runs\segment\outputs\day05\yolo11n_seg_experiment\weights\best.pt"
)

OUTPUT_DIR = Path("outputs/day08/model_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model_path, model_name):

    print(f"\nEvaluating: {model_name}")
    print(f"Checkpoint: {model_path}")

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model = YOLO(model_path)

    metrics = model.val(
        data=DATA_YAML,
        split="val",
        imgsz=640,
        batch=4,
        workers=0,
        plots=True,
        project=str(OUTPUT_DIR),
        name=model_name,
        exist_ok=True
    )

    return {
        "model": model_name,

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

    
    results.append(
        evaluate_model(
            PRETRAINED_MODEL,
            "pretrained"
        )
    )

    
    results.append(
        evaluate_model(
            FINETUNED_MODEL,
            "finetuned"
        )
    )

   
    csv_path = OUTPUT_DIR / "comparison.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========== MODEL COMPARISON ==========")

    for result in results:

        print(f"\n{result['model'].upper()}")

        for key, value in result.items():

            if key != "model":
                print(f"{key}: {value:.4f}")

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
