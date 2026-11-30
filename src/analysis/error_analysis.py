
from ultralytics import YOLO
from pathlib import Path
import torch

MODEL_PATH = (
    r"runs\segment\outputs\day05\yolo11n_seg_experiment\weights\best.pt"
)

DATA_YAML = (
    "datasets/processed/coco128-seg/data.yaml"
)

OUTPUT_DIR = "outputs/day12"


if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}"
    )

if not Path(DATA_YAML).exists():
    raise FileNotFoundError(
        f"Dataset YAML not found: {DATA_YAML}"
    )


model = YOLO(MODEL_PATH)

device = 0 if torch.cuda.is_available() else "cpu"

print("Evaluating model on test dataset...")
print("Device:", device)



metrics = model.val(
    data=DATA_YAML,
    split="test",
    imgsz=640,
    batch=4,
    device=device,
    workers=0,
    plots=True,
    save_json=True,
    project=OUTPUT_DIR,
    name="test_error_analysis",
    exist_ok=True
)



print("\n========== BOX METRICS ==========")

print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")



print("\n========== MASK METRICS ==========")

print(f"Precision: {metrics.seg.mp:.4f}")
print(f"Recall:    {metrics.seg.mr:.4f}")
print(f"mAP50:     {metrics.seg.map50:.4f}")
print(f"mAP50-95:  {metrics.seg.map:.4f}")

print("\nError analysis evaluation completed.")
print("Inspect the generated plots and prediction images.")
