
from ultralytics import YOLO
from pathlib import Path
import torch

# --------------------------------
# CONFIGURATION
# --------------------------------

DATA_YAML = "datasets/processed/coco128-seg/data.yaml"

BASE_MODEL = "yolo11n-seg.pt"

EPOCHS = 20
IMAGE_SIZE = 640
BATCH_SIZE = 4

OUTPUT_DIR = "outputs/day09"

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def augmentation_exp(name, augmentation):

    print(f"\nStarting experiment: {name}")

    model = YOLO(BASE_MODEL)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=0,
        patience=5,

        project=OUTPUT_DIR,
        name=name,
        exist_ok=True,

        
        fliplr=0.5 if augmentation else 0.0,
        flipud=0.0,
        degrees=10.0 if augmentation else 0.0,
        translate=0.1 if augmentation else 0.0,
        scale=0.3 if augmentation else 0.0,

        hsv_h=0.015 if augmentation else 0.0,
        hsv_s=0.5 if augmentation else 0.0,
        hsv_v=0.3 if augmentation else 0.0,

        mosaic=1.0 if augmentation else 0.0,
        mixup=0.0,

        plots=True
    )

    print(f"Completed: {name}")

    return results


def main():

    print("Device:", DEVICE)

    # Experiment A: baseline
    augmentation_exp(
        name="baseline",
        augmentation=False
    )

    augmentation_exp(
        name="augmented",
        augmentation=True
    )


if __name__ == "__main__":
    main()
