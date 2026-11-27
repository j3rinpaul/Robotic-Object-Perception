
from ultralytics import YOLO
from pathlib import Path

PRETRAINED = "yolo11n-seg.pt"

FINETUNED = (
    r"runs/segment/outputs/day05/yolo11n_seg_experiment/weights/best.pt"
)

IMAGE_DIR = r"datasets\test_images"

OUTPUT_DIR = Path("outputs/day08/predictions")

models = {
    "pretrained": YOLO(PRETRAINED),
    "finetuned": YOLO(FINETUNED)
}

for model_name, model in models.items():

    model.predict(
        source=IMAGE_DIR,
        conf=0.25,
        imgsz=640,
        save=True,
        project=str(OUTPUT_DIR),
        name=model_name,
        exist_ok=True
    )

    print(f"Finished predictions: {model_name}")
