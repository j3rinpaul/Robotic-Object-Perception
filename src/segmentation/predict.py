
from ultralytics import YOLO
from pathlib import Path
import cv2

# 1. Load your trained model
MODEL_PATH = (
    r"runs\segment\outputs\day05\yolo11n_seg_experiment\weights\best.pt"
)

model = YOLO(MODEL_PATH)

# 2. Select a new image
IMAGE_PATH = "datasets/test_images/images.jpg"

# 3. Run inference
results = model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    imgsz=640,
    save=False,
    verbose=True
)

# 4. Process predictions
for result in results:

    print("\nDetected objects:")

    if result.boxes is not None:
        for i, box in enumerate(result.boxes):

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            coordinates = box.xyxy[0].tolist()

            print(f"Object: {class_name}")
            print(f"Confidence: {confidence:.3f}")
            print(f"Bounding box: {coordinates}")

            # Corresponding instance segmentation mask
            if result.masks is not None:
                mask = result.masks.data[i].cpu().numpy()

                print("Mask shape:", mask.shape)

    # 5. Save visualized predictions
    output = result.plot()

    output_dir = Path("outputs/day06/predictions")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "prediction.jpg"

    cv2.imwrite(str(output_path), output)

    print("\nSaved prediction to:", output_path)
