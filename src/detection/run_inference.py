import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source=r"datasets\test_images\images.jpg",
    conf = 0.90,
    save=False
)
for result in results:

    print("\nDetected objects:")

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()

        print({
            "class": model.names[class_id],
            "confidence": round(confidence, 3),
            "bbox_xyxy": [round(x, 2) for x in bbox]
        })
    print(result.boxes)
    # Generate annotated image
    annotated = result.plot()

    # Save output
    output_path = "outputs/day02/predictions.jpg"

    cv2.imwrite(output_path, annotated)

    print(f"Saved visualization: {output_path}")
