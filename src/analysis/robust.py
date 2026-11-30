from pathlib import Path
import cv2
import csv
import numpy as np

from ultralytics import YOLO



MODEL_PATH = (
    r"runs\segment\outputs\day05\yolo11n_seg_experiment\weights\best.pt"
)

TEST_DIR = Path("datasets/processed/coco128-seg/images/test/train2017")

OUTPUT_DIR = Path("outputs/day11")

IMAGE_OUTPUT = OUTPUT_DIR / "images"
PREDICTION_OUTPUT = OUTPUT_DIR / "predictions"

IMAGE_OUTPUT.mkdir(parents=True, exist_ok=True)
PREDICTION_OUTPUT.mkdir(parents=True, exist_ok=True)



model = YOLO(MODEL_PATH)




def change_brightness(image, factor):

    result = image.astype(np.float32) * factor #convert every channel to 32 bit float and allowing to go beyond 255

    return np.clip(result, 0, 255).astype(np.uint8) #bring back the values above 255 to 255


def change_contrast(image, factor):

    mean = np.mean(image, axis=(0, 1), keepdims=True) #calculate mean across both axes and keeps the output same

    result = (image.astype(np.float32) - mean) * factor + mean

    return np.clip(result, 0, 255).astype(np.uint8)


def apply_blur(image):

    return cv2.GaussianBlur(
        image,
        (7, 7),
        0
    )


def reduce_resolution(image):

    height, width = image.shape[:2] #eg: 160,000 pixels

    small = cv2.resize(
        image,
        (width // 4, height // 4) #changes the sixe to much smaller one eg:10,000 pxs
    )

    return cv2.resize( #bring the small image of 10,000 pixel back to the orginal image size of 160,000 pxs but the image quality remains the same
        small,
        (width, height)
    )




transformations = {

    "original": lambda img: img,

    "dark": lambda img: change_brightness(img, 0.5),

    "bright": lambda img: change_brightness(img, 1.5),

    "low_contrast": lambda img: change_contrast(img, 0.5),

    "high_contrast": lambda img: change_contrast(img, 1.5),

    "blur": apply_blur,

    "low_resolution": reduce_resolution

}




results = []

image_paths = list(TEST_DIR.glob("*.*"))

for image_path in image_paths:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    for condition, transform in transformations.items():

        modified_image = transform(image)

        # Save transformed input
        image_dir = IMAGE_OUTPUT / condition
        image_dir.mkdir(parents=True, exist_ok=True)

        modified_path = image_dir / image_path.name

        cv2.imwrite(
            str(modified_path),
            modified_image
        )

        # Run prediction
        prediction = model.predict(
            source=modified_image,
            conf=0.25,
            imgsz=640,
            verbose=False
        )[0]

        # Count detections
        detection_count = (
            len(prediction.boxes)
            if prediction.boxes is not None
            else 0
        )

        # Average confidence
        if detection_count > 0:

            avg_confidence = float(
                prediction.boxes.conf.mean().item()
            )

        else:

            avg_confidence = 0.0

        # Save prediction visualization
        annotated = prediction.plot()

        prediction_dir = PREDICTION_OUTPUT / condition
        prediction_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(prediction_dir / image_path.name),
            annotated
        )

        results.append({

            "image": image_path.name,
            "condition": condition,
            "detections": detection_count,
            "average_confidence": avg_confidence

        })

        print(
            f"{image_path.name} | "
            f"{condition} | "
            f"Detections: {detection_count} | "
            f"Confidence: {avg_confidence:.3f}"
        )




csv_path = OUTPUT_DIR / "robustness_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image",
            "condition",
            "detections",
            "average_confidence"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print("\nRobustness experiment completed!")
print("Results saved:", csv_path)