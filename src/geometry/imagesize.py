
from pathlib import Path
import cv2

IMAGE_DIR = Path("datasets/calibration")

for image_path in sorted(IMAGE_DIR.iterdir()):

    if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot read:", image_path.name)
        continue

    height, width = image.shape[:2]

    print(
        f"{image_path.name:30s} "
        f"Width: {width:5d} "
        f"Height: {height:5d}"
    )
