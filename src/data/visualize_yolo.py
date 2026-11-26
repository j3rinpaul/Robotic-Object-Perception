
from pathlib import Path
import cv2
import numpy as np

image_path = Path("datasets/raw/coco128-seg/images/train2017")
label_path = Path("datasets/raw/coco128-seg/labels/train2017")

image_file = next(image_path.glob("*.jpg"))

image = cv2.imread(str(image_file))
height, width = image.shape[:2]

label_file = label_path / f"{image_file.stem}.txt"

with open(label_file, "r") as file:
    lines = file.readlines()

for line in lines:
    values = list(map(float, line.strip().split()))

    class_id = int(values[0])
    coords = values[1:]

    points = []

    for i in range(0, len(coords), 2):
        x = int(coords[i] * width)
        y = int(coords[i + 1] * height)

        points.append([x, y])

    polygon = np.array(points, dtype=np.int32)

    cv2.polylines(
        image,
        [polygon],
        isClosed=True,
        color=(0, 255, 0),
        thickness=2
    )

cv2.imshow("YOLO Segmentation Labels", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
