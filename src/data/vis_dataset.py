
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

ROOT = Path("datasets/processed/coco128-seg")

split = "train"

image_dir = ROOT / "images" / split
label_dir = ROOT / "labels" / split

images = list(image_dir.rglob("*.jpg"))

if not images:
    raise RuntimeError("No JPG images found.")

random.seed(42)
samples = random.sample(images, min(6, len(images)))

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, image_path in zip(axes.flat, samples):

    relative = image_path.relative_to(image_dir)
    label_path = (label_dir / relative).with_suffix(".txt")

    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]

    if label_path.exists():

        lines = label_path.read_text().splitlines()

        for line in lines:

            if not line.strip():
                continue

            values = list(map(float, line.split()))

            class_id = int(values[0])
            coordinates = values[1:]

            points = []

            for i in range(0, len(coordinates), 2):

                x = int(coordinates[i] * width)
                y = int(coordinates[i + 1] * height)

                points.append([x, y])

            if len(points) >= 3:
                points = __import__("numpy").array(points)
                cv2.polylines(
                    image,
                    [points],
                    isClosed=True,
                    color=(0, 255, 0),
                    thickness=2
                )

    ax.imshow(image)
    ax.set_title(image_path.name)
    ax.axis("off")

plt.tight_layout()
plt.show()
