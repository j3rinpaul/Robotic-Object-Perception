
from pathlib import Path

label_dir = Path(r"datasets\raw\coco128-seg\labels\train2017")

for label_file in label_dir.glob("*.txt"):

    print(f"\nFile: {label_file.name}")

    with open(label_file, "r") as file:
        lines = file.readlines()

    for line in lines:
        values = list(map(float, line.strip().split()))

        class_id = int(values[0])
        coordinates = values[1:]

        if len(coordinates) < 6 or len(coordinates) % 2 != 0:
            print("Invalid polygon:", label_file.name)
            continue

        if not all(0 <= x <= 1 for x in coordinates):
            print("Coordinates outside normalized range")

        print("Class ID:", class_id)
        print("Polygon points:", len(coordinates) // 2)

print("\nInspection completed.")
