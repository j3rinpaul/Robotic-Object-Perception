
from pathlib import Path

ROOT = Path("datasets/processed/coco128-seg")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

total_errors = 0

for split in ["train", "val", "test"]:

    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    images = [
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = list(label_dir.rglob("*.txt"))

    image_map = {
        p.relative_to(image_dir).with_suffix("").as_posix()
        for p in images
    }

    label_map = {
        p.relative_to(label_dir).with_suffix("").as_posix()
        for p in labels
    }

    missing_labels = image_map - label_map
    extra_labels = label_map - image_map

    print(f"\n{split.upper()} DATASET")
    print("-------------------------")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Extra labels:", len(extra_labels))

    if missing_labels or extra_labels:
        total_errors += len(missing_labels) + len(extra_labels)

    # Check that every non-empty label line is numeric
    for label in labels:
        for line_number, line in enumerate(
            label.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue

            try:
                values = [float(x) for x in line.split()]

                if len(values) < 7 or (len(values) - 1) % 2 != 0:
                    raise ValueError("Invalid segmentation polygon length")

                if not values[0].is_integer():
                    raise ValueError("Class ID must be an integer")

                if not all(0 <= x <= 1 for x in values[1:]):
                    raise ValueError("Coordinates must be normalized")

            except ValueError as error:
                print(
                    f"Invalid annotation: {label}, "
                    f"line {line_number}: {error}"
                )
                total_errors += 1

print("\nFINAL RESULT")
print("-------------------------")

if total_errors == 0:
    print("No structural or annotation-format errors found.")
else:
    print("Total errors:", total_errors)
