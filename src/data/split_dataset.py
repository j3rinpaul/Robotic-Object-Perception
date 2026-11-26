
from pathlib import Path
import random
import shutil
import yaml


RAW_DIR = Path("datasets/raw/coco128-seg")
OUTPUT_DIR = Path("datasets/processed/coco128-seg")

IMAGE_DIR = RAW_DIR / "images"
LABEL_DIR = RAW_DIR / "labels"

SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

if not LABEL_DIR.exists():
    raise FileNotFoundError(f"Label directory not found: {LABEL_DIR}")

if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-9:
    raise ValueError("Split ratios must add up to 1.0")




image_extensions = {".jpg", ".jpeg", ".png"}

image_files = [
    p for p in IMAGE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in image_extensions
]

label_files = [
    p for p in LABEL_DIR.rglob("*.txt")
    if p.is_file()
]



label_map = {
    p.relative_to(LABEL_DIR).with_suffix("").as_posix(): p
    for p in label_files
}

pairs = []
missing_labels = []

for image_path in image_files:

    relative_key = (
        image_path.relative_to(IMAGE_DIR)
        .with_suffix("")
        .as_posix()
    )

    label_path = label_map.get(relative_key)

    if label_path is None:
        missing_labels.append(image_path)
        continue

    pairs.append((image_path, label_path))



print("\nDATASET INSPECTION")
print("---------------------------")
print("Total images:", len(image_files))
print("Total labels:", len(label_files))
print("Matched pairs:", len(pairs))
print("Images without labels:", len(missing_labels))

#i have confirmed it is a background image - so we create an empty file
for image_path in missing_labels:

    label_path = (
        LABEL_DIR /
        image_path.relative_to(IMAGE_DIR).with_suffix(".txt")
    )

    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.touch()

    pairs.append((image_path, label_path))

print("Background images added:", len(missing_labels))

unmatched_labels = len(label_files) - len(pairs)

if unmatched_labels:
    raise ValueError(
        f"{unmatched_labels} label files have no matching image. "
        "Check the dataset before splitting."
    )

if not pairs:
    raise ValueError("No matching image-label pairs found.")


random.Random(SEED).shuffle(pairs)

total = len(pairs)

train_count = int(total * TRAIN_RATIO)
val_count = int(total * VAL_RATIO)

train_pairs = pairs[:train_count]

val_pairs = pairs[
    train_count:train_count + val_count
]

test_pairs = pairs[
    train_count + val_count:
]

splits = {
    "train": train_pairs,
    "val": val_pairs,
    "test": test_pairs
}



for split_name in splits:

    (OUTPUT_DIR / "images" / split_name).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "labels" / split_name).mkdir(
        parents=True, exist_ok=True
    )



for split_name, split_pairs in splits.items():

    for image_path, label_path in split_pairs:

        # Preserve subfolder structure, if present.
        image_relative = image_path.relative_to(IMAGE_DIR)
        label_relative = label_path.relative_to(LABEL_DIR)

        destination_image = (
            OUTPUT_DIR / "images" / split_name / image_relative
        )

        destination_label = (
            OUTPUT_DIR / "labels" / split_name / label_relative
        )

        destination_image.parent.mkdir(
            parents=True, exist_ok=True
        )

        destination_label.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.copy2(image_path, destination_image)
        shutil.copy2(label_path, destination_label)



source_yaml = RAW_DIR / "data.yaml"

if not source_yaml.exists():
    raise FileNotFoundError(
        "Original data.yaml not found. "
        "Please provide the class names before generating "
        "the training configuration."
    )

with open(source_yaml, "r", encoding="utf-8") as file:
    original_config = yaml.safe_load(file)

if not isinstance(original_config, dict) or "names" not in original_config:
    raise ValueError(
        "The original data.yaml must contain a 'names' field."
    )

new_config = {
    "path": OUTPUT_DIR.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": original_config["names"]
}

with open(OUTPUT_DIR / "data.yaml", "w", encoding="utf-8") as file:
    yaml.safe_dump(
        new_config,
        file,
        sort_keys=False,
        allow_unicode=True
    )



print("\nDATASET SPLIT COMPLETED")
print("---------------------------")

for split_name, split_pairs in splits.items():
    print(f"{split_name}: {len(split_pairs)} images")

print("\nOutput directory:", OUTPUT_DIR.resolve())
print("Configuration:", OUTPUT_DIR / "data.yaml")
