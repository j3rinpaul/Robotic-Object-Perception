
from pathlib import Path
import shutil

ROOT = Path("datasets/raw/coco128-seg")

IMAGE_DIR = ROOT / "images"
LABEL_DIR = ROOT / "labels"

BACKUP_DIR = ROOT / "unmatched_labels"

image_extensions = {".jpg", ".jpeg", ".png"}

# Collect all image IDs
image_keys = {
    p.relative_to(IMAGE_DIR).with_suffix("").as_posix()
    for p in IMAGE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in image_extensions
}

# Collect all label files
label_files = list(LABEL_DIR.rglob("*.txt"))

# Find labels without corresponding images
unmatched = []

for label_path in label_files:

    key = label_path.relative_to(LABEL_DIR).with_suffix("").as_posix()

    if key not in image_keys:
        unmatched.append(label_path)

print("Unmatched labels:", len(unmatched))

if not unmatched:
    print("No cleanup required.")
    raise SystemExit

BACKUP_DIR.mkdir(parents=True, exist_ok=True)

# Move unmatched labels to backup
for label_path in unmatched:

    destination = BACKUP_DIR / label_path.name

    # Avoid accidentally overwriting an existing backup
    if destination.exists():
        raise FileExistsError(f"Backup already exists: {destination}")

    shutil.move(str(label_path), str(destination))

    print("Moved:", label_path.name)

print("\nCleanup completed.")
print("Backup location:", BACKUP_DIR.resolve())
