from pathlib import Path

ROOT = Path("datasets/raw/coco128-seg")

print("RAW DATASET:", ROOT.resolve())
print("\nFolder structure:")

for path in sorted(ROOT.rglob("*")):
    if path.is_dir():
        print("[DIR] ", path.relative_to(ROOT))
    else:
        print("[FILE]", path.relative_to(ROOT))

print("\nImage files:")
images = [
    p for p in ROOT.rglob("*")
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]
print("Total images:", len(images))

print("\nLabel files:")
labels = list(ROOT.rglob("*.txt"))
print("Total TXT files:", len(labels))