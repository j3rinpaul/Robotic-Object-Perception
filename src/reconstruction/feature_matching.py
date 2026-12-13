
from pathlib import Path
import cv2

# Project paths
ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "datasets" / "sfm" / "images"
OUTPUT_DIR = ROOT / "outputs" / "day22" / "matches"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load images
image_paths = sorted(
    list(IMAGE_DIR.glob("*.jpg")) +
    list(IMAGE_DIR.glob("*.png"))
)

if len(image_paths) < 2:
    raise RuntimeError("At least two images are required.")

print("Number of images:", len(image_paths))

# SIFT feature detector
sift = cv2.SIFT_create(nfeatures=3000)

# SIFT descriptors use L2 distance
matcher = cv2.BFMatcher(cv2.NORM_L2)

# Extract features from every image
features = []

for path in image_paths:
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Could not load {path}")

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    keypoints, descriptors = sift.detectAndCompute(
        gray, None
    )

    features.append({
        "image": image,
        "keypoints": keypoints,
        "descriptors": descriptors
    })

    print(
        path.name,
        "keypoints:",
        len(keypoints)
    )

# Match consecutive image pairs
for i in range(len(features) - 1):

    f1 = features[i]
    f2 = features[i + 1]

    desc1 = f1["descriptors"]
    desc2 = f2["descriptors"]

    if desc1 is None or desc2 is None:
        print("No descriptors for pair", i)
        continue

    raw_matches = matcher.knnMatch(
        desc1,
        desc2,
        k=2
    )

    # Lowe ratio test
    good_matches = []

    for pair in raw_matches:
        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    print(
        image_paths[i].name,
        "->",
        image_paths[i + 1].name,
        "good matches:",
        len(good_matches)
    )

    # Visualise matches
    match_image = cv2.drawMatches(
        f1["image"],
        f1["keypoints"],
        f2["image"],
        f2["keypoints"],
        good_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    output_path = (
        OUTPUT_DIR /
        f"pair_{i + 1}_{i + 2}.jpg"
    )

    cv2.imwrite(
        str(output_path),
        match_image
    )

print("Feature matching completed.")
