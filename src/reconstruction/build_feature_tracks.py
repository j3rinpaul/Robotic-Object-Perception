
from pathlib import Path
import csv

import cv2
import numpy as np




ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "datasets" / "sfm" / "images"
OUTPUT_DIR = ROOT / "outputs" / "day23"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Disjoint Set Union (Union-Find)
# --------------------------------------------------

class FeatureTracks:

    def __init__(self):
        self.parent = {}
        self.rank = {}
        self.image_ids = {}

    def add(self, node):
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0

            # Each initial component contains one image.
            self.image_ids[node] = {node[0]}

    def find(self, node):
        if self.parent[node] != node:
            self.parent[node] = self.find(
                self.parent[node]
            )

        return self.parent[node]

    def union(self, node_a, node_b):

        root_a = self.find(node_a)
        root_b = self.find(node_b)

        if root_a == root_b:
            return False

        # A track cannot contain two observations
        # from the same image.
        if self.image_ids[root_a] & self.image_ids[root_b]:
            return False

        # Union by rank.
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        self.image_ids[root_a] |= self.image_ids[root_b]

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1

        return True

    def get_tracks(self):

        components = {}

        for node in self.parent:
            root = self.find(node)

            components.setdefault(root, []).append(node)

        return [
            observations
            for observations in components.values()
            if len(observations) >= 2
        ]


# --------------------------------------------------
# 3. Load images
# --------------------------------------------------

image_paths = sorted(
    list(IMAGE_DIR.glob("*.jpg")) +
    list(IMAGE_DIR.glob("*.jpeg")) +
    list(IMAGE_DIR.glob("*.png"))
)

if len(image_paths) < 3:
    raise RuntimeError(
        "Please provide at least 3 overlapping images."
    )

images = []

for path in image_paths:

    image = cv2.imread(str(path))

    if image is None:
        print("Could not read:", path)
        continue

    images.append((path.name, image))

if len(images) < 3:
    raise RuntimeError("Not enough readable images.")


print("Number of images:", len(images))


# --------------------------------------------------
# 4. Extract SIFT features
# --------------------------------------------------

sift = cv2.SIFT_create(nfeatures=3000)

keypoints_list = []
descriptors_list = []

count = 0
for name, image in images:

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    keypoints, descriptors = sift.detectAndCompute(
        gray,
        None
    )
    

    if descriptors is None:
        raise RuntimeError(
            f"No SIFT descriptors found in {name}"
        )

    keypoints_list.append(keypoints)
    descriptors_list.append(descriptors)

    print(
        f"{name}: {len(keypoints)} keypoints"
    )


# --------------------------------------------------
# 5. Match consecutive image pairs
# --------------------------------------------------

matcher = cv2.BFMatcher(cv2.NORM_L2)

tracks = FeatureTracks()

# Add every keypoint as a node.
# Node = (image_index, keypoint_index)

#keypoints have 5 elements which is the entire keypoints of the image

for image_idx, keypoints in enumerate(keypoints_list):

    for kp_idx in range(len(keypoints)):
        
        #successfully created added to a disjoint set for all images
        #each image is a seperate set
        tracks.add((image_idx, kp_idx))
        
        

#match 2 adjacent images 
for image_idx in range(len(images) - 1):

    desc1 = descriptors_list[image_idx]
    desc2 = descriptors_list[image_idx + 1]

    kp1 = keypoints_list[image_idx]
    kp2 = keypoints_list[image_idx + 1]

    # KNN matching
    knn_matches = matcher.knnMatch(
        desc1,
        desc2,
        k=2
    )

    # Lowe ratio test
    good_matches = []

    for pair in knn_matches:

        if len(pair) < 2:
            continue

        m, n = pair

        #lowe ratio test
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    print(
        f"\nPair {image_idx + 1} -> "
        f"{image_idx + 2}"
    )

    print("Ratio-test matches:", len(good_matches))

    if len(good_matches) < 8:
        print("Not enough matches for Fundamental Matrix.")
        continue

    # Convert keypoint matches into pixel coordinates.
    points1 = np.float32([
        kp1[m.queryIdx].pt
        for m in good_matches
    ])

    points2 = np.float32([
        kp2[m.trainIdx].pt
        for m in good_matches
    ])

    # Geometric verification using RANSAC.
    F, inlier_mask = cv2.findFundamentalMat(
        points1,
        points2,
        cv2.FM_RANSAC,
        1.0,
        0.999
    )

    if F is None or inlier_mask is None:
        print("Fundamental Matrix estimation failed.")
        continue

    inlier_mask = inlier_mask.ravel().astype(bool)

    inlier_matches = [
        match
        for match, is_inlier
        in zip(good_matches, inlier_mask)
        if is_inlier
    ]

    print("RANSAC inliers:", len(inlier_matches))

    # Visualise geometrically verified matches.
    match_image = cv2.drawMatches(
        images[image_idx][1],
        kp1,
        images[image_idx + 1][1],
        kp2,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    match_output = (
        OUTPUT_DIR /
        f"matches_{image_idx + 1}_{image_idx + 2}.jpg"
    )

    cv2.imwrite(str(match_output), match_image)

    # Connect only geometrically verified observations.
    for match in inlier_matches:

        node1 = (
            image_idx,
            match.queryIdx
        )

        node2 = (
            image_idx + 1,
            match.trainIdx
        )

        tracks.union(node1, node2)


# --------------------------------------------------
# 6. Collect feature tracks
# --------------------------------------------------

all_tracks = tracks.get_tracks()

# Keep tracks observed in at least 2 images.
# Also report the stricter 3-image subset.
tracks_3plus = [
    track for track in all_tracks
    if len(track) >= 3
]

print("\nTotal tracks (2+ images):", len(all_tracks))
print("Tracks in 3+ images:", len(tracks_3plus))


# --------------------------------------------------
# 7. Save feature track observations
# --------------------------------------------------

csv_path = OUTPUT_DIR / "feature_tracks.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "track_id",
        "image_index",
        "image_name",
        "keypoint_index",
        "x",
        "y"
    ])

    for track_id, track in enumerate(all_tracks):

        for image_idx, kp_idx in sorted(track):

            x, y = keypoints_list[image_idx][kp_idx].pt

            writer.writerow([
                track_id,
                image_idx,
                images[image_idx][0],
                kp_idx,
                x,
                y
            ])


# --------------------------------------------------
# 8. Save summary
# --------------------------------------------------

summary_path = OUTPUT_DIR / "track_summary.txt"

with open(summary_path, "w") as file:

    file.write(f"Images: {len(images)}\n")
    file.write(f"Tracks (2+ observations): {len(all_tracks)}\n")
    file.write(f"Tracks (3+ observations): {len(tracks_3plus)}\n")

    for track_id, track in enumerate(all_tracks):

        file.write(
            f"Track {track_id}: "
            f"{len(track)} observations\n"
        )


print("\nFeature tracking completed.")
print("CSV:", csv_path)
print("Summary:", summary_path)
print("Output directory:", OUTPUT_DIR)
