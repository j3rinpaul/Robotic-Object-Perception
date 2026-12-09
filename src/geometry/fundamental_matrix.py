
import cv2
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

IMAGE1_PATH = Path("datasets/feature_matching/20261205_091730.jpg")
IMAGE2_PATH = Path("datasets/feature_matching/20261205_091726.jpg")

OUTPUT_DIR = Path("outputs/day19")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RATIO_THRESHOLD = 0.75
RANSAC_THRESHOLD = 3.0



img1 = cv2.imread(IMAGE1_PATH)
img2 = cv2.imread(IMAGE2_PATH)

if img1 is None or img2 is None:
    raise FileNotFoundError("Could not load input images")

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)



sift = cv2.SIFT_create(nfeatures=2000)

kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)

print("Keypoints image 1:", len(kp1))
print("Keypoints image 2:", len(kp2))

if des1 is None or des2 is None:
    raise RuntimeError("No descriptors found")

# --------------------------------------------------
# 4. Match descriptors
# --------------------------------------------------

matcher = cv2.BFMatcher(cv2.NORM_L2)

matches = matcher.knnMatch(des1, des2, k=2)

good_matches = []

for pair in matches:
    if len(pair) < 2:
        continue

    m, n = pair

    if m.distance < RATIO_THRESHOLD * n.distance:
        good_matches.append(m)

print("Matches after ratio test:", len(good_matches))

if len(good_matches) < 8:
    raise RuntimeError("Not enough matches to estimate F")



points1 = np.float32([
    kp1[m.queryIdx].pt for m in good_matches
])

points2 = np.float32([
    kp2[m.trainIdx].pt for m in good_matches
])



calibration_path = Path("outputs/day16/camera_calibration.npz")

if calibration_path.exists():

    calibration = np.load(calibration_path)

    K = calibration["K"]
    dist = calibration["dist"]

    
    points1 = cv2.undistortPoints(
        points1.reshape(-1, 1, 2),
        K,
        dist,
        P=K
    ).reshape(-1, 2)

    points2 = cv2.undistortPoints(
        points2.reshape(-1, 1, 2),
        K,
        dist,
        P=K
    ).reshape(-1, 2)

    print("Matched points undistorted using calibration.")

else:
    print("Calibration not found. Using original pixel coordinates.")


F, mask = cv2.findFundamentalMat(
    points1,
    points2,
    cv2.FM_RANSAC,
    RANSAC_THRESHOLD,
    0.99
)

if F is None or mask is None:
    raise RuntimeError("Fundamental Matrix estimation failed")

if F.shape != (3, 3):
    raise RuntimeError("Unexpected Fundamental Matrix shape")


mask = mask.ravel().astype(bool)

inlier_matches = [
    m for m, keep in zip(good_matches, mask) if keep
]

outlier_matches = [
    m for m, keep in zip(good_matches, mask) if not keep
]

inlier_points1 = points1[mask]
inlier_points2 = points2[mask]

print("\nFundamental Matrix:")
print(F)

print("\nTotal good matches:", len(good_matches))
print("RANSAC inliers:", len(inlier_matches))
print("RANSAC outliers:", len(outlier_matches))

inlier_ratio = len(inlier_matches) / len(good_matches)

print(f"Inlier ratio: {inlier_ratio:.2%}")


before = cv2.drawMatches(
    img1, kp1,
    img2, kp2,
    good_matches,
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

after = cv2.drawMatches(
    img1, kp1,
    img2, kp2,
    inlier_matches,
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.imwrite(str(OUTPUT_DIR / "matches_before_ransac.jpg"), before)
cv2.imwrite(str(OUTPUT_DIR / "matches_after_ransac.jpg"), after)



lines2 = cv2.computeCorrespondEpilines(
    inlier_points1.reshape(-1, 1, 2),
    1,
    F
).reshape(-1, 3)


lines1 = cv2.computeCorrespondEpilines(
    inlier_points2.reshape(-1, 1, 2),
    2,
    F
).reshape(-1, 3)


def draw_epilines(image, lines, points):
    result = image.copy()
    h, w = result.shape[:2]

    for line, point in zip(lines, points):

        a, b, c = line

        if abs(b) < 1e-8:
            continue

        x0, y0 = 0, int(-c / b)
        x1, y1 = w, int(-(c + a * w) / b)

        color = tuple(
            int(v) for v in np.random.randint(40, 255, 3)
        )

        cv2.line(result, (x0, y0), (x1, y1), color, 1)

        x, y = np.round(point).astype(int)

        cv2.circle(result, (x, y), 5, color, -1)

    return result


image1_epilines = draw_epilines(
    img1, lines1, inlier_points1
)

image2_epilines = draw_epilines(
    img2, lines2, inlier_points2
)

cv2.imwrite(
    str(OUTPUT_DIR / "epilines_image1.jpg"),
    image1_epilines
)

cv2.imwrite(
    str(OUTPUT_DIR / "epilines_image2.jpg"),
    image2_epilines
)

print("\nDay 19 experiment completed.")
print("Results saved in:", OUTPUT_DIR)
