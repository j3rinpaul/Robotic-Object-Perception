
import cv2
import numpy as np
from pathlib import Path



IMAGE1_PATH = Path("datasets/feature_matching/20261205_091730.jpg")
IMAGE2_PATH = Path("datasets/feature_matching/20261205_091726.jpg")
CALIBRATION_PATH = "outputs/day16/camera_calibration.npz"

OUTPUT_DIR = Path("outputs/day20")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RATIO_THRESHOLD = 0.75
RANSAC_PROBABILITY = 0.999
RANSAC_THRESHOLD = 1.0



img1 = cv2.imread(IMAGE1_PATH)
img2 = cv2.imread(IMAGE2_PATH)

if img1 is None or img2 is None:
    raise FileNotFoundError("Could not load images")

if img1.shape[:2] != img2.shape[:2]:
    raise ValueError("Both images must have the same resolution")

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)



calibration = np.load(CALIBRATION_PATH)

K = calibration["K"]
dist = calibration["dist"]

print("Camera matrix:")
print(K)


sift = cv2.SIFT_create(nfeatures=2000)

kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)

if des1 is None or des2 is None:
    raise RuntimeError("Could not extract descriptors")

print("\nKeypoints image 1:", len(kp1))
print("Keypoints image 2:", len(kp2))


matcher = cv2.BFMatcher(cv2.NORM_L2)

matches = matcher.knnMatch(des1, des2, k=2)

good_matches = []

for pair in matches:

    if len(pair) < 2:
        continue

    m, n = pair

    if m.distance < RATIO_THRESHOLD * n.distance:
        good_matches.append(m)

print("Good matches:", len(good_matches))

if len(good_matches) < 5:
    raise RuntimeError("Not enough feature matches")



points1 = np.float32([
    kp1[m.queryIdx].pt for m in good_matches
])

points2 = np.float32([
    kp2[m.trainIdx].pt for m in good_matches
])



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



E, essential_mask = cv2.findEssentialMat(
    points1,
    points2,
    K,
    method=cv2.RANSAC,
    prob=RANSAC_PROBABILITY,
    threshold=RANSAC_THRESHOLD
)

if E is None or essential_mask is None:
    raise RuntimeError("Essential Matrix estimation failed")

if E.shape != (3, 3):
    raise RuntimeError(
        f"Expected one 3x3 Essential Matrix, got {E.shape}"
    )

print("\nEssential Matrix:")
print(E)



inlier_count, R, t, pose_mask = cv2.recoverPose(
    E,
    points1,
    points2,
    K,
    mask=essential_mask
)

print("\nRotation Matrix R:")
print(R)

print("\nTranslation Direction t:")
print(t)



print("\nRotation determinant:", np.linalg.det(R))

print("Translation vector norm:", np.linalg.norm(t))

print("Pose inliers:", inlier_count)


np.savez(
    OUTPUT_DIR / "camera_pose.npz",
    E=E,
    R=R,
    t=t,
    K=K,
    mask=pose_mask
)

print("\nCamera pose saved successfully.")
print("Output:", OUTPUT_DIR / "camera_pose.npz")
