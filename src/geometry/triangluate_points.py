
import cv2
import numpy as np
from pathlib import Path
import open3d as o3d

# =================================
# 1. PATHS
# =================================

ROOT = Path(__file__).resolve().parents[2]

IMAGE1 = ROOT / "datasets/feature_matching/20261205_091726.jpg"
IMAGE2 = ROOT / "datasets/feature_matching/20261205_091730.jpg"

CALIBRATION = (
    ROOT / "outputs/day16/camera_calibration.npz"
)

OUTPUT = ROOT / "outputs/day21"
OUTPUT.mkdir(parents=True, exist_ok=True)


# =================================
# 2. LOAD DATA
# =================================

img1 = cv2.imread(str(IMAGE1))
img2 = cv2.imread(str(IMAGE2))

if img1 is None or img2 is None:
    raise FileNotFoundError("Could not load images")

calib = np.load(CALIBRATION)

K = calib["K"]
dist = calib["dist"]


# =================================
# 3. FEATURE DETECTION
# =================================

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()

kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)

if des1 is None or des2 is None:
    raise RuntimeError("No descriptors found")

matcher = cv2.BFMatcher(cv2.NORM_L2)

matches = matcher.knnMatch(des1, des2, k=2)

good_matches = [
    m for m, n in matches
    if m.distance < 0.75 * n.distance
]

if len(good_matches) < 8:
    raise RuntimeError("Not enough feature matches")


points1 = np.float32([
    kp1[m.queryIdx].pt for m in good_matches
])

points2 = np.float32([
    kp2[m.trainIdx].pt for m in good_matches
])

print("Feature matches:", len(good_matches))


# adding color to the pointcloud and saving together
raw_points1 = points1.copy()

colors = []

for x, y in raw_points1:
    px = int(round(x))
    py = int(round(y))

    b, g, r = img1[py, px]

    colors.append([r, g, b])

colors = np.asarray(colors, dtype=np.uint8)


# =================================
# 4. UNDISTORT IMAGE POINTS
# =================================

points1 = cv2.undistortPoints(
    points1.reshape(-1, 1, 2),
    K, dist, P=K
).reshape(-1, 2)

points2 = cv2.undistortPoints(
    points2.reshape(-1, 1, 2),
    K, dist, P=K
).reshape(-1, 2)


# =================================
# 5. ESTIMATE ESSENTIAL MATRIX
# =================================

E, mask = cv2.findEssentialMat(
    points1,
    points2,
    K,
    method=cv2.RANSAC,
    prob=0.999,
    threshold=1.0
)

if E is None or E.shape != (3, 3):
    raise RuntimeError("Essential matrix estimation failed")

# Recover relative camera pose
_, R, t, pose_mask = cv2.recoverPose(
    E,
    points1,
    points2,
    K,
    mask=mask
)

# Retain pose-consistent correspondences
valid = pose_mask.ravel() > 0

points1 = points1[valid]
points2 = points2[valid]

print("Pose inliers:", len(points1))


# =================================
# 6. CAMERA PROJECTION MATRICES
# =================================

P1 = K @ np.hstack((
    np.eye(3),
    np.zeros((3, 1))
))

# print(np.hstack((
#     np.eye(3),
#     np.zeros((3, 1))
# )))
# print(K)

P2 = K @ np.hstack((R, t))


# =================================
# 7. TRIANGULATION
# =================================

points4D = cv2.triangulatePoints(
    P1,
    P2,
    points1.T,
    points2.T
)

# Convert homogeneous coordinates to 3D
w = points4D[3]

valid_w = np.abs(w) > 1e-8

points3D = (
    points4D[:3, valid_w] /
    w[valid_w]
).T


# =================================
# 8. CHEIRALITY FILTER
# =================================

# Depth in camera 1
depth1 = points3D[:, 2]

# Transform points into camera 2
points_camera2 = (
    R @ points3D.T + t
).T

depth2 = points_camera2[:, 2]

valid_depth = (
    np.isfinite(points3D).all(axis=1)
    & (depth1 > 0)
    & (depth2 > 0)
)

points3D = points3D[valid_depth]

print("Valid 3D points:", len(points3D))

#reprojection error

def project_points(points_3d, P):
    points_h = np.hstack([
        points_3d,
        np.ones((len(points_3d), 1))
    ])
    print(points_h)

    projected = (P @ points_h.T).T

    return (
        projected[:, :2] /
        projected[:, 2:3]
    )


print(points3D)
print(P1)


projected1 = project_points(points3D, P1)
projected2 = project_points(points3D, P2)

error1 = np.linalg.norm(
    points1 - projected1, axis=1
)

error2 = np.linalg.norm(
    points2 - projected2, axis=1
)

mean_error = np.mean(
    (error1 + error2) / 2
)

print("Mean reprojection error:", mean_error)

# =================================
# 9. SAVE POINT CLOUD
# =================================

np.save(
    OUTPUT / "points3D.npy",
    points3D
)

pcd = o3d.geometry.PointCloud()

pcd.points = o3d.utility.Vector3dVector(
    points3D
)

pcd.colors = o3d.utility.Vector3dVector(
    colors.astype(np.float64) / 255.0
)

o3d.io.write_point_cloud(
    "outputs/day21/colored_cloud.ply",
    pcd
)

with open(OUTPUT / "points3D.ply", "w") as f:

    f.write("ply\n")
    f.write("format ascii 1.0\n")

    f.write(f"element vertex {len(points3D)}\n")

    f.write("property float x\n")
    f.write("property float y\n")
    f.write("property float z\n")

    f.write("end_header\n")

    for point in points3D:
        f.write(
            f"{point[0]} {point[1]} {point[2]}\n"
        )

print("3D reconstruction saved successfully")
print("Output directory:", OUTPUT)
