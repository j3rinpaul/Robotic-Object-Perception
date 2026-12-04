from pathlib import Path
import cv2
import numpy as np


IMAGE_DIR = Path("datasets/calibration")

CHECKERBOARD = (9, 6)
SQUARE_SIZE = 25.0  # millimetres


def main():

    calibration = np.load(
        "outputs/day16/camera_calibration.npz"
    )

    K = calibration["K"]
    dist = calibration["dist"]

    image_paths = sorted(
        list(IMAGE_DIR.glob("*.jpg")) +
        list(IMAGE_DIR.glob("*.jpeg")) +
        list(IMAGE_DIR.glob("*.png"))
    )

    if not image_paths:
        raise ValueError("No calibration images found.")

    image = cv2.imread(str(image_paths[7]))

    if image is None:
        raise ValueError("Could not read the selected image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD
    )

    if not found:
        raise ValueError("Checkerboard corners not detected.")

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    corners = cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        criteria
    )

    # Create known 3D checkerboard corner coordinates
    object_points = np.zeros(
        (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
        dtype=np.float32
    )

    object_points[:, :2] = np.mgrid[
        0:CHECKERBOARD[0],
        0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)

    object_points *= SQUARE_SIZE

    # Estimate checkerboard pose relative to camera
    success, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        K,
        dist
    )

    if not success:
        raise RuntimeError("Pose estimation failed.")

    R, _ = cv2.Rodrigues(rvec)

    print("\nRotation vector:")
    print(rvec)

    print("\nRotation matrix:")
    print(R)

    print("\nTranslation vector (mm):")
    print(tvec)

    # Calculate camera centre in checkerboard coordinates
    camera_position = -R.T @ tvec

    print("\nCamera position in checkerboard coordinates (mm):")
    print(camera_position)

    # Visualise the estimated coordinate axes
    axis_length = 50.0

    axis_points = np.float32([
        [0, 0, 0],
        [axis_length, 0, 0],
        [0, axis_length, 0],
        [0, 0, -axis_length]
    ])

    projected_axes, _ = cv2.projectPoints(
        axis_points,
        rvec,
        tvec,
        K,
        dist
    )

    projected_axes = projected_axes.reshape(-1, 2).astype(int)

    origin = tuple(projected_axes[0])

    cv2.line(
        image, origin, tuple(projected_axes[1]),
        (0, 0, 255), 3
    )

    cv2.line(
        image, origin, tuple(projected_axes[2]),
        (0, 255, 0), 3
    )

    cv2.line(
        image, origin, tuple(projected_axes[3]),
        (255, 0, 0), 3
    )

    output_dir = Path("outputs/day17")
    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(output_dir / "checkerboard_pose.jpg"),
        image
    )

    print("\nSaved visualisation to outputs/day17/")


if __name__ == "__main__":
    main()