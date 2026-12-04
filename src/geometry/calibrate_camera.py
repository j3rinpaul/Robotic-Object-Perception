
from pathlib import Path
import cv2
import numpy as np


IMAGE_DIR = Path(r"datasets\calibration")
OUTPUT_DIR = Path("outputs/day16")
CORNER_DIR = OUTPUT_DIR / "detected_corners"
UNDISTORTED_DIR = OUTPUT_DIR / "undistorted"


CHECKERBOARD = (9, 6) #inner corner 


SQUARE_SIZE = 25.0 #real world dimension

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CORNER_DIR.mkdir(parents=True, exist_ok=True)
UNDISTORTED_DIR.mkdir(parents=True, exist_ok=True)


def main():

    image_paths = sorted(
        list(IMAGE_DIR.glob("*.jpg")) +
        list(IMAGE_DIR.glob("*.jpeg")) +
        list(IMAGE_DIR.glob("*.dng"))
    )

    if len(image_paths) < 10:
        raise ValueError(
            f"Only {len(image_paths)} images found. "
            "Collect at least 10, preferably 15-25."
        )

    

    object_template = np.zeros(
        (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
        dtype=np.float32
    )  # to store the world coordinates of the inner corners; there is 54 inner corners and each have 3 coordinates in which z is 0.0

    object_template[:, :2] = np.mgrid[
        0:CHECKERBOARD[0],
        0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)  #this creates a template for the inner corners to map to

    object_template *= SQUARE_SIZE #scalar multiplication - make the square coordinates into realworld dimension
    #ie from here the inner corners that are detected is turned into mm that we just measured

    object_points = []
    image_points = []

    image_size = None

    # ----------------------------------
    # 2. DETECT CHECKERBOARD CORNERS
    # ----------------------------------

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print("Could not read:", image_path)
            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        current_size = (gray.shape[1], gray.shape[0])

        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise ValueError(
                "All calibration images must have "
                "the same image resolution."
            )

        # Detect inner checkerboard corners
        found, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD,
            flags=(
                cv2.CALIB_CB_ADAPTIVE_THRESH
                + cv2.CALIB_CB_NORMALIZE_IMAGE
            )
        )

        if found:

            # Refine detected corner positions
            criteria = (
                cv2.TERM_CRITERIA_EPS
                + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.001
            )

            refined_corners = cv2.cornerSubPix(  #make the corners in subpixel precision
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )

            #saving the world coordinates for all image pairs
            object_points.append(object_template.copy())  
            image_points.append(refined_corners)

            # Save visualization
            visualization = image.copy()

            #we have the pixel coordinates of where the corners so we create the image with that for manual checking and maing sure everything works right
            cv2.drawChessboardCorners(
                visualization,
                CHECKERBOARD,
                refined_corners,
                found
            )

            output_path = CORNER_DIR / image_path.name

            cv2.imwrite(
                str(output_path),
                visualization
            )

            print("Corners detected:", image_path.name)

        else:
            print("Corners NOT detected:", image_path.name)

    print("\nSuccessfully detected:",
          len(object_points), "checkerboards")

    if len(object_points) < 10:
        raise ValueError(
            "Not enough successful detections. "
            "Collect more clear checkerboard images."
        )

    # ----------------------------------
    # 3. CALIBRATE CAMERA
    # ----------------------------------

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )

    print("\n========== CALIBRATION RESULTS ==========")

    print("\nIntrinsic Matrix K:")
    print(K)

    print("\nFocal Length:")
    print("fx =", K[0, 0])
    print("fy =", K[1, 1])

    print("\nPrincipal Point:")
    print("cx =", K[0, 2])
    print("cy =", K[1, 2])

    print("\nDistortion Coefficients:")
    print(dist.ravel())

    print("\nOverall RMS Reprojection Error:")
    print(rms, "pixels")

    # ----------------------------------
    # 4. CALCULATE PER-IMAGE ERROR
    # ----------------------------------

    errors = []

    # we calculate the K calibration matrix now we are predicting the pixel coordinates with the object 3d coordinates we knew already and calculating the error

    for i in range(len(object_points)):
        projected_points, _ = cv2.projectPoints(
            object_points[i],
            rvecs[i],
            tvecs[i],
            K,
            dist
        )

        # Convert both arrays to the same shape: (number_of_corners, 2)
        observed = image_points[i].reshape(-1, 2).astype(np.float64)
        projected = projected_points.reshape(-1, 2).astype(np.float64)

        # Calculate Euclidean distance for each corresponding corner
        differences = observed - projected

        squared_errors = np.sum(differences ** 2, axis=1)

        # RMS reprojection error for this image
        image_rms = np.sqrt(np.mean(squared_errors))

        errors.append(image_rms)

    print(
        "\nAverage per-image RMS reprojection error:",
        np.mean(errors),
        "pixels"
    )

    # ----------------------------------
    # 5. SAVE CALIBRATION PARAMETERS
    # ----------------------------------

    # we dont calibrate everytime we run the pipeline we calibrate once and reuse it later
    np.savez(
        OUTPUT_DIR / "camera_calibration.npz",
        K=K,
        dist=dist,
        rms=rms,
        image_size=image_size,
        square_size=SQUARE_SIZE,
        checkerboard=CHECKERBOARD
    )

    print("\nCalibration parameters saved.")

    # ----------------------------------
    # 6. UNDISTORT SAMPLE IMAGES
    # ----------------------------------

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        h, w = image.shape[:2]

        new_K, roi = cv2.getOptimalNewCameraMatrix(
            K,
            dist,
            (w, h),
            1,
            (w, h)
        )

        undistorted = cv2.undistort(
            image,
            K,
            dist,
            None,
            new_K
        )

        cv2.imwrite(
            str(UNDISTORTED_DIR / image_path.name),
            undistorted
        )

    print("\nUndistorted images saved.")
    print("Calibration completed successfully.")


if __name__ == "__main__":
    main()
