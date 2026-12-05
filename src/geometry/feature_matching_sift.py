from pathlib import Path
import cv2

IMAGE1_PATH = Path("datasets/feature_matching/20261205_091730.jpg")
IMAGE2_PATH = Path("datasets/feature_matching/20261205_091726.jpg")

OUTPUT_DIR = Path("outputs/day18/sift")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    image1 = cv2.imread(str(IMAGE1_PATH))
    image2 = cv2.imread(str(IMAGE2_PATH))

    if image1 is None or image2 is None:
        raise ValueError("Could not load the image")

    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=1000)

    keypoints1, descriptors1 = sift.detectAndCompute(
        gray1, None
    )

    keypoints2, descriptors2 = sift.detectAndCompute(
        gray2, None
    )

    print("Image 1 keypoints:", len(keypoints1))
    print("Image 2 keypoints:", len(keypoints2))

    if descriptors1 is None or descriptors2 is None:
        raise ValueError("No descriptors found in one or both images.")

   
    matcher = cv2.BFMatcher(cv2.NORM_L2) #bruteforce method

    matches = matcher.knnMatch(  #closest match
        descriptors1,
        descriptors2,
        k=2
    )

   
    good_matches = []

    for pair in matches:

        if len(pair) < 2:
            continue

        best, second = pair

        if best.distance < 0.75 * second.distance:
            good_matches.append(best)

    print("Good matches:", len(good_matches))

    
    keypoint_image1 = cv2.drawKeypoints(
        image1,
        keypoints1,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    keypoint_image2 = cv2.drawKeypoints(
        image2,
        keypoints2,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "keypoints_image1.jpg"),
        keypoint_image1
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "keypoints_image2.jpg"),
        keypoint_image2
    )

    # Draw feature matches
    match_image = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        good_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "feature_matches.jpg"),
        match_image
    )

    print("Feature matching completed.")


if __name__ == "__main__":
    main()