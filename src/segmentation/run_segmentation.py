
import cv2
import numpy as np
from pathlib import Path
from skimage import restoration
import math

# -----------------------------------
# CONFIGURATION
# -----------------------------------

INPUT_IMAGE = r"D:\Drone\blurred_image.png"
OUTPUT_DIR = Path(r"D:\Drone\deblur_results")

# Candidate sigma values.
# We don't know the original sigma, so test several.
SIGMA_VALUES = [0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0]

# Wiener regularization.
# Higher values suppress noise more strongly,
# but can also suppress image details.
WIENER_BALANCE = 0.01

# Richardson-Lucy iterations
RL_ITERATIONS = 20


# -----------------------------------
# GAUSSIAN PSF GENERATION
# -----------------------------------

def create_gaussian_psf(sigma):
    radius = math.ceil(3 * sigma)
    size = 2 * radius + 1

    x = np.arange(-radius, radius + 1)
    gaussian_1d = np.exp(-(x ** 2) / (2 * sigma ** 2))
    gaussian_1d /= gaussian_1d.sum()

    psf = np.outer(gaussian_1d, gaussian_1d)
    psf /= psf.sum()

    return psf.astype(np.float64), radius


# -----------------------------------
# IMAGE DECONVOLUTION
# -----------------------------------

def deconvolve_channel(channel, psf, method):
    if method == "wiener":
        return restoration.wiener(
            channel,
            psf,
            balance=WIENER_BALANCE,
            clip=False
        )

    elif method == "richardson_lucy":
        return restoration.richardson_lucy(
            channel,
            psf,
            num_iter=RL_ITERATIONS,
            clip=False
        )

    raise ValueError("Unknown deconvolution method")


def restore_image(image, sigma, method):
    psf, radius = create_gaussian_psf(sigma)

    # Reflect padding reduces FFT boundary artifacts.
    padded = np.pad(
        image,
        ((radius, radius), (radius, radius), (0, 0)),
        mode="reflect"
    )

    restored_channels = []

    for channel_index in range(3):
        channel = padded[:, :, channel_index]

        restored = deconvolve_channel(
            channel,
            psf,
            method
        )

        # Remove padding
        restored = restored[
            radius:-radius,
            radius:-radius
        ]

        restored_channels.append(restored)

    result = np.stack(restored_channels, axis=2)

    return np.clip(result, 0, 1)


# -----------------------------------
# MAIN
# -----------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(INPUT_IMAGE)

    if image is None:
        raise FileNotFoundError(INPUT_IMAGE)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float64) / 255.0

    print("Image loaded:", image.shape)

    for sigma in SIGMA_VALUES:
        print(f"\nTesting sigma = {sigma}")

        # Wiener restoration
        wiener_result = restore_image(
            image,
            sigma,
            "wiener"
        )

        wiener_result = (wiener_result * 255).round().astype(np.uint8)

        wiener_path = OUTPUT_DIR / f"wiener_sigma_{sigma}.png"

        cv2.imwrite(
            str(wiener_path),
            cv2.cvtColor(wiener_result, cv2.COLOR_RGB2BGR)
        )

        # Richardson-Lucy restoration
        rl_result = restore_image(
            image,
            sigma,
            "richardson_lucy"
        )

        rl_result = (rl_result * 255).round().astype(np.uint8)

        rl_path = OUTPUT_DIR / f"richardson_lucy_sigma_{sigma}.png"

        cv2.imwrite(
            str(rl_path),
            cv2.cvtColor(rl_result, cv2.COLOR_RGB2BGR)
        )

        print("Saved:", wiener_path.name)
        print("Saved:", rl_path.name)

    print("\nAll restoration experiments completed.")
    print("Results folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
