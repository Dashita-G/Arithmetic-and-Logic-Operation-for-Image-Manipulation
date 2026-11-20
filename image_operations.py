import cv2 as cv
import numpy as np


def brighten(image, level):
    # Brighten an image using addition.
    level = int(level)
    if not 0 <= level <= 255:
        raise ValueError("Level must be between 0 and 255")

    return cv.add(image, level)


def darken(image, level):
    # Darken an image using subtraction.
    level = int(level)
    if not 0 <= level <= 255:
        raise ValueError("Level must be between 0 and 255")

    return cv.subtract(image, level)


def blacken(image, mask):
    # Blacken masked out regions using logical AND.
    if mask.shape != image.shape[:2]:
        raise ValueError("Mask size must match image size")

    return cv.bitwise_and(image, image, mask=mask)


if __name__ == "__main__":
    image = cv.imread("images/sample.jpg", cv.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(
            "Place an image named sample.jpg inside images/"
        )

    image = cv.resize(image, (800, 600))

    bright = brighten(image, 70)
    dark = darken(image, 70)

    # White mask with a black rectangular ROI
    mask = np.full(image.shape, 255, dtype=np.uint8)
    height, width = image.shape
    mask[height // 4:height // 2, width // 4:width // 2] = 0

    black = blacken(image, mask)

    cv.imshow("Original", image)
    cv.imshow("Brightened", bright)
    cv.imshow("Darkened", dark)
    cv.imshow("Blackened ROI", black)

    cv.waitKey(0)
    cv.destroyAllWindows()
