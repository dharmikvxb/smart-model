import cv2
import numpy as np


def remove_blue_overlay(img, scale=6, radius=3, gamma=1.8,
                        black_threshold=150,
                        near_white_threshold=235,
                        min_component_area=20,
                        output_scale=3):
    """
    Remove blue overlay lines while preserving black text.

    Parameters
    ----------
    img : np.ndarray
        Input BGR image.
    scale : int
        Upscaling factor before processing.
    radius : int
        Radius for opposite-direction continuity detection.
    gamma : float
        Gamma used to darken text.
    black_threshold : int
        Threshold for detecting black text.
    near_white_threshold : int
        Pixels brighter than this remain white.
    min_component_area : int
        Remove connected components smaller than this.
    output_scale : int
        Final output resize factor.

    Returns
    -------
    np.ndarray
        Binary black/white processed image.
    """

    # ---------------------------------------
    # Upscale
    # ---------------------------------------
    img_up = cv2.resize(
        img,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # ---------------------------------------
    # Blue detection
    # ---------------------------------------
    hsv = cv2.cvtColor(img_up, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([80, 20, 20])
    upper_blue = np.array([140, 255, 255])

    blue_mask = cv2.inRange(
        hsv,
        lower_blue,
        upper_blue
    ) > 0

    # ---------------------------------------
    # Gamma enhancement
    # ---------------------------------------
    gray = cv2.cvtColor(
        img_up,
        cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    norm = np.clip(gray / 255.0, 0, 1)

    darkened = np.power(
        norm,
        gamma
    ) * 255.0

    darkened = darkened.astype(np.uint8)

    darkened[gray > near_white_threshold] = 255

    black_mask = darkened < black_threshold

    # ---------------------------------------
    # Helper kernel
    # ---------------------------------------
    def half_line_kernel(dx, dy, radius):
        size = radius * 2 + 1
        k = np.zeros((size, size), np.uint8)

        cx = cy = radius

        for i in range(1, radius + 1):
            x = cx + dx * i
            y = cy + dy * i

            if 0 <= x < size and 0 <= y < size:
                k[y, x] = 1

        return k

    # ---------------------------------------
    # Opposite-side continuity
    # ---------------------------------------
    directions = [
        (1, 0),   # horizontal
        (0, 1),   # vertical
        (1, 1),   # diagonal \
        (1, -1)   # diagonal /
    ]

    black_u8 = black_mask.astype(np.uint8)

    trailing = np.zeros_like(
        black_mask,
        dtype=bool
    )

    for dx, dy in directions:

        k1 = half_line_kernel(dx, dy, radius)
        k2 = half_line_kernel(-dx, -dy, radius)

        side1 = cv2.dilate(
            black_u8,
            k1
        ) > 0

        side2 = cv2.dilate(
            black_u8,
            k2
        ) > 0

        trailing |= (side1 & side2)

    # ---------------------------------------
    # Recover blue text
    # ---------------------------------------
    restore_blue = blue_mask & trailing

    result_black = (
        black_mask & (~blue_mask)
    ) | restore_blue

    # ---------------------------------------
    # Binary image
    # ---------------------------------------
    bw = np.full(
        gray.shape,
        255,
        np.uint8
    )

    bw[result_black] = 0

    # ---------------------------------------
    # Close small gaps
    # ---------------------------------------
    kernel = np.ones((3, 3), np.uint8)

    bw = cv2.morphologyEx(
        bw,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    # ---------------------------------------
    # Remove tiny noise
    # ---------------------------------------
    inv = cv2.bitwise_not(bw)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        inv,
        connectivity=8
    )

    clean = np.full_like(inv, 255)

    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
            clean[labels == i] = 0

    # ---------------------------------------
    # Resize back
    # ---------------------------------------
    final = cv2.resize(
        clean,
        (
            img.shape[1] * output_scale,
            img.shape[0] * output_scale
        ),
        interpolation=cv2.INTER_AREA
    )

    _, final = cv2.threshold(
        final,
        127,
        255,
        cv2.THRESH_BINARY
    )

    return final


img = cv2.imread(r"D:\Datasets\itat\169.png")

processed = remove_blue_overlay(img)
cv2.imwrite("output.png", processed)