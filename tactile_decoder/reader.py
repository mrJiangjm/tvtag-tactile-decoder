"""Preprocess a grayscale tactile image and read its dot matrix."""

import cv2
import numpy as np


def extract_contours(depth_image):
    binary_threshold = 240
    a = depth_image
    downsample_factor = 2
    small_image = cv2.resize(a, (a.shape[1] // downsample_factor, a.shape[0] // downsample_factor))
    b = cv2.boxFilter(small_image, -1, (11, 11))
    b = cv2.resize(b, (a.shape[1], a.shape[0]))
    a = a.astype(float)
    b = b.astype(float)
    divide_result = (a - b) * 15
    divide_result = np.clip(divide_result, 0, 255).astype(np.uint8)
    blurred_result = cv2.boxFilter(divide_result, -1, (5, 5))
    _, binary_result = cv2.threshold(blurred_result, binary_threshold, 255, cv2.THRESH_BINARY)
    return binary_result


