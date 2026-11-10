"""Automatic grid spacing estimation."""

import cv2
import numpy as np
from scipy.spatial import distance


def calc_grid(binary_image):

    def filtered_mean(data):
        data = np.array(data)
        mean = np.mean(data)
        d = np.std(data)
        filtered_data = data if d == 0 else data[np.abs(data - mean) < 2 * d]
        return np.mean(filtered_data)

    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) < 16:
        return (None, None)
    mean_area = filtered_mean([cv2.contourArea(cnt) for cnt in contours])
    threshold_area = (mean_area / 3, mean_area * 2)
    contours = [
        cnt for cnt in contours if threshold_area[0] < cv2.contourArea(cnt) < threshold_area[1]
    ]
    centers = []
    for contour in contours:
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            centers.append((cX, cY))

    def min_distance(point, others):
        distances = [distance.euclidean(point, other) for other in others if point != other]
        return min(distances) if distances else float("inf")

    min_distances = [min_distance(center, centers) for center in centers]
    if len(centers) < 16:
        return None, None
    mean = filtered_mean(min_distances)
    if not np.isfinite(mean) or mean <= 0:
        return None, None
    grid_width = 1.1767 * mean
    threshold_area = (0.04 * grid_width**2, 0.2 * grid_width**2)
    return (grid_width, threshold_area)


