"""Recover circular tactile dots when high-pass thresholding breaks their rings."""

import cv2
import numpy as np
from scipy.ndimage import center_of_mass, label, maximum_filter

from .reader import extract_contours


def recover_ring_points(image, confidence=0.7):
    """Learn a local dot appearance from a complete round component in this frame.

    Normalized correlation finds repetitions despite brightness differences.
    The template origin is its contour-moment centroid, not an assumed location.
    Returned points still require a complete, exact code window to form a pose.
    """
    binary = extract_contours(image)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    h, w = image.shape
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 30 or area > image.size * 0.02:
            continue
        perimeter = cv2.arcLength(contour, True)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if not perimeter or not hull_area:
            continue
        if area / hull_area < 0.9 or 4 * np.pi * area / perimeter**2 < 0.7:
            continue
        moment = cv2.moments(contour)
        cx, cy = moment["m10"] / moment["m00"], moment["m01"] / moment["m00"]
        radius = int(np.ceil(np.sqrt(area / np.pi))) + 1
        x, y = round(cx), round(cy)
        if x - radius < 0 or y - radius < 0 or x + radius >= w or y + radius >= h:
            continue
        candidates.append((area, x, y, radius, cx, cy))
    if not candidates:
        return np.empty((0, 2), dtype=float)
    _, x, y, radius, cx, cy = max(candidates)
    template = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
    if float(template.std()) < 3:
        return np.empty((0, 2), dtype=float)
    scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    separation = max(5, 2 * radius - 3)
    if separation % 2 == 0:
        separation += 1
    peaks = (scores == maximum_filter(scores, size=separation)) & (scores >= confidence)
    labels, count = label(peaks)
    centers = center_of_mass(scores, labels, range(1, count + 1))
    origin = np.array((radius + cx - x, radius + cy - y))
    return np.array([(px + origin[0], py + origin[1]) for py, px in centers], dtype=float).reshape(
        -1, 2
    )
