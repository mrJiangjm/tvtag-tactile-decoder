"""Paper lattice alignment with either existing 4x4 or TVtag 3x3 encoding."""

from functools import lru_cache

import cv2
import numpy as np

from .features import recover_ring_points
from .lattice import align_lattice
from .reader import extract_contours
from .tvtag_codec import OFFSETS, LegacyTagCodec, TVTagCodec, rotation


@lru_cache(maxsize=8)
def get_codec(encoding="legacy", sns=None):
    if encoding in ("legacy", "anoto"):
        return LegacyTagCodec()
    if encoding == "tvtag":
        return TVTagCodec() if sns is None else TVTagCodec(sns)
    raise ValueError("encoding must be legacy or tvtag")


def extract_points(image, threshold_area):
    binary = extract_contours(image)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    for contour in contours:
        if threshold_area[0] <= cv2.contourArea(contour) <= threshold_area[1]:
            moment = cv2.moments(contour)
            if moment["m00"]:
                points.append((moment["m10"] / moment["m00"], moment["m01"] / moment["m00"]))
    return np.asarray(points, dtype=float).reshape(-1, 2)


def assign_points(points, spacing, alignment, tolerance):
    q = points @ rotation(-alignment.theta).T / spacing
    cell = np.rint(q - alignment.phase).astype(int)
    residual = q - alignment.phase - cell
    distances = np.linalg.norm(residual[:, None] - OFFSETS[None], axis=2)
    symbols = distances.argmin(axis=1)
    valid = distances[np.arange(len(points)), symbols] <= tolerance
    entries = {}
    for index in np.flatnonzero(valid):
        key = tuple(cell[index])
        if key in entries:
            # Two components at the same cell cannot be a clean tactile symbol.
            entries[key] = None
        else:
            entries[key] = int(symbols[index])
    return entries


def decode_alignment(points, spacing, alignment, codec, symbol_tolerance=0.09, diagnostics=None):
    entries = assign_points(points, spacing, alignment, symbol_tolerance)
    size = codec.window_size
    hypotheses = []
    observed = np.array(
        [cell for cell, symbol in entries.items() if symbol is not None], dtype=int
    ).reshape(-1, 2)
    symbols = np.array([symbol for symbol in entries.values() if symbol is not None], dtype=int)
    rotations = [np.rint(rotation(-k * np.pi / 2)).astype(int) for k in range(4)]
    direction_maps = [
        np.argmin(np.linalg.norm((OFFSETS @ inv.T)[:, None] - OFFSETS[None], axis=2), axis=1)
        for inv in rotations
    ]
    checks = {}
    for ref in sorted(entries):
        patch = np.empty((size, size), np.uint8)
        valid = True
        for y in range(size):
            for x in range(size):
                value = entries.get((ref[0] + x, ref[1] + y))
                if value is None:
                    valid = False
                    break
                patch[y, x] = value
            if not valid:
                break
        if not valid:
            continue
        if diagnostics is not None:
            diagnostics["windows"] = diagnostics.get("windows", 0) + 1
        # All four cardinal rotations are already indexed in the finite codebook.
        for k, global_ref in codec._oriented_lookup.get(patch.tobytes(), ()):
            if diagnostics is not None:
                diagnostics["code_matches"] = diagnostics.get("code_matches", 0) + 1
            inv = rotations[k]
            shift = global_ref - inv @ np.asarray(ref)
            check_key = (k, int(shift[0]), int(shift[1]))
            if check_key not in checks:
                absolute = observed @ inv.T + shift
                inside = np.all((absolute >= 0) & (absolute < codec.size), axis=1)
                matches = np.zeros(len(observed), dtype=bool)
                indices = absolute[inside]
                matches[inside] = (
                    codec.symbols[indices[:, 1], indices[:, 0]]
                    == direction_maps[k][symbols[inside]]
                )
                matched = int(np.count_nonzero(matches))
                contradicted = len(observed) - matched
                center = shift - inv @ alignment.phase
                checks[check_key] = center, matched, contradicted
            center, matched, contradicted = checks[check_key]
            # Exact symbols only: minimum Hamming distance detects, never repairs.
            if matched < size * size or contradicted > max(1, int((matched + contradicted) * 0.1)):
                if diagnostics is not None:
                    diagnostics["inconsistent"] = diagnostics.get("inconsistent", 0) + 1
                continue
            contact = global_ref
            hypotheses.append((k, center, contact, matched))
    if not hypotheses:
        return None
    first = max(hypotheses, key=lambda h: h[3])
    if any(
        k != first[0] or np.linalg.norm(center - first[1]) > 0.15
        for k, center, _, matched in hypotheses
        if matched >= first[3] - 1
    ):
        return None
    return max(hypotheses, key=lambda h: h[3])


def decode_points(
    points,
    image_shape,
    grid_size=3.0,
    grid_width=24.2,
    encoding="legacy",
    cluster_radius=0.12,
    sns=None,
    diagnostics=None,
    angle_hint=None,
    angle_range=3.0,
):
    """Decode subpixel dot centroids. Return original 4-tuple API, mm and degrees."""
    codec = get_codec(encoding, None if sns is None else tuple(sns))
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    area = len(points) * grid_size**2
    stats = diagnostics if diagnostics is not None else {}
    stats.clear()
    stats.update(
        dots=len(points),
        required=codec.window_size**2,
        grid=float(grid_width),
        stage="insufficient_dots",
        alignments=0,
        windows=0,
        code_matches=0,
    )
    if len(points) < codec.window_size**2:
        return None, None, None, area
    # Pixel origin is the center of the sensor image.
    h, w = image_shape[:2]
    centered = points - (w / 2, h / 2)
    # Bound per-frame work while retaining the central contact region.
    if len(centered) > 80:
        order = np.argsort(np.linalg.norm(centered - np.median(centered, axis=0), axis=1))
        centered = centered[order[:80]]
    alignments = align_lattice(centered, grid_width, cluster_radius, angle_hint, angle_range)
    stats["alignments"] = len(alignments)
    stats["stage"] = "no_alignment"
    candidates = []
    for alignment in alignments:
        decoded = decode_alignment(centered, grid_width, alignment, codec, diagnostics=stats)
        if decoded is None:
            continue
        k, center, contact, matched = decoded
        orientation = (np.degrees(alignment.theta) + k * 90) % 360
        center = tuple((center + codec.origin) * grid_size)
        contact = tuple((contact + codec.origin) * grid_size)
        candidates.append((alignment.error, orientation, contact, center, matched))
        # Equally good alternative alignments must agree before returning a pose.
        if len(candidates) >= 8:
            break
    if not candidates:
        if stats["alignments"]:
            stats["stage"] = "no_complete_window" if not stats["windows"] else "code_mismatch"
            if stats["code_matches"]:
                stats["stage"] = "inconsistent_symbols"
        return None, None, None, area
    best = min(candidates, key=lambda c: c[0])
    for c in candidates:
        angle_diff = abs((c[1] - best[1] + 180) % 360 - 180)
        if c[0] <= best[0] + 1e-7 and (
            angle_diff > 2 or np.linalg.norm(np.array(c[3]) - best[3]) > grid_size * 0.2
        ):
            stats["stage"] = "ambiguous_pose"
            return None, None, None, area
    stats["stage"] = "ok"
    return float(best[1]), best[2], best[3], area


def decode_image(
    image,
    grid_size=3.0,
    grid_width=24.2,
    threshold_POL=3.5,
    threshold_area=(10, 220),
    pattern="legacy",
    sns=None,
    diagnostics=None,
    ring_confidence=0.7,
    angle_hint=None,
    angle_range=3.0,
    preferred_detector=None,
):
    image = np.asarray(image)
    if image.ndim != 2 or min(image.shape) < 2 or image.dtype != np.uint8:
        raise ValueError("image must be a 2D uint8 grayscale image, at least 2x2 pixels")
    if (
        len(threshold_area) != 2
        or not np.isfinite([grid_size, grid_width, threshold_POL, *threshold_area]).all()
    ):
        raise ValueError("decoder parameters must be finite")
    if (
        min(grid_size, grid_width, threshold_POL) <= 0
        or not 0 <= threshold_area[0] < threshold_area[1]
    ):
        raise ValueError("invalid grid spacing, tolerance or contour bounds")
    radius = float(np.clip(2 * threshold_POL / grid_width, 0.04, 0.20))
    stats = diagnostics if diagnostics is not None else {}
    order = ["contours", "ring_recovery"]
    if preferred_detector == "ring_recovery":
        order.reverse()
    best_stats = None
    best_result = None
    for detector in order:
        points = (
            extract_points(image, threshold_area)
            if detector == "contours"
            else recover_ring_points(image, ring_confidence)
        )
        attempt = {}
        result = decode_points(
            points,
            image.shape,
            grid_size,
            grid_width,
            pattern,
            radius,
            sns,
            attempt,
            angle_hint,
            angle_range,
        )
        attempt["detector"] = detector
        if result[0] is not None:
            stats.clear()
            stats.update(attempt)
            return result
        if best_stats is None or attempt.get("alignments", 0) > best_stats.get("alignments", 0):
            best_stats, best_result = attempt, result
    stats.clear()
    stats.update(best_stats)
    return best_result


class PaperLiveDecoder:
    """Use automatic pixel spacing estimation with paper-style lattice alignment."""

    def __init__(
        self,
        auto=True,
        grid_size=3.0,
        grid_width=24.2,
        tolerance=3.5,
        area=(10, 220),
        encoding="legacy",
        sns=None,
        ring_confidence=0.7,
        temporal_search=True,
        tracking_angle_range=3.0,
        tracking_full_interval=30,
    ):
        self.auto = auto
        if not np.isfinite(tracking_angle_range) or not 0 < tracking_angle_range <= 45:
            raise ValueError("tracking_angle_range must be in (0,45] degrees")
        if type(tracking_full_interval) is not int or tracking_full_interval < 1:
            raise ValueError("tracking_full_interval must be a positive integer")
        self.temporal_search = temporal_search
        self.tracking_angle_range = tracking_angle_range
        self.tracking_full_interval = tracking_full_interval
        self.grid_size = grid_size
        self.initial = grid_width, tolerance, area
        self.ring_confidence = ring_confidence
        self.encoding = encoding
        self.sns = None if sns is None else tuple(sns)
        get_codec(self.encoding, self.sns)
        self.reset()

    def reset(self):
        self.width, self.tolerance, self.area = self.initial
        self.calibrated = not self.auto
        self.retry_count = 0
        self.diagnostics = {}
        self.detected_points = np.empty((0, 2), dtype=float)
        self._last_orientation = None
        self._last_detector = None
        self._tracking_frames = 0

    def decode(self, image):
        mode = "full"
        result = None
        can_track = self.temporal_search and self.calibrated and self._last_orientation is not None
        periodic = can_track and self._tracking_frames >= self.tracking_full_interval - 1
        if can_track and not periodic:
            result = decode_image(
                image,
                self.grid_size,
                self.width,
                self.tolerance,
                self.area,
                self.encoding,
                self.sns,
                self.diagnostics,
                self.ring_confidence,
                self._last_orientation % 90,
                self.tracking_angle_range,
                self._last_detector,
            )
            if result[0] is not None:
                mode = "local"
                self.retry_count = 0
                self.detected_points = (
                    recover_ring_points(image, self.ring_confidence)
                    if self.diagnostics.get("detector") == "ring_recovery"
                    else extract_points(image, self.area)
                )
            else:
                mode = "fallback"
                result = self._decode_full(image)
        else:
            mode = "periodic_full" if periodic else "full"
            result = self._decode_full(image)
        self.diagnostics["search"] = mode
        if result[0] is not None:
            self._last_orientation = float(result[0])
            self._last_detector = self.diagnostics.get("detector")
            self._tracking_frames = self._tracking_frames + 1 if mode == "local" else 1
        else:
            self._last_orientation = None
            self._last_detector = None
            self._tracking_frames = 0
        return result

    def _decode_full(self, image):
        if not self.calibrated:
            from .calibration import calc_grid

            points = extract_points(image, self.area)
            recovered = recover_ring_points(image, self.ring_confidence)
            if len(recovered) >= get_codec(self.encoding, self.sns).window_size ** 2:
                points = recovered
            self.detected_points = points
            self.diagnostics = dict(
                dots=len(points),
                required=get_codec(self.encoding, self.sns).window_size ** 2,
                grid=None,
                stage="insufficient_dots",
                alignments=0,
                windows=0,
                code_matches=0,
            )
            if len(points) < get_codec(self.encoding, self.sns).window_size ** 2:
                return None, None, None, len(points) * self.grid_size**2
            estimated, _ = calc_grid(extract_contours(image))
            area = self.initial[2]
            if estimated is None:
                # The paper codec can work with nine dots; the old estimator
                # requires sixteen. Use the same nearest-neighbor scale model
                # for sparse contacts instead of imposing that old limit.
                distances = np.linalg.norm(points[:, None] - points[None], axis=2)
                np.fill_diagonal(distances, np.inf)
                estimated = float(np.median(distances.min(axis=1)) * 1.1767)
                if not np.isfinite(estimated) or estimated <= 0:
                    return None, None, None, len(points) * self.grid_size**2
            # Fit the known physical lattice scale in a small neighborhood of
            # the source estimator. Keep only a scale which actually decodes.
            result = (None, None, None, len(points) * self.grid_size**2)
            widths = [self.initial[0]] + [
                estimated * f for f in (1.0, 0.98, 1.02, 0.96, 1.04, 0.94, 1.06, 0.92, 1.08)
            ]
            best_stats = self.diagnostics
            stage_rank = {
                "insufficient_dots": 0,
                "no_alignment": 1,
                "no_complete_window": 2,
                "code_mismatch": 3,
                "inconsistent_symbols": 4,
                "ambiguous_pose": 5,
                "ok": 6,
            }
            for width in dict.fromkeys(widths):
                result = decode_image(
                    image,
                    self.grid_size,
                    width,
                    self.tolerance,
                    area,
                    self.encoding,
                    self.sns,
                    self.diagnostics,
                    self.ring_confidence,
                )
                if stage_rank.get(self.diagnostics["stage"], 0) >= stage_rank.get(
                    best_stats["stage"], 0
                ):
                    best_stats = self.diagnostics.copy()
                if result[0] is not None:
                    self.width, self.area = width, area
                    self.calibrated = True
                    self.retry_count = 0
                    self.detected_points = (
                        recover_ring_points(image, self.ring_confidence)
                        if self.diagnostics.get("detector") == "ring_recovery"
                        else extract_points(image, self.area)
                    )
                    return result
            self.diagnostics = best_stats
            self.diagnostics["attempts"] = len(widths)
            self.detected_points = (
                recover_ring_points(image, self.ring_confidence)
                if self.diagnostics.get("detector") == "ring_recovery"
                else extract_points(image, self.area)
            )
            return result
        result = decode_image(
            image,
            self.grid_size,
            self.width,
            self.tolerance,
            self.area,
            self.encoding,
            self.sns,
            self.diagnostics,
            self.ring_confidence,
        )
        self.detected_points = (
            recover_ring_points(image, self.ring_confidence)
            if self.diagnostics.get("detector") == "ring_recovery"
            else extract_points(image, self.area)
        )
        # Contact/scale changes can invalidate an initial estimate. Retry after
        # several consecutive failed frames rather than retaining an old pose.
        self.retry_count = self.retry_count + 1 if result[0] is None else 0
        if self.auto and self.retry_count >= 10:
            self.calibrated = False
        return result
