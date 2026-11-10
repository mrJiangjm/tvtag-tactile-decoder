"""Paper Algorithm 1: pair angles, periodic clustering and offset-template fit."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist

from .tvtag_codec import OFFSETS, rotation


def wrap(delta):
    """Shortest signed displacement on the unit torus."""
    return (np.asarray(delta) + 0.5) % 1.0 - 0.5


def circular_mean(values, axis=0):
    angles = np.asarray(values) * (2 * np.pi)
    return np.mod(
        np.arctan2(np.sin(angles).mean(axis=axis), np.cos(angles).mean(axis=axis)) / (2 * np.pi),
        1.0,
    )


@dataclass
class Alignment:
    theta: float
    phase: np.ndarray
    error: float
    point_error: float


def cluster_centers(modulo, radius):
    # C-level condensed pair distances avoid constructing an N x N x 2 array.
    dx = pdist(modulo[:, :1], metric="cityblock")
    dy = pdist(modulo[:, 1:], metric="cityblock")
    distances = np.hypot(np.minimum(dx, 1.0 - dx), np.minimum(dy, 1.0 - dy))
    tree = linkage(distances, method="complete")
    # Cut this freshly generated monotone complete-linkage tree directly.
    # This is the same distance cut as fcluster, without validating the same
    # linkage matrix several times for every candidate rotation.
    nodes = [(i,) for i in range(len(modulo))]
    active = set(range(len(modulo)))
    for left, right, distance, _ in tree:
        if distance > radius:
            break
        left, right = int(left), int(right)
        node_id = len(nodes)
        nodes.append(nodes[left] + nodes[right])
        active.remove(left)
        active.remove(right)
        active.add(node_id)
    retained = [nodes[index] for index in sorted(active)]
    if len(retained) > 4:
        minimum = max(2, int(np.ceil(len(modulo) * 0.04)))
        retained = [group for group in retained if len(group) >= minimum]
        if sum(map(len, retained)) / len(modulo) < 0.8:
            return None
    if len(retained) < 2 or len(retained) > 4:
        return None
    return np.array([circular_mean(modulo[list(group)]) for group in retained])


def align_lattice(points, spacing, cluster_radius=0.12, angle_hint=None, angle_range=3.0):
    """Return valid alignments ranked by the paper's toroidal center residual.

    points use centered image coordinates (x right, y down). phase is the measured
    modulo translation tau: q ~= integer + tau + directional offset. The
    correction added before rounding is -tau (see paper sign convention note).
    """
    p = np.asarray(points, dtype=float) / spacing
    if len(p) < 9:
        return []
    pairs = p[np.triu_indices(len(p), 1)[1]] - p[np.triu_indices(len(p), 1)[0]]
    pairs = pairs[np.linalg.norm(pairs, axis=1) > 0.75]
    if not len(pairs):
        return []
    angles = np.mod(np.arctan2(pairs[:, 1], pairs[:, 0]), np.pi / 2)
    # Merge numerically near-identical candidates at 0.1 degree resolution.
    _, chosen = np.unique(np.round(np.degrees(angles), 1), return_index=True)
    candidates = angles[chosen]
    if angle_hint is not None:
        # Candidates still come from this frame's observed point pairs.
        # Periodic distance handles a hint crossing 0/90 degrees.
        difference = (np.degrees(candidates) - angle_hint + 45.0) % 90.0 - 45.0
        candidates = candidates[np.abs(difference) <= angle_range]
    hypotheses = []
    assignments = {
        k: np.array([OFFSETS[list(a)] for a in permutations(range(4), k)]) for k in (2, 3, 4)
    }
    for theta in candidates:
        q = p @ rotation(-theta).T
        centers = cluster_centers(q % 1.0, cluster_radius)
        if centers is None:
            continue
        templates = assignments[len(centers)]
        phases = circular_mean(centers[None] - templates, axis=1)
        residuals = wrap(centers[None] - phases[:, None] - templates)
        errors = np.sum(residuals**2, axis=(1, 2))
        for index in np.argsort(errors)[:4]:
            if errors[index] > len(centers) * (cluster_radius / 2) ** 2:
                continue
            phase = phases[index]
            point_deltas = wrap(q[:, None] - phase - OFFSETS[None])
            point_residuals = np.min(np.sum(point_deltas**2, axis=2), axis=1)
            kept = max(9, int(np.ceil(len(point_residuals) * 0.8)))
            point_error = float(np.sort(point_residuals)[:kept].mean())
            if point_error > (cluster_radius / 2) ** 2:
                continue
            hypotheses.append(Alignment(float(theta), phase, float(errors[index]), point_error))
    return sorted(hypotheses, key=lambda h: (h.error, h.point_error))
