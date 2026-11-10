"""Finite 3x3 TVtag codebook from the supplied paper's optimized qDB sequences."""

import numpy as np

from .microdots.exceptions import DecodingError

DEFAULT_MNS = (0, 0, 0, 1)
DEFAULT_SNS = (0, 3, 2, 1, 0, 1, 1, 3, 1)
# Two-bit symbols: N=0, W=1, E=2, S=3; image coordinates use y downward.
OFFSETS = np.array(((0, -1 / 6), (-1 / 6, 0), (1 / 6, 0), (0, 1 / 6)))


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, -s), (s, c)))


def canonical_patch(matrix, quarter_turns):
    """Undo a physical CCW rotation, including symbol directions, on image-coordinate grids.

    Return the canonical patch and the minimum rotated local corner. Array rows
    index increasing image Y, consistent with the existing decoder.
    """
    r = np.rint(rotation(-quarter_turns * np.pi / 2)).astype(int)
    size = matrix.shape[0]
    coords = np.array([(x, y) for y in range(size) for x in range(size)])
    transformed = coords @ r.T
    corner = transformed.min(axis=0)
    canonical = np.empty((size, size), np.uint8)
    directions = OFFSETS @ r.T
    mapping = np.argmin(np.linalg.norm(directions[:, None] - OFFSETS[None], axis=2), axis=1)
    for (x, y), value in zip(transformed - corner, matrix.ravel()):
        canonical[y, x] = mapping[value]
    return canonical, corner


class TVTagCodec:
    """Strict exact-match decoder, with all finite tag boundaries enforced.

    Direct phase increments (SNS, without +1) and zero initial phase reproduce
    the paper's example. Codebook lookup is equivalent to identifying the two
    MNS phases and the SNS substring, and also enforces actual finite bounds.
    """

    window_size = 3
    origin = np.array((0.5, 0.5))

    def __init__(self, sns=DEFAULT_SNS):
        raw = np.asarray(sns)
        if raw.ndim != 1 or len(raw) < 2 or not np.isin(raw, [0, 1, 2, 3]).all():
            raise ValueError("SNS must have at least two integer symbols from 0,1,2,3")
        self.sns = raw.astype(int)
        self.size = len(raw) + 1
        phases = np.r_[0, np.cumsum(self.sns) % 4]
        indices = np.arange(self.size)
        xbits = np.array(DEFAULT_MNS)[(indices[:, None] + phases[None, :]) % 4]
        self.symbols = (xbits + 2 * xbits.T).astype(np.uint8)
        self.lookup = {}
        self.records = []
        for y in range(self.size - 2):
            for x in range(self.size - 2):
                patch = self.symbols[y : y + 3, x : x + 3]
                key = patch.tobytes()
                if key in self.lookup:
                    raise ValueError("SNS has duplicate 3x3 windows")
                self.lookup[key] = (x, y)
                for k in range(4):
                    observed, _ = canonical_patch(patch, -k)
                    self.records.append(observed.ravel())
        records = np.asarray(self.records)
        if len(np.unique(records, axis=0)) != len(records):
            raise ValueError("SNS has rotationally ambiguous 3x3 windows")
        # Validate the paper's single-symbol error detection constraint.
        for i, record in enumerate(records):
            if np.any(np.count_nonzero(records[i + 1 :] != record, axis=1) < 2):
                raise ValueError("SNS violates minimum rotational Hamming distance 2")
        self._build_decode_table()

    def _build_decode_table(self):
        self._oriented_lookup = {}
        size = self.window_size
        for key, pos in self.lookup.items():
            canonical = np.frombuffer(key, dtype=np.uint8).reshape(size, size)
            for k in range(4):
                observed, _ = canonical_patch(canonical, -k)
                _, corner = canonical_patch(observed, k)
                result = (k, np.asarray(pos) - corner)
                self._oriented_lookup.setdefault(observed.tobytes(), []).append(result)

    def decode(self, matrix, quarter_turns):
        matrix = np.asarray(matrix)
        if (
            matrix.shape != (self.window_size, self.window_size)
            or not np.isin(matrix, [0, 1, 2, 3]).all()
        ):
            raise DecodingError("Expected a complete symbol matrix")
        for k, pos in self._oriented_lookup.get(matrix.astype(np.uint8).tobytes(), ()):
            if k == quarter_turns % 4:
                return pos.copy()
        raise DecodingError("Window does not belong to this tag and orientation")


class LegacyTagCodec(TVTagCodec):
    """Finite 4x4 codebook for the user's existing new/ tag, with paper alignment."""

    window_size = 4
    origin = np.array((1.0, 1.0))

    def __init__(self):
        from . import settings

        codec = settings.codec4x4
        self.size = min(settings.H, settings.W)

        def phases(size):
            result = [0]
            for pos in range(size - 1):
                coeffs = np.array([seq[pos % len(seq)] for seq in codec.sns])
                delta = codec.num_basis.reconstruct(coeffs[None])[0] + codec.delta_range[0]
                result.append((result[-1] + delta) % codec.mns_length)
            return np.asarray(result)

        phase = phases(self.size)
        indices = np.arange(self.size)
        xbits = codec.mns[(indices[:, None] + phase[None]) % codec.mns_length]
        self.symbols = (xbits + 2 * xbits.T).astype(np.uint8)
        self.lookup = {}
        for y in range(self.size - self.window_size + 1):
            for x in range(self.size - self.window_size + 1):
                key = self.symbols[y : y + self.window_size, x : x + self.window_size].tobytes()
                if key in self.lookup:
                    raise ValueError("Legacy tag has duplicate code windows")
                self.lookup[key] = (x, y)
        self._build_decode_table()
