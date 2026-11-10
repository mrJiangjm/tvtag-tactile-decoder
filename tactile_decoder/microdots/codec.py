import numpy as np

from . import integer
from .exceptions import DecodingError


def _make_cyclic(seq: np.ndarray, order: int) -> np.ndarray:
    """Appends the first order-1 characters to make cyclic positions
    locatable."""
    return np.concatenate((seq, seq[: order - 1]))


class AnotoCodec:
    """Position decoder derived from the original py-microdots AnotoCodec."""

    def __init__(
        self,
        mns: list[int],
        mns_order: int,
        sns: list[list[int]],
        pfactors: list[int],
        delta_range: tuple[int, int],
    ) -> None:
        """Initialize the Anoto codec.

        Params
            mns: a binary quasi de Bruijn sequence QB(2,n,m) of order n and
                length m that acts as the main number sequence (MNS).
            mns_order: the order or the MNS.
            sns: a list of secondary number sequences which are also
                quasi de Bruijn sequences or order n-1. The lengths
                of these sequences should be relatively prime.
            delta_range: a range of possible difference values. Inclusive
                on both ends.
            pfactors: the sequence of prime factors to decompose
                difference values into.
        """
        self.mns = np.asarray(mns, dtype=np.int8)
        self.mns_length = len(self.mns)
        self.mns_cyclic = _make_cyclic(mns, order=mns_order)
        self.mns_cyclic_bytes = self.mns_cyclic.tobytes()
        self.mns_order = mns_order
        self.sns_order = mns_order - 1
        self.sns = [np.asarray(s, dtype=np.int8) for s in sns]
        self.sns_lengths = [len(s) for s in self.sns]
        self.sns_cyclic = [_make_cyclic(s, self.sns_order) for s in self.sns]
        self.sns_cyclic_bytes = [seq.tobytes() for seq in self.sns_cyclic]
        self.num_basis = integer.NumberBasis(pfactors)
        self.crt = integer.CRT(self.sns_lengths)
        self.delta_range = delta_range

    def decode_position(self, bits: np.ndarray) -> tuple[int, int]:
        """Decodes the (N,M,2) bitmatrix into a 2D location.

        The location is with respect to the section tile. The section tiling info
        can be computed afterwards using decode_section.

        Params:
            bits: (N,M,2) matrix of bits. N,M need to be greater than or
                equal to order of MNS.

        Returns:
            loc: 2D (x,y) location wrt to section coordinate system
        """
        bits = np.asarray(bits)
        self._assert_bitmatrix_shape(bits)
        bits = bits[: self.mns_order, : self.mns_order].astype(np.int8)
        x = self._decode_position_along_direction(bits[..., 0].T)
        y = self._decode_position_along_direction(bits[..., 1])
        return (x, y)

    def _assert_bitmatrix_shape(self, bits: np.ndarray, min_size: int = None):
        if bits.ndim != 3:
            raise DecodingError(f"Excepted a (M,N,2) matrix, but got {bits.shape}")
        N, M, C = bits.shape
        if min_size is None:
            min_size = self.mns_order
        if N < min_size or M < min_size or C != 2:
            raise DecodingError(
                f"Excepted at least a matrix of size ({min_size},{min_size},2) matrix, but got {bits.shape}"
            )

    def _decode_position_along_direction(self, bits: np.ndarray) -> int:
        """Decodes the position along a single direction.

        It is assumed that the MNS is along rows. So, if you decode the x-direction
        make sure to transpose the bitmatrix before passing to this method.

        Params:
            bits: (M,M) matrix where M equals the order of the MNS sequence. It is
                assumed that the MNS is repeated along rows of the given matrix. That
                is, for decoding the x-direction one should transpose the bitmatrix
                before passing it to this method.

        Returns:
            pos: position along the direction up to an unknown section tile.
        """
        locs = np.array([self.mns_cyclic_bytes.find(s.tobytes()) for s in bits], dtype=np.int32)
        if (locs < 0).any():
            raise DecodingError("Failed to find at least one partial sequence in MNS")
        deltae = np.remainder(locs[1:] - locs[:-1], self.mns_length)
        if not np.logical_and(deltae >= self.delta_range[0], deltae <= self.delta_range[1]).all():
            raise DecodingError("At least one delta value is not within required range")
        deltae -= self.delta_range[0]
        coeffs = self.num_basis.project(deltae).astype(np.int8)
        ps = [s.find(a.tobytes()) for s, a in zip(self.sns_cyclic_bytes, coeffs.T)]
        p = self.crt.solve(ps)
        return p
