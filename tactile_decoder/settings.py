"""Pattern geometry and image thresholds retained from new/settings.py."""

from .microdots import AnotoCodec
from .microdots.mini_sequences import A1, A2, MNS

tape_size = (30, 30)  # mm, height and width
grid_size = 3.0  # mm between grid points
grid_width = 24.2  # pixels between grid points
threshold_POL = 3.5  # pixel tolerance for grid fitting
threshold_area = (10, 220)  # contour area bounds, pixels squared
H = int(tape_size[0] / grid_size)
W = int(tape_size[1] / grid_size)
codec4x4 = AnotoCodec(
    mns=MNS,
    mns_order=4,
    sns=[A1, A2],
    pfactors=(3, 5),
    delta_range=(1, 15),
)
