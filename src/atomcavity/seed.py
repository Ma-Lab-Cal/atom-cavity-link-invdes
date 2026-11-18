"""The rational seed design (86 cells) and the cell bookkeeping the parametrization relies on."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .constants import MIN_FEATURE_UM

SEED_FILE = Path(__file__).with_name('data') / 'seed_design.json'

# Cell-count breakdown of the seed drawing
N_LEFT_TAPER, N_LEFT_MIRROR, N_DEFECT, N_RIGHT_MIRROR, N_RIGHT_TAPER = 5, 1, 40, 39, 1
N_CELLS = N_LEFT_TAPER + N_LEFT_MIRROR + N_DEFECT + N_RIGHT_MIRROR + N_RIGHT_TAPER      # 86
# Positions are centred on the midpoint of the defect pair (cells 25, 26).
CENTER_LEFT_IDX = N_LEFT_TAPER + N_LEFT_MIRROR + N_DEFECT // 2 - 1                      # 25
N_TABLE = 128                                     # angular samples per hole in the rasterizer
TABLE_ANGLES = np.linspace(0, 2 * np.pi, N_TABLE, endpoint=False)
ABSENT_HOLE_UM = 0.010                            # axis that represents "no hole" (cells 0-3)


def positions_from_lattice(a: np.ndarray) -> np.ndarray:
    """Hole centres x_i = cumsum(a)_i - a_i/2, centred so the defect-pair midpoint is at 0."""
    x = np.cumsum(a) - a / 2.0
    return x - (x[CENTER_LEFT_IDX] + x[CENTER_LEFT_IDX + 1]) / 2.0


def load_seed(path: str | Path = SEED_FILE) -> dict:
    """The seed as numpy arrays: positions, a, sx, sy (um) and the list of removed (sub-120-nm) cells.

    Holes whose smaller axis is below 120 nm would not open in fabrication, so they are rendered absent
    (axes set to ABSENT_HOLE_UM, i.e. solid beam); in the seed these are the taper cells 0-3.
    """
    d = json.loads(Path(path).read_text())
    a = np.asarray(d['lattice_um'], float)
    hp = np.asarray(d['hole_axes_um'], float)
    sx, sy = hp[:, 0].copy(), hp[:, 1].copy()
    mask = np.minimum(sx, sy) < (MIN_FEATURE_UM - 1e-9)
    sx[mask] = ABSENT_HOLE_UM
    sy[mask] = ABSENT_HOLE_UM
    return {'positions': positions_from_lattice(a), 'a': a, 'sx': sx, 'sy': sy,
            'removed_cells': np.where(mask)[0].tolist()}
