"""Physical constants, device constants and design bounds (SI unless noted; lengths in micrometres).

Frequencies in "sim units" are 1/wavelength in 1/um (c = 1), the convention used by the FDTD helpers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ── physics ───────────────────────────────────────────────────────────────────────────────────────────────────────
C0_UM = 299792458.0 * 1e6                 # speed of light, um/s
LAMBDA_D2_UM = 0.780241                   # 87Rb D2 wavelength, um
F_D2 = 1.0 / LAMBDA_D2_UM                 # D2 frequency, sim units (1/um)
F_D2_HZ = C0_UM / LAMBDA_D2_UM            # D2 frequency, Hz
HBAR = 1.054571817e-34                    # J s
EPS0_SI = 8.8541878128e-12                # F/m
DIPOLE_MOMENT_CYCLING = 3.58e-29 * np.sqrt(0.5)   # C m, sigma+ cycling transition (Steck)
GAMMA_RB = 2 * np.pi * 6.0666e6           # D2 natural linewidth, rad/s

# ── device ────────────────────────────────────────────────────────────────────────────────────────────────────────
WIDTH_UM = 0.41                           # nominal beam width
THICKNESS_UM = 0.15                       # slab thickness
N_SIN = 1.9989                            # SiN refractive index
EPS_SIN = N_SIN ** 2
EPS_AIR = 1.0

# ── design variables: sigmoid bounds (um) and the beam-edge basis ────────────────────────────────────────────────
A_BOUNDS = (0.22, 0.42)                   # lattice constant
SX_BOUNDS = (0.008, 0.30)                 # hole full axis along the beam
SY_BOUNDS = (0.008, 0.36)                 # hole full axis across the beam
W_HALF_BOUNDS = (0.150, 0.300)            # beam half-width knots
SIGMA_EDGE_UM = 0.15                      # Gaussian RBF width of the per-cell edge knots
W0_UM = 0.41                              # nominal beam width the edge profile relaxes to

# ── the seed's cell bookkeeping ──────────────────────────────────────────────────────────────────────────────────
N_CELLS = 86
ABSENT_CELLS = [0, 1, 2, 3]               # sub-120-nm taper holes of the seed drawing: rendered solid, never optimized
MIN_FEATURE_UM = 0.120
OPTIM_MASK_SX = [i not in ABSENT_CELLS for i in range(N_CELLS)]
OPTIM_MASK_SY = list(OPTIM_MASK_SX)

# ── fabrication penalties ────────────────────────────────────────────────────────────────────────────────────────
PENALTY_SCALE_UM = 0.0012                 # softplus scale of the distance barriers


@dataclass
class PenaltyClass:
    """One fabrication-constraint penalty: enabled flag, threshold (um) and weight."""
    enabled: bool = True
    threshold_um: float = 0.120
    weight: float = 10.0


@dataclass
class SmoothnessClass:
    """Second-difference smoothness regularizer."""
    enabled: bool = True
    weight: float = 0.01


@dataclass
class PenaltyConfig:
    """Hole axes, gaps between holes and hole-to-edge rails >= 120 nm, plus weak smoothness terms on the lattice
    constants and the width knots."""
    hole_axis: PenaltyClass = field(default_factory=lambda: PenaltyClass(threshold_um=0.120, weight=10.0))
    x_gap: PenaltyClass = field(default_factory=lambda: PenaltyClass(threshold_um=0.120, weight=10.0))
    rail: PenaltyClass = field(default_factory=lambda: PenaltyClass(threshold_um=0.120, weight=10.0))
    smooth_a: SmoothnessClass = field(default_factory=lambda: SmoothnessClass(weight=0.01))
    smooth_w: SmoothnessClass = field(default_factory=lambda: SmoothnessClass(weight=0.01))


DEFAULT_PENALTY_CFG = PenaltyConfig()
