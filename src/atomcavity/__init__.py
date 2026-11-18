"""Inverse design of a SiN nanobeam cavity for a heralded atom-photon interface (87Rb D2).

Modules:
    geometry     design parameters -> layout (hole centres and axes, beam edge)
    raster       layout -> permittivity on the FDTD grid
    fields       differentiable FDTD (fdtdx) field solve with a reversible adjoint, bridged to torch
    ringdown     forward-only ring-down: resonance, Q, kappa, beta
    tweezer      810-nm tweezer solve and the atom's thermal cloud
    cavity_qed   field -> C on the atom box, kappa, beta
    objective    heralded pair rate at a target HOM visibility, or the visibility at a target rate
    fab          fabrication penalties (120-nm features)
    problem      everything above wired into one differentiable forward pass
    optimize     the optimization / scoring driver (python -m atomcavity.optimize)
    fieldmap     cavity coupling and tweezer potential on the planes through the trap (python -m atomcavity.fieldmap)
    analysis     re-scoring of saved objective inputs (curves, trade-off, detuning)
"""
__version__ = '1.1.0'
