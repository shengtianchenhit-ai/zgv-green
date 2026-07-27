# Legacy and diagnostic code

Nothing here is needed to reproduce the paper. It is kept for provenance.

## `run15_green_caustics.py`, `figs_t2.py`, `figs_t2_extra.py`, `figs_t2_extra2.py`

Superseded. These scripts produced an earlier version of the figures and contain
two defects that are documented in Sec. S3 and S4 of the supplementary material:

1. the census prefactor carried a spurious factor `k_j`, double-counting the polar
   Jacobian already contained in `det H_j`;
2. the census parameters were taken from the raw directional sweep while the
   reference integral used the smoothed valley, so a frequency mismatch of order
   `1e-5` produced a phase error growing linearly in time.

Together these mimicked a breakdown of the isolated-stationary-point asymptotics.
The corrected implementation is `zgvcensus/census.py`.

## `p2_core.py`, `lamb_core.py`

Not used by the current pipeline. `lamb_core.py` is an independent high-precision
(mpmath) solver for the isotropic Rayleigh–Lamb determinant, retained as a
benchmark; `p2_core.py` provides Clenshaw–Curtis weights used only by `run15`.

## `diagnostics/`

The probe scripts written while tracking down the two defects above. They import
from the old flat module layout and will not run against `zgvcensus/` without
edits. The same experiments are reproduced, with the corrected implementation, by
`scripts/03_supplement_data.py`.
