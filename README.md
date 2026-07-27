# Census-wave asymptotics for zero-group-velocity valleys in anisotropic plates

Code and data accompanying

> H. Cong, T. Sheng, Y. Li, B. Zhao, W. Shi, J. Li, J. Tan,
> *Point-source Green functions near zero-group-velocity valleys in anisotropic
> plates: census waves, universal ring-down crossover and crescent caustics*,
> submitted to **Ultrasonics** (2026).

Everything in the paper — every number in the tables, every figure, and the
supplementary material — is produced by the three scripts in `scripts/`.
Running them from a clean checkout reproduces the shipped figures byte for byte.

---

## Quick start

```bash
git clone https://github.com/<user>/zgv-census-waves.git
cd zgv-census-waves
pip install -r requirements.txt
python reproduce_all.py            # ~6 min on one core
```

Outputs are written to `data/output/` and `figures/`. Nothing else is needed:
the two ZGV calibration seeds in `data/input/` are the only inputs.

To run a single stage (from the repository root):

```bash
PYTHONPATH=. python scripts/01_certify_census.py
```

---

## What the scripts do

| script | runtime | produces |
|---|---|---|
| `01_certify_census.py` | ~70 s | census certification for both symmetry classes → `results_17.json`, `valley_*.npz` |
| `02_make_figures.py` | ~30 s | the nine figures of the main text → `figures/fig_t2_1..9.pdf` |
| `03_supplement_data.py` | ~210 s | supplementary data and Fig. S1 → `results_18.json`, `figures/fig_S1.pdf` |

`01` must run before `02` and `03`, which both consume `valley_*.npz`.

---

## Map from the paper to the code

| paper item | script | key output |
|---|---|---|
| Fig. 1 (census wavefields, Si and T700) | `02` | `fig_t2_6.pdf` |
| Fig. 2 (temporal crossover, spatial cut) | `02` | `fig_t2_1.pdf` |
| Fig. 3 (waveform and beat envelope) | `02` | `fig_t2_3.pdf` |
| Fig. 4 (beat-period scaling) | `02` | `fig_t2_7.pdf` |
| Fig. 5 (iso-frequency contour evolution) | `02` | `fig_t2_4.pdf` |
| Fig. 6 (group-direction map, skew) | `02` | `fig_t2_5.pdf` |
| Fig. 7 (crescent contour, caustics, backward zoom) | `02` | `fig_t2_2.pdf` |
| Fig. 8 (second symmetry class) | `02` | `fig_t2_8.pdf` |
| Fig. 9 (convergence certificate) | `02` | `fig_t2_9.pdf` |
| Table 1 (material, valley, census) | `01` | `results_17.json` |
| Table 2 (certification) | `01` | `results_17.json` |
| Suppl. S3, S4 + Table S1 + Fig. S1 | `03` | `results_18.json`, `fig_S1.pdf` |
| Suppl. S6 (robustness) | `03` | `results_18.json → S6_robustness` |
| Suppl. S7 (census tables) | `03` | `results_18.json → S7_census` |

---

## Certified results

Reproduced by `01_certify_census.py`; both classes pass all acceptance criteria.

| | Si (001), cubic | T700/epoxy UD, transversely isotropic |
|---|---|---|
| in-plane point group | 4mm | 2mm |
| census waves | 8 (4 minima + 4 saddles) | 4 (2 minima + 2 saddles) |
| ΔΩ | 0.01330 | 0.20943 |
| beat period / (2π/ΔΩ) | 1.0039 | 1.0039 |
| convergence order of Theorem 1 | −1.006 | −0.926 |
| relative L² error at *t*ΔΩ = 800 | 0.34 % | 5.29 % |
| max power-flux skew | 82.9° | 85.9° |

The theoretical convergence order implied by the *O*(*t*⁻²) remainder is −1.

---

## Layout

```
zgvcensus/            importable package
  census.py           valley model, census detection, reference integral,
                      census-wave asymptotics, crescent geometry
  waveguide.py        spectral-collocation pencil, bordered Newton ZGV solver
  chebyshev.py        Chebyshev differentiation matrices
  plotstyle.py        figure style (fonts, palette, sizes)
  paths.py            data and figure locations
scripts/              the three reproduction stages
data/input/           ZGV calibration seeds for Si and T700
data/output/          generated: certification results, valley samples
figures/              generated: PDF + PNG
legacy/               superseded and diagnostic code, see legacy/README.md
```

---

## Two implementation pitfalls

Both are documented in Secs. S3 and S4 of the supplementary material, and both
were present in earlier versions of this code (kept in `legacy/`). They are worth
stating here because either one is easy to reintroduce.

**1. Do not double-count the polar Jacobian.** The census prefactor in Cartesian
wavenumber coordinates is `A_j / sqrt(|det H_j|)`. The tangential entry of `H_j`
already carries a factor `1/k_0²`, so multiplying by `k_j` — natural if one is
thinking in polar coordinates — inserts a spurious factor. The two consistent
forms are

```
A_j / sqrt(|det H_j|)  ==  k_j A_j / sqrt(omega'' * |Omega_0''|)
```

The error does not decay with time: it is a fixed factor per census term.

**2. Compare like with like.** The census parameters and the reference wavenumber
integral must come from the *same* valley model. Taking the census frequencies
from the raw directional sweep while the reference uses the smoothed valley
introduces a mismatch `dOmega`, hence a phase error `dOmega * t` that grows
linearly. A residual that first falls and then rises looks exactly like a failure
of the isolated-stationary-point asymptotics; it is not. `03_supplement_data.py`
separates the two effects in a 2×2 design (Table S1, Fig. S1).

---

## Environment

Developed and run with Python 3.12, NumPy 2.4.4, SciPy 1.17.1, Matplotlib 3.10.8
on Linux. NumPy ≥ 2.0 is required (`np.trapezoid`). No compiled extensions, no
GPU, no network access needed.

The figures are generated at their final print size with `savefig.bbox` disabled,
so that the scale factor in the manuscript is exactly 1 and the font sizes in the
PDF are the font sizes on the page.

---

## Citation

If you use this code, please cite the paper above. A companion paper establishes
the symmetry classification of the directional ZGV set that this work builds on:

> T. Sheng, Y. Li, H. Cong, B. Zhao, W. Shi, J. Li, J. Tan,
> *A symmetry census of zero-group-velocity resonances in anisotropic plates* (2026).

---

## License

**To be chosen by the authors before publication.** For code accompanying a
paper, MIT or BSD-3-Clause is usual; if the data should carry a separate license,
CC-BY-4.0 is a common choice. Add the chosen text as `LICENSE` and state it here.
