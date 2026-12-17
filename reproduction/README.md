# Numerical experiments

**Stably Enriched Circular Embedding Methods for Nonsmooth Complex Domains**
Sheng Chen, Jie Shen and Shuai Wu

This directory supports numerical verification of ECEM. Use the source
checkout for these modules and the accompanying reference arrays. The
installed Python package alone contains only the solver.

## Run

From the repository root, in an activated Python environment:

```sh
python3 -m pip install .
export OPENBLAS_NUM_THREADS=1
python3 -m reproduction.check
python3 -m reproduction.plates
python3 -m examples.stokes
python3 -m reproduction.curved_velocity
```

Or run `sh verify.sh` for all of the above plus the unit tests and tutorials.
Use normal Python mode with assertions enabled. The [sample run](verification.txt)
records results from Python 3.12 with NumPy 2.4.4 and SciPy 1.17.1. BLAS,
floating-point precision and SVD implementations can affect the last digits.

## Second-order problems

[check.py](check.py) solves the three second-order model problems with
degree 45, cutoff 14 and ridge parameter 1e-12. The L and slit have unit
loads. The V-notch test compares the complex scattered field at k=10,
without adding the incident field. [crack.py](crack.py) treats the two
coincident faces separately and adds logarithmic mouth functions after
a square-root map. These slit-specific terms are outside the core library.

The same command solves the snowflake and isospectral drum Laplace
problems with g=x², degree 42 and cutoff 6. See [the polygon definitions](../examples/laplace.py).

`data/samples.npz` stores two rows of complex numbers for each of lshape,
crack, notch, snowflake and drum. The first is x+iy and the second is the
archived numerical field. The first three sample every ninth grid point
from index 3, retaining finite interior values with neighbors at ±0.01 in
both axes and excluding |x|≤0.01 for the slit. The Laplace samples use
every tenth grid point. We report the Euclidean norm of the difference
divided by the norm of the reference on the same subset. These checks
do not estimate quadrature-based interior errors.

## Clamped plates

[plates.py](plates.py) uses the direct radial P/Q families, degree 45,
182 regular columns, corner degree cutoff 8.25, ridge parameter 1e-12,
normal trace weight 0.4 and 108 Gauss nodes per half-edge. The V-notched
geometries follow the paper's adaptation of [Zhang, Li, Yi and Yin](https://arxiv.org/abs/2602.04235).

| Domain | (a,b) | Corner columns | Relative interior L² | Boundary value RMS | Normal derivative RMS |
| --- | --- | ---: | ---: | ---: | ---: |
| V225 | (1,1) | 36 | 1.61e-10 | 4.36e-13 | 1.51e-12 |
| V270 | (2,1) | 50 | 4.50e-9 | 2.74e-12 | 7.25e-12 |
| V315 | (4,1) | 50 | 5.79e-7 | 1.92e-9 | 3.87e-9 |
| Cross | (1,4) | 128 | 9.46e-9 | 2.33e-12 | 4.08e-12 |

Each plate NPZ in `data/` contains physical coordinates x,y, area weights
w and values u sampled from the archived degree-85 numerical reference
(ridge parameter 1e-14). The nodes are the original order-38 triangle
quadrature. We recompute the degree-45 solution, evaluate the relative
weighted L² difference and integrate the two boundary traces independently
with order 213 per half-edge, normalized by perimeter. The three V-notches
use extended precision for evaluation where supported. The stored arrays
are float64. The separate API diagnostic combines both traces on another grid.

## Stokes flow

[stokes.py](../examples/stokes.py) uses velocity (ψ_y,−ψ_x). It checks
the moving-lid square against the center value −0.117902311184435 from
[Brubeck and Trefethen](https://arxiv.org/abs/2107.01572), and compares
the step and curved stream functions at (M, tau) = (52,7) and (62,8).
The step comparison in check.py uses the finer solution and a centered
difference with h=1e-4. The keys step_x, step_y, step_weights and
step_reference_velocity store 2048 quadrature samples of the ECEM
reference calculation. The reported velocity difference is weighted.

[curved_velocity.py](curved_velocity.py) fits no-slip velocity with
degree 192, cutoff 9, 80 corner columns and 849 active unknowns after
removing the constant gauge. Use 560 Gauss nodes per edge for training
and 1009 for validation. The weighted velocity RMS is approximately
1.64e-8 without curvature and 9.97e-10 with curvature. The reported
change on 1220 interior points compares two numerical solutions.

## Scope and external work

The numerical arrays are reference samples from the authors' calculations.
The scripts recompute ECEM solutions against those fixed samples. They do
not regenerate the higher-degree reference solves, all convergence and
conditioning curves, timing tables, pressure plots or the third-party
comparison runs. No Lightning sources, translations or MATLAB archives
are included. See the [Lightning project](https://people.maths.ox.ac.uk/trefethen/lightning.html)
and [Lightning Stokes paper](https://people.maths.ox.ac.uk/trefethen/stokes.pdf)
for the comparison methods.
