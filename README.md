# ECEM

**Enriched circular embedding for elliptic equations on nonsmooth domains**

[Quick start](#install-and-solve) · [Examples](#examples) · [Paper experiments](reproduction/README.md) · [Citation](CITATION.cff)

![Computed field contours on an L-shaped domain, a notched plate and a curved cavity](examples/fields.png)

ECEM is a Python package for second- and fourth-order problems on planar
domains. It combines a spectral particular solution on an enclosing disk
with regular modes and corner singular functions. A weighted boundary
least-squares solve determines the expansion coefficients.

The software accompanies *Stably Enriched Circular Embedding Methods for
Nonsmooth Complex Domains* by Sheng Chen, Jie Shen and Shuai Wu.

## Install and solve

Use Python 3.10 or later. Run the following in a virtual environment.

```sh
git clone https://github.com/Shuai-Wu-math/ECEM.git
cd ECEM
python3 -m pip install -e .
```

```python
import ecem

u = ecem.second_order("L", kappa=1, f=1, M=45, tau=14)
print(u(-0.2, 0.3))
print(u.summary())
u.plot().figure.savefig("lshape.png")
```

A smooth load can be supplied as a NumPy function. Here the exact solution
is sin(x) cos(y), which makes a useful installation check.

```python
import numpy as np
from ecem import Polygon, poisson

square = Polygon([(-1,-1), (1,-1), (1,1), (-1,1)])
def exact(x, y):
    return np.sin(x) * np.cos(y)

u = poisson(square, f=lambda x, y: 2 * exact(x, y), g=exact)
print(abs(u(.25, .5) - exact(.25, .5)))
```

## Choose the operator

| Function | Equation | Boundary data |
| --- | --- | --- |
| `laplace(d, g)` | −Δu = 0 | u = g |
| `poisson(d, f, g=0)` | −Δu = f | u = g |
| `second_order(d, kappa, f, g)` | −Δu + κu = f | u = g |
| `biharmonic(d, f, g0, g1)` | Δ²u = f | u = g0, ∂ₙu = g1 |
| `fourth_order(d, a, b, f, g0, g1)` | Δ²u − aΔu + bu = f | u = g0, ∂ₙu = g1 |

Omitted boundary data are zero. Use scalars or vectorized functions of
`(x, y)`. A normal derivative function takes `(x, y, nx, ny)`, where the
normal points outwards. Lists give separate data in edge order. For example,
`laplace(square, [-1, lambda x,y: y, 1, lambda x,y: y])` returns u = y.

**Arnoldi is automatic.** Only κ = 0 or a = b = 0 invokes weighted Arnoldi.
This includes Poisson and the Stokes stream-function examples. Every other
operator uses direct radial functions, including the case with one zero
factor. Read `u.arnoldi`, `u.regular_dof` and `u.corner_dof` to check the solve.

```python
plate = ecem.fourth_order("L", a=2, b=1, f=1, M=45, tau=8.25,
                         boundary_points=108)
print(plate.summary())
```

## Geometry and accuracy

* Give vertices once, without repeating the first. Set `center=(x,y)` and
  `radius=R` on the polygon if needed. The center must lie inside, and
  the disk must enclose the boundary. Run `d.plot()` to inspect the domain.
* For a piecewise smooth outline use `Domain([Line(...), Arc(...), Curve(...)])`.
  Curve takes x, y, dx, dy on [0,1]. Arc angles are in radians. Containment
  and exterior cut checks use a sampled outline. Avoid self-intersections,
  holes, cusps and domains where a corner branch cut enters the interior.
* `M` is the largest regular angular degree (the paper's m), giving 2M+1
  or 4M+2 regular columns. `tau` selects corner exponents. Use zero to
  turn enrichment off. The plate experiments use 8.25 as the cutoff
  for the target H⁹ remainder. `logs=False` omits second-order integer
  logarithmic branches, as in the scattering example.
* `boundary_points` is the Gauss order per side for second order, per
  half-side for plates. `grading` defaults to 2.6 and 3 respectively.
  A smooth one-piece closed curve uses periodic sampling. `beta=0.4`
  weights the normal trace. `alpha=1e-12` sets the ridge filter
  σ/(σ²+α²) after column normalization.
* For callable f, `N` (default 64) sets both the radial dimension and
  highest Fourier mode of the disk solution. Supply a smooth function
  on the entire enclosing disk, or pass `extension(x,y)` agreeing with
  the load inside the domain. Constant loads use analytic particular solutions.
  A custom `particular(x,y)` overrides both. For plates you can supply its
  `particular_normal(x,y,nx,ny)` or allow a finite difference near the boundary.
* Evaluate only inside the domain. `u.gradient(x,y,h=1e-5)` uses centered
  differences. Keep the stencil inside. Plots show magnitude for complex fields.
  The validation residual combines weighted traces on a new grid. It does
  not certify interior accuracy. Check refinement, especially at high
  wavenumber or near disk or domain resonances. No automatic resonance
  detection or adaptive accuracy control is provided.

## Curved corners

At a corner ECEM follows both incident arcs away from the vertex. It expands
each side in a local parameter with unit initial speed and matches successive
boundary coefficients. The leading exponents still come from the tangent
wedge. Corrections share the amplitude of the leading branch, so they add
no independent unknowns. This leaves the interior operator unchanged.

```python
import ecem

# A parabolic lower edge running from (0,0) to (1,0).
bottom = ecem.Curve(
    lambda t: t, lambda t: .12*t*(t-1),
    lambda t: 1, lambda t: .12*(2*t-1),
    derivative=lambda order,t: .24j if order == 2 else 0j,
)
d = ecem.Domain([bottom, ecem.Line((1,0),(1,1)),
                 ecem.Line((1,1),(0,1)), ecem.Line((0,1),(0,0))])
u = ecem.biharmonic(d, f=1, M=32, tau=7)
print(u.summary())
```

* Lines and circles supply analytic Taylor coefficients. On a user curve,
  `derivative(order,t)` gives the complex derivative of x(t)+i y(t), without
  factorial scaling, for orders 2 through floor(tau)+1 at t=0 or 1.
  If omitted, a one-sided difference of the tangent supplies only a quadratic
  approximation. Supply the higher derivatives for higher-order matching.
* `domain.corner_jets(depth)` returns the normalized outgoing and reversed
  incoming series keyed by complex vertex. The convention is
  z(s)−z(0)=d s (1+c₁s+c₂s²+…), with d the unit outgoing direction.
* Dirichlet corrections include order derivatives at resonances. Clamped
  corrections match both value and transverse derivative. A singular plate
  recurrence with incompatible right-hand side raises an error.
* `tau` limits the retained degrees. A branch close to the cutoff may have
  no retained correction. Use `curvature=False` to compare with tangent-only
  geometry. Smooth joins have no corner branch. This does not handle cusps
  or arbitrary self-intersecting boundaries.
* Run `OPENBLAS_NUM_THREADS=1 python3 -m reproduction.curved_velocity`
  to compare the two dictionaries using the same 849 velocity unknowns
  on the paper's contraction. The generic stream-function solver also
  includes the constant mode and reports a combined trace residual.

## Numerical implementation

The angular FFT decouples the disk problem. For mode m ≥ 0 and normalized
radius ρ, the Jacobi basis is ρᵐ(1−ρ²)ᑫ Pₙ⁽ᑫ˒ᵐ⁾(2ρ²−1), with q=1 or 2.
The principal energy is diagonal. Lower-order terms give tridiagonal or
pentadiagonal systems. Positive and negative modes share each factorization.
The boundary correction uses a separate homogeneous basis. For plates,
all descendants of a corner branch share one amplitude per real component.

## Examples

Run the modules from the repository root, for example
`python3 -m examples.01_poisson`.

| Example | What to try |
| --- | --- |
| [01 Poisson](examples/01_poisson.py) | Solve and plot a constant load on an L-shaped domain |
| [02 Polygon](examples/02_polygon.py) | Set a different trace on each side |
| [03 Curved domain](examples/03_curved_domain.py) | Supply a parabolic wall and its derivatives |
| [04 Helmholtz](examples/04_helmholtz.py) | Check a complex plane wave with a nonconstant load |
| [05 Clamped plate](examples/05_clamped_plate.py) | Solve a repeated-root problem and inspect the column counts |
| [06 Stokes](examples/06_stokes.py) | Evaluate velocity from a stream function |

## Tests and paper experiments

Run `sh verify.sh` from this checkout. It runs the tests, examples and
numerical comparisons without downloading data. The [experiment guide](reproduction/README.md)
explains the reference samples, error norms and scope of each comparison.
Regenerate the preview with `python3 -m examples.preview`.

## Citation and license

If ECEM contributes to your work, please cite the paper above and the
[software version](CITATION.cff) you used. This repository is distributed
under the [MIT License](LICENSE). External libraries and linked software
retain their respective licenses.
