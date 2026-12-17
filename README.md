# Enriched Circular Embedding Method (ECEM)

**Enriched Circular Embedding Method (ECEM)** is a Python package for solving second- and fourth-order constant-coefficient elliptic equations on irregular planar domains. Based on high-order spectral methods, ECEM typically achieves an accuracy of 1e-8 or better in less than one second. It supports polygonal domains as well as domains with curved and piecewise smooth boundaries.

The software accompanies *Stably Enriched Circular Embedding Methods for Nonsmooth Complex Domains* by Sheng Chen, Jie Shen and Shuai Wu.

[Quick start](#install-and-solve) · [Examples](#examples) · [Paper experiments](reproduction/README.md) · [Citation](CITATION.cff)

![Computed field contours on an L-shaped domain, a notched plate and a curved cavity](examples/fields.png)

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

The following example solves a Poisson equation with a nonconstant right-hand side and nonhomogeneous Dirichlet boundary conditions. The exact solution is used to check the numerical accuracy.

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

ECEM currently supports several types of elliptic equations, as listed in the table below. More governing equations and boundary conditions will be supported in future releases.

| Function | Equation | Boundary conditions |
| --- | --- | --- |
| `laplace(d, g)` | $-\Delta u=0$ | $u=g$ |
| `poisson(d, f, g=0)` | $-\Delta u=f$ | $u=g$ |
| `second_order(d, kappa, f, g)` | $-\Delta u+\kappa u=f$ | $u=g$ |
| `biharmonic(d, f, g0, g1)` | $\Delta^2 u=f$ | $u=g_0,\quad \partial_n u=g_1$ |
| `fourth_order(d, a, b, f, g0, g1)` | $\Delta^2 u-a\Delta u+bu=f$ | $u=g_0,\quad \partial_n u=g_1$ |

Boundary data can be specified as scalars or vectorized functions of `(x, y)`. For normal derivative boundary conditions, use functions of `(x, y, nx, ny)`, where `(nx, ny)` denotes the outward unit normal. All boundary data default to zero if omitted.

Different boundary data can also be prescribed on individual edges by passing a list in the order of the edges. For example, `laplace(square, [-1, lambda x, y: y, 1, lambda x, y: y])` solves a Laplace equation with exact solution $u(x,y)=y$.

**Automatic Arnoldi orthogonalization.** Arnoldi orthogonalization improves numerical stability and accuracy. Currently, weighted Arnoldi orthogonalization is automatically applied when $\kappa=0$ for second-order equations or $a=b=0$ for fourth-order equations, including the Poisson, biharmonic, and Stokes stream-function problems. For other operators, ECEM uses direct radial basis functions. Arnoldi orthogonalization for these operators will be supported in future releases.

Use `u.arnoldi` to check whether Arnoldi orthogonalization was applied, and `u.regular_dof` and `u.corner_dof` to inspect the numbers of regular and corner basis functions, respectively.

```python
plate = ecem.fourth_order("L", a=2, b=1, f=1, M=45, tau=8.25,
                         boundary_points=108)
print(plate.summary())
```

## Geometry

ECEM supports polygonal domains and domains with piecewise smooth boundaries. The computational domain is embedded in a disk, whose center and radius can be specified by the user.

### Polygonal domains

A polygonal domain can be defined by a list of vertices arranged along its boundary. The first vertex should not be repeated.

```python
import ecem

d = ecem.Polygon([
    (-1, -1), (1, -1), (1, 0),
    (0, 0), (0, 1), (-1, 1)
])

d.plot()
```

The center and radius of the embedding disk can also be specified explicitly:

```python
d = ecem.Polygon([
    (-1, -1), (1, -1), (1, 0),
    (0, 0), (0, 1), (-1, 1)
], center=(-0.5, -0.5), radius=1.8)
```

The center must lie inside the computational domain, and the disk must enclose the entire domain.

### Curved domains

A domain with piecewise smooth boundaries can be constructed using `Line`, `Arc`, and `Curve`. These represent straight line segments, circular arcs, and parametrized curves, respectively.

For example, the following code constructs a domain with a parabolic lower boundary:

```python
import ecem

bottom = ecem.Curve(
    lambda t: t,
    lambda t: 0.12 * t * (t - 1),
    lambda t: 1,
    lambda t: 0.12 * (2 * t - 1)
)

d = ecem.Domain([
    bottom,
    ecem.Line((1, 0), (1, 1)),
    ecem.Line((1, 1), (0, 1)),
    ecem.Line((0, 1), (0, 0))
])

d.plot()
```

For `Curve`, the user supplies the parametrization $x(t),y(t)$ and its derivatives $x'(t),y'(t)$ for $t\in[0,1]$. For `Arc`, angles are specified in radians.

The current implementation supports simply connected domains with piecewise smooth boundaries, subject to the exterior branch-cut requirements of the corner singular functions.


## Solver parameters

The accuracy of ECEM is mainly controlled by the spectral degree of the particular solution, the degree of the homogeneous disk functions, and the number of corner singular functions.

| Parameter | Description |
| --- | --- |
| `N` | Spectral discretization parameter for the particular solution on the embedding disk. |
| `M` | Maximum angular degree of the homogeneous disk functions. |
| `tau` | Threshold for selecting homogeneous corner singular functions. |
| `boundary_points` | Quadrature order for boundary sampling. |
| `grading` | Grading parameter for boundary sampling near corners. |
| `alpha` | Ridge regularization parameter. |
| `beta` | Weight of the normal derivative boundary condition for fourth-order equations. |

For example:

```python
u = ecem.second_order(
    d, kappa=1, f=1,
    N=64, M=45, tau=14,
    boundary_points=108,
    alpha=1e-12
)
```

### Corner enrichment

The parameter `tau` controls the selection of corner singular functions. Increasing `tau` includes more singular functions in the approximation.

Setting `tau=0` disables corner enrichment and recovers the original circular embedding method.

```python
# Without corner enrichment
u0 = ecem.poisson(d, f=1, M=45, tau=0)

# With corner enrichment
u1 = ecem.poisson(d, f=1, M=45, tau=14)
```

The numbers of homogeneous disk functions and corner singular functions can be obtained from `u.regular_dof` and `u.corner_dof`, respectively.

### Ridge regularization

Ridge regularization is used to improve the numerical stability of the least-squares systems. The default regularization parameter is `alpha=1e-12`.

For most problems, the default value can be used directly.


## Particular solution

ECEM decomposes the solution into a particular solution and a homogeneous solution:

```math
u=u_p+u_h.
```

The particular solution is computed on the embedding disk, while the homogeneous solution is computed using homogeneous disk functions and corner singular functions.

### Constant right-hand sides

For constant right-hand sides, ECEM uses analytic particular solutions.

```python
u = ecem.poisson(d, f=1)
```

### General right-hand sides

For nonconstant right-hand sides, ECEM uses a spectral method on the embedding disk to compute the particular solution.

The right-hand side can be supplied as a vectorized NumPy function.

```python
import numpy as np

def f(x, y):
    return np.exp(x + y)

u = ecem.poisson(d, f=f, N=64)
```

The parameter `N` controls both the radial and angular spectral discretizations on the embedding disk.

### Extension of the right-hand side

The spectral solver requires the right-hand side to be defined on the entire embedding disk. If necessary, the user can provide an extension through the `extension` parameter.

```python
u = ecem.poisson(d, f=f, extension=f_ext, N=64)
```

The extension `f_ext` should agree with `f` inside the computational domain and should be sufficiently smooth on the embedding disk.

### User-defined particular solutions

The particular solution does not have to be computed by the spectral solver. If a particular solution is already available, it can be supplied directly through the `particular` parameter.

For example, for the Poisson equation $-\Delta u=1$, a particular solution is

```math
u_p(x,y)=-\frac{x^2+y^2}{4}.
```

```python
def particular(x, y):
    return -(x**2 + y**2) / 4

u = ecem.poisson(d, f=1, particular=particular)
```

For fourth-order equations, the normal derivative of the particular solution can also be supplied through `particular_normal(x, y, nx, ny)`.

This allows ECEM to be combined with other numerical or analytical methods for computing particular solutions.


## Solution evaluation and visualization

Once the equation is solved, the returned solution object can be used to evaluate and visualize the numerical solution.

### Solution evaluation

Evaluate the solution at a given point:

```python
print(u(-0.5, -0.5))
```

Evaluate the gradient using finite differences:

```python
ux, uy = u.gradient(-0.5, -0.5)
```

The evaluation points and the finite difference stencil should lie inside the computational domain.

### Visualization

Plot the numerical solution:

```python
u.plot()
```

Save the figure:

```python
u.plot().figure.savefig("solution.png", dpi=300)
```

For complex-valued solutions, the magnitude of the solution is plotted.

### Solver information

Display a summary of the numerical solution:

```python
print(u.summary())
```

The following attributes provide additional information about the solver:

| Attribute | Description |
| --- | --- |
| `u.regular_dof` | Number of homogeneous disk functions. |
| `u.corner_dof` | Number of homogeneous corner singular functions. |
| `u.arnoldi` | Whether Arnoldi orthogonalization was applied. |

The solver also reports a boundary residual evaluated on a separate set of boundary sampling points. The numerical accuracy can be further assessed by increasing the spectral degrees and the enrichment threshold.

## Corner enrichment on curved domains

For domains with curved boundaries, ECEM incorporates curvature corrections into the homogeneous corner singular functions. The leading singular exponents are determined by the corner angles, while higher-order corrections account for the local boundary geometry. These corrections do not introduce additional degrees of freedom.

For straight lines and circular arcs, the required geometric derivatives are computed analytically. For general parametrized curves, higher-order derivatives can be supplied through the `derivative` parameter.

The following example solves a biharmonic equation on a domain with a parabolic lower boundary:

```python
import ecem

bottom = ecem.Curve(
    lambda t: t,
    lambda t: 0.12 * t * (t - 1),
    lambda t: 1,
    lambda t: 0.12 * (2 * t - 1),
    derivative=lambda order, t: 0.24j if order == 2 else 0j
)

d = ecem.Domain([
    bottom,
    ecem.Line((1, 0), (1, 1)),
    ecem.Line((1, 1), (0, 1)),
    ecem.Line((0, 1), (0, 0))
])

u = ecem.biharmonic(d, f=1, M=32, tau=7)

print(u.summary())
u.plot()
```

The function `derivative(order, t)` returns the corresponding derivative of the complex parametrization

```math
z(t)=x(t)+\mathrm{i}y(t).
```

Higher-order derivatives up to order $\lfloor\tau\rfloor+1$ can be supplied to construct the curvature corrections. If these derivatives are not provided, only a quadratic approximation of the local boundary geometry is used.

Curvature corrections are enabled by default. Set `curvature=False` to use corner singular functions constructed from the tangent wedge alone.

```python
# Without curvature corrections
u0 = ecem.biharmonic(d, f=1, M=32, tau=7, curvature=False)

# With curvature corrections
u1 = ecem.biharmonic(d, f=1, M=32, tau=7, curvature=True)
```

This allows users to investigate the effect of curvature corrections on numerical accuracy without increasing the number of unknowns.


## Numerical methods

ECEM consists of two main stages:

1. **Computation of the particular solution.** A Fourier--Jacobi spectral method is used on the embedding disk. The Fourier expansion decouples the original problem into a sequence of one-dimensional problems, which are solved efficiently using banded linear systems.

2. **Computation of the homogeneous solution.** The homogeneous solution is approximated by homogeneous disk functions and homogeneous corner singular functions. The expansion coefficients are determined by a boundary least-squares problem. Ridge regularization and, when available, Arnoldi orthogonalization are used to improve numerical stability.

Since the homogeneous problem is solved using only boundary data, the resulting least-squares system is essentially one-dimensional. Corner enrichment improves the approximation of nonsmooth solutions while preserving the original spectral solver on the embedding disk.

For further details on the mathematical formulation, basis functions, and numerical algorithms, see the accompanying paper.


## Examples

The `examples/` directory contains examples illustrating the main features of ECEM, including different equations, domain geometries, and boundary conditions.

| Example | Description |
| --- | --- |
| [01 Poisson](examples/01_poisson.py) | Solve a Poisson equation on an L-shaped domain. |
| [02 Polygon](examples/02_polygon.py) | Solve an elliptic equation with different boundary data on individual edges. |
| [03 Curved domain](examples/03_curved_domain.py) | Solve an elliptic equation on a domain with curved boundaries. |
| [04 Helmholtz](examples/04_helmholtz.py) | Solve a Helmholtz equation with a complex-valued solution. |
| [05 Clamped plate](examples/05_clamped_plate.py) | Solve a fourth-order elliptic equation with clamped boundary conditions. |
| [06 Stokes](examples/06_stokes.py) | Solve the steady Stokes equations using the stream-function formulation. |

To run an example, execute the corresponding module from the repository root:

```sh
python3 -m examples.01_poisson
```


## Tests and paper experiments

The repository includes numerical tests and reproduction scripts for the experiments presented in the accompanying paper.

To run the tests, examples, and numerical comparisons, use:

```sh
sh verify.sh
```

Detailed instructions for reproducing the numerical experiments, including the reference solutions and error measurements, are available in the [experiment guide](reproduction/README.md).

To reproduce the figures displayed in this README, run:

```sh
python3 -m examples.preview
```


## Citation

If you use ECEM in your research, please cite the accompanying paper:

Sheng Chen, Jie Shen, and Shuai Wu. *Stably Enriched Circular Embedding Methods for Nonsmooth Complex Domains*.

Software citation information is available in [CITATION.cff](CITATION.cff).


## License

ECEM is distributed under the [MIT License](LICENSE). Third-party libraries retain their respective licenses.
