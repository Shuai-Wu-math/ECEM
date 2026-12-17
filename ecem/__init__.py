"""ECEM public solver interface."""

import numpy as np
from scipy.linalg import svd

from . import basis
from . import plate as fourth
from .geometry import Arc, Curve, Domain, Line, Polygon, lshape
from .source import particular as make_source

__all__ = [
    "Arc",
    "Curve",
    "Domain",
    "Line",
    "Polygon",
    "Solution",
    "biharmonic",
    "fourth_order",
    "laplace",
    "lshape",
    "poisson",
    "second_order",
]


def boundary(data, z, n, i, normal=False):
    vals = []
    parts = data if isinstance(data, (tuple, list)) else [data] * (i.max() + 1)
    if len(parts) != i.max() + 1:
        raise ValueError("Provide one datum per edge")
    for j, f in enumerate(parts):
        mask = i == j
        args = [z[mask].real, z[mask].imag]
        if normal:
            args.extend([n[mask].real, n[mask].imag])
        vals.append(np.broadcast_to(f(*args) if callable(f) else f, args[0].shape))
    return np.concatenate(vals)


class Solution:
    def __init__(self, domain, evaluate, coeff, s):
        self.domain, self.evaluate = domain, evaluate
        self.coefficients, self.dof = coeff, len(coeff)
        self.condition_number = s[0] / s[-1] if s[-1] else np.inf

    def __call__(self, x, y):
        z = np.asarray(x) + 1j * np.asarray(y)
        if not z.size:
            return np.empty(z.shape)
        return np.concatenate(
            [
                self.evaluate(q)
                for q in np.array_split(z.ravel(), (z.size + 1023) // 1024)
            ]
        ).reshape(z.shape)

    def gradient(self, x, y, h=1e-5):
        x, y = np.asarray(x), np.asarray(y)
        return (self(x + h, y) - self(x - h, y)) / (2 * h), (
            self(x, y + h) - self(x, y - h)
        ) / (2 * h)

    def summary(self):
        return {
            "arnoldi": self.arnoldi,
            "dof": self.dof,
            "scaled_condition_number": float(self.condition_number),
            "boundary_residual": float(self.boundary_residual),
        }

    def plot(self, n=151):
        import matplotlib.pyplot as plt

        z = self.domain.outline
        x, y = np.meshgrid(
            np.linspace(z.real.min(), z.real.max(), n),
            np.linspace(z.imag.min(), z.imag.max(), n),
        )
        inside = self.domain.contains(x, y)
        a = self(x[inside], y[inside])
        u = np.full(x.shape, np.nan)
        u[inside] = abs(a) if np.iscomplexobj(a) else a
        ax = self.domain.plot()
        plt.colorbar(ax.pcolormesh(x, y, u, shading="auto"), ax=ax)
        return ax


def _solve(
    domain,
    k,
    plate,
    f,
    g,
    g1,
    M=24,
    N=64,
    tau=4,
    alpha=1e-12,
    boundary_points=None,
    grading=None,
    particular=None,
    extension=None,
    beta=0.4,
    particular_normal=None,
    logs=True,
    extra=None,
    curvature=True,
):
    if isinstance(domain, str) and domain == "L":
        domain = lshape()
    if not isinstance(domain, Domain):
        raise TypeError("Expected a Domain or 'L'")
    if (
        not isinstance(M, int)
        or not np.isfinite([alpha, tau]).all()
        or M < 0
        or alpha <= 0
        or tau < 0
    ):
        raise ValueError("Invalid degree, cutoff or regularization")
    if not np.isfinite(
        [alpha, k if not plate else plate[0], 0 if not plate else plate[1]]
    ).all():
        raise ValueError("Use finite real coefficients")
    if beta <= 0 or not np.isfinite(beta):
        raise ValueError("beta must be positive")
    if particular_normal is not None and particular is None:
        raise ValueError("particular_normal requires a custom particular solution")
    if tau:
        basis.validate_cuts(domain)
    n = boundary_points or max(100, 2 * M + 40)
    if len(domain.edges) == 1:
        n = max(n, 4 * M + 8)
    grading = grading if grading is not None else (3.0 if plate else 2.6)
    use_arnoldi = plate == (0, 0) if plate else k == 0
    jets = domain.corner_jets(int(tau)) if curvature and tau else {}
    specs = (
        list(fourth.complete(plate, domain.corners, tau, jets)) if plate and tau else []
    )
    if not plate and jets:
        from . import dirichlet

        curved = list(dirichlet.prepare(domain.corners, jets, k, tau, logs))
    straight = [c for c in domain.corners if c[0] not in jets]
    if particular is None:
        part = make_source(domain, f if extension is None else extension, k, plate, N)
    else:

        def part(z, direction=None):
            if direction is None:
                return np.broadcast_to(particular(z.real, z.imag), z.shape)
            if particular_normal is not None:
                return particular_normal(z.real, z.imag, direction.real, direction.imag)
            h = 1e-4 * domain.radius
            step = direction * h
            return (
                8 * (part(z + step) - part(z - step))
                - part(z + 2 * step)
                + part(z - 2 * step)
            ) / (12 * h)

    def sample(count):
        return domain.sample(count, grading, plate=bool(plate))

    train = sample(n)
    if use_arnoldi:
        z, _, w, _ = train
        H = basis.arnoldi((z - domain.origin) / domain.radius, w / w.sum(), M)

    def columns(z):
        if use_arnoldi:
            for v, dx, dy in basis.polynomial(z, domain, H, plate):
                yield (v, dx, dy) if plate else v
        elif plate:
            yield from fourth.regular(z, domain, plate, M)
        else:
            yield from basis.disk(z, domain, k, M)
        if plate:
            yield from fourth.singular(z, plate, specs)
        elif tau:
            yield from basis.corner(z, straight, domain.radius, k, tau, logs)
            if jets:
                yield from dirichlet.evaluate(z, curved, domain.radius, k)
        if extra and tau:
            yield from extra(z, tau)

    def assemble(data):
        z, norm, w, i = data
        sw = np.sqrt(w / w.sum())
        b = sw * (boundary(g, z, norm, i) - part(z))
        if plate:
            dx, dy = norm.real, norm.imag
            cols = [
                np.r_[sw * v, beta * sw * (dx * vx + dy * vy)]
                for v, vx, vy in columns(z)
            ]
            dn = boundary(g1, z, norm, i, True) - part(z, norm)
            return np.column_stack(cols), np.r_[b, beta * sw * dn]
        return sw[:, None] * np.column_stack(list(columns(z))), b

    A, b = assemble(train)
    if not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite basis or data")
    scale = np.linalg.norm(A, axis=0)
    if np.any(scale == 0) or A.shape[0] < A.shape[1]:
        raise ValueError("Degenerate basis or insufficient boundary samples")
    U, s, V = svd(A / scale, full_matrices=False, lapack_driver="gesdd")
    coeff = (V.T @ ((s / (s * s + alpha**2)) * (U.T @ b))) / scale

    def evaluate(z):
        mat = np.column_stack([v[0] if plate else v for v in columns(z)])
        return part(z) + mat @ coeff

    sol = Solution(domain, evaluate, coeff, s)
    sol.arnoldi = use_arnoldi
    sol.regular_dof = (4 * M + 2) if plate else (2 * M + 1)
    sol.corner_dof = sol.dof - sol.regular_dof
    T, r = assemble(sample(n + 17))
    sol.boundary_residual = np.linalg.norm(T @ coeff - r)
    if not np.isfinite(sol.boundary_residual):
        raise FloatingPointError("Nonfinite validation residual")
    return sol


def second_order(domain, kappa=0, f=0, g=0, **options):
    """Solve -Delta u + kappa u = f with Dirichlet trace g."""
    return _solve(domain, kappa, None, f, g, None, **options)


def poisson(domain, f, g=0, **options):
    return second_order(domain, 0, f, g, **options)


def laplace(domain, g=0, **options):
    return second_order(domain, 0, 0, g, **options)


def fourth_order(domain, a=0, b=0, f=0, g0=0, g1=0, **options):
    """Solve Delta^2 u - a Delta u + b u = f with value and outward normal traces."""
    return _solve(domain, None, (a, b), f, g0, g1, **options)


def biharmonic(domain, f=0, g0=0, g1=0, **options):
    return fourth_order(domain, 0, 0, f, g0, g1, **options)
