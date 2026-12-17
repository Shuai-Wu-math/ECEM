"""Fourier–Jacobi Galerkin particular solutions on translated disks.

With s = rho² use rho^m (1-s)^q P_n^(q,m)(2s-1), q=1 or 2.
The highest-order energy is diagonal. Lower powers of -Delta require
one or two bidiagonal changes of basis, hence half-bandwidth at most q.
"""

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import eval_jacobi, roots_legendre


def energy(n, m, q):
    d = 0.5 / (2 * n + m + q + 1)
    for j in range(1, q + 1):
        d = d * (2 * (n + j)) ** 2
    return d


def bands(m, N, q, lower):
    """Upper diagonals of the symmetric radial block, starting at the main diagonal."""
    n = np.arange(N, dtype=float)
    A = np.zeros((q + 1, N))
    A[0] = energy(n, m, q)
    factors = [np.ones(N)]
    for j in range(q, 0, -1):
        # (1-s) P_n^(j,m) expressed at Jacobi parameter j-1.
        new = np.zeros((len(factors) + 1, N))
        for shift, c in enumerate(factors):
            k = n + shift
            h = c / (2 * k + j + m + 1)
            new[shift] += h * (k + j)
            new[shift + 1] -= h * (k + 1)
        factors = new
        weight = lower[j - 1]
        if not weight:
            continue
        for d in range(len(factors)):
            for i in range(d, len(factors)):
                A[d, : N - d] += (
                    weight
                    * energy(n[: N - d] + i, m, j - 1)
                    * factors[i, : N - d]
                    * factors[i - d, d:]
                )
    return A


def radial_solve(A, b):
    width = max(np.flatnonzero(np.any(A, axis=1)), default=0)
    if width == 0:
        return b / A[0, :, None]
    ab = np.zeros((2 * width + 1, len(b)))
    ab[width] = A[0]
    for i in range(1, width + 1):
        ab[width - i, i:] = ab[width + i, :-i] = A[i, :-i]
    return solve_banded((width, width), ab, b)


class Disk:
    """Homogeneous Dirichlet or clamped outer traces. One solve per |m|."""

    def __init__(self, domain, f, k, plate, N):
        if not isinstance(N, int) or N < 3:
            raise ValueError("N must be an integer >= 3")
        self.center, self.R = domain.origin, domain.radius
        q = self.q = 2 if plate else 1
        R = self.R
        lower = (plate[1] * R**4, plate[0] * R**2) if plate else (k * R**2,)
        t, w = roots_legendre(2 * N + 8)
        rho = np.sqrt((1 + t) / 2)
        theta = 2 * np.pi * np.arange(4 * N + 2) / (4 * N + 2)
        z = self.center + R * rho[:, None] * np.exp(1j * theta)
        data = np.broadcast_to(f(z.real, z.imag), z.shape)
        if not np.isfinite(data).all():
            raise ValueError("Supply a smooth load extension on the entire disk")
        self.real = np.isrealobj(data)
        F = np.fft.fft(data, axis=1) / len(theta)
        self.C = np.zeros((N, N + 1, 2), complex)
        for m in range(N + 1):
            P = eval_jacobi(np.arange(N), q, m, t[:, None])
            weights = (w / 4) * rho**m * ((1 - t) / 2) ** q * R ** (2 * q)
            pair = F[:, [m, -m]].copy()
            if not m:
                pair[:, 1] = 0
            rhs = P.T @ (weights[:, None] * pair)
            self.C[:, m] = radial_solve(bands(m, N, q, lower), rhs)

    def __call__(self, z, direction=None):
        """Value or physical directional derivative, including at the disk center."""
        q = self.q
        u = (z - self.center) / self.R
        s = u.real**2 + u.imag**2
        t = 2 * s[:, None] - 1
        m = np.arange(self.C.shape[1])
        # Recurrence in Jacobi degree, simultaneously for all angular modes.
        p = np.ones((len(u), len(m)))
        prev = dp = dprev = np.zeros_like(p)
        value = np.zeros(p.shape + (2,), complex)
        if direction is not None:
            deriv = np.zeros_like(value)
        for n, c in enumerate(self.C):
            value += p[:, :, None] * c
            if direction is not None:
                deriv += dp[:, :, None] * c
            if n == 0:
                a = (q + m + 2) / 2
                b = (q - m) / 2
                h = 0
            else:
                j = 2 * n + q + m
                den = 2 * (n + 1) * (n + q + m + 1) * j
                a = (j + 1) * j * (j + 2) / den
                b = (j + 1) * (q * q - m * m) / den
                h = 2 * (n + q) * (n + m) * (j + 2) / den
            if direction is not None:
                dprev, dp = dp, (a * t + b) * dp + 2 * a * p - h * dprev
            prev, p = p, (a * t + b) * p - h * prev
        powers = u[:, None] ** m
        phase = np.stack((powers, powers.conj()), axis=-1)
        v = np.sum(phase * value, axis=(1, 2))
        if direction is None:
            out = (1 - s) ** q * v
        else:
            du = direction / self.R
            ds = 2 * (du * u.conj()).real
            d = du[:, None] * m[1:] * powers[:, :-1]
            angular = np.sum(d * value[:, 1:, 0] + d.conj() * value[:, 1:, 1], axis=1)
            radial = np.sum(phase * deriv, axis=(1, 2)) * ds
            out = (1 - s) ** q * (angular + radial) - q * (1 - s) ** (q - 1) * ds * v
        return out.real if self.real else out


def particular(domain, f, k, plate, N):
    if callable(f):
        return Disk(domain, f, k, plate, N)
    mass = plate[1] if plate else k

    def analytic(z, direction=None):
        if mass:
            return np.full(z.shape, f / mass if direction is None else 0.0)
        r2 = z.real * z.real + z.imag * z.imag
        a = plate[0] if plate else 1
        if direction is None:
            return -f * r2 / (4 * a) if a else f * r2 * r2 / 64
        return f * (z * direction.conj()).real * (-1 / (2 * a) if a else r2 / 16)

    return analytic
