"""Numerical invariants for the two solvers and the operator switch."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import eval_jacobi, roots_legendre

import ecem
from ecem import basis
from ecem.source import Disk, bands


class OperatorTests(unittest.TestCase):
    def test_arnoldi_dispatch(self):
        cases = [
            (ecem.laplace, {}, True),
            (ecem.poisson, {"f": 1}, True),
            (ecem.second_order, {"kappa": 1}, False),
            (ecem.second_order, {"kappa": -1}, False),
            (ecem.biharmonic, {}, True),
            (ecem.fourth_order, {"a": 0, "b": 0}, True),
            (ecem.fourth_order, {"a": 1, "b": 0}, False),
            (ecem.fourth_order, {"a": 0, "b": 1}, False),
            (ecem.fourth_order, {"a": 2, "b": 1}, False),
        ]
        for fn, kwargs, expected in cases:
            with (
                self.subTest(fn=fn.__name__, kwargs=kwargs),
                patch.object(basis, "arnoldi", wraps=basis.arnoldi) as spy,
            ):
                sol = fn("L", M=5, tau=0, **kwargs)
                self.assertEqual(spy.call_count, int(expected))
                self.assertEqual(sol.arnoldi, expected)

    def test_corner_counts(self):
        from ecem.plate import complete
        from reproduction.check import plates

        for (name, d, a, b), count in zip(plates(), (36, 50, 50, 128), strict=True):
            with self.subTest(case=name):
                self.assertEqual(
                    sum(
                        1 + int(pair) for *_, pair in complete((a, b), d.corners, 8.25)
                    ),
                    count,
                )


class DiskTests(unittest.TestCase):
    def test_modal_solution(self):
        R = 1.5
        center = 0.2 + 0.3j
        d = ecem.Domain(
            [ecem.Arc((0.2, 0.3), 1, 0, 2 * np.pi)], center=(0.2, 0.3), radius=R
        )
        z = np.array([center, 0.7 + 0.5j, 1.0 + 1.1j, center + R])
        for q in (1, 2):
            for m in (0, 1, 3, 10):

                def load(x, y, m=m, q=q):
                    u = (x + 1j * y - center) / R
                    s = abs(u) ** 2
                    if q == 1:
                        return u**m * (4 * (m + 1) / R**2 + 1 - s)
                    return u**m * (
                        32 * (m + 1) * (m + 2) / R**4
                        + 8 * ((m + 1) - (m + 2) * s) / R**2
                        + (1 - s) ** 2
                    )

                disk = Disk(d, load, 1, (1, 1) if q == 2 else None, 24)
                v = (z - center) / R
                h = 1 - abs(v) ** 2
                np.testing.assert_allclose(disk(z), v**m * h**q, atol=2e-12, rtol=0)
                for direction in (1.0, 1j):
                    deriv = (
                        -2 * q * (v.conj() * direction).real * v**m * h ** (q - 1) / R
                    )
                    if m:
                        deriv += m * v ** (m - 1) * direction * h**q / R
                    np.testing.assert_allclose(
                        disk(z, np.full_like(z, direction)), deriv, rtol=0, atol=2e-11
                    )

    def test_bands_against_quadrature(self):
        t, w = roots_legendre(90)
        s = (t[:, None] + 1) / 2
        n = np.arange(8)
        for m in (0, 8, 24, 48):
            for q in (1, 2):
                P = eval_jacobi(n, q, m, t[:, None])
                B = s ** (m / 2) * (1 - s) ** q * P
                mass = B.T @ ((w[:, None] / 4) * B)
                A = bands(m, len(n), q, (1, 0) if q == 2 else (1,))
                A[0] -= bands(m, len(n), q, (0,) * q)[0]
                mat = np.diag(A[0])
                for k in range(1, q + 1):
                    upper = np.diag(A[k, :-k], k)
                    mat += upper + upper.T
                np.testing.assert_allclose(mat, mass, atol=2e-10, rtol=1e-7)
