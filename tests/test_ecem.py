import unittest

import numpy as np

import ecem as e


class Test(unittest.TestCase):
    def setUp(self):
        self.d = e.Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])
        self.x = np.array([-0.4, 0.1, 0.35])
        self.y = np.array([0.2, 0.1, -0.5])

    def check(self, u, exact, limit=2e-7):
        err = np.max(abs(u(self.x, self.y) - exact(self.x, self.y)))
        print(self._testMethodName, err, u.boundary_residual)
        self.assertLess(err, limit)
        self.assertLess(u.boundary_residual, limit)

    def test_piecewise(self):
        self.check(
            e.laplace(self.d, [-1, lambda x, y: y, 1, lambda x, y: y]), lambda x, y: y
        )

    def test_curve(self):
        d = e.Domain(
            [
                e.Line((0, 0), (1, 0)),
                e.Arc((0, 0), 1, 0, np.pi / 2),
                e.Line((0, 1), (0, 0)),
            ]
        )
        self.assertAlmostEqual(d.area, np.pi / 4)
        self.x, self.y = abs(self.x), abs(self.y)
        self.check(
            e.poisson(d, -4, g=lambda x, y: x * x + y * y), lambda x, y: x * x + y * y
        )

    def test_forcing(self):
        def exact(x, y):
            return np.sin(x) * np.cos(y)

        for k in [0, 1, -4]:
            self.check(
                e.second_order(
                    self.d, k, lambda x, y, k=k: (2 + k) * exact(x, y), exact
                ),
                exact,
            )

    def test_plate(self):
        def exact(x, y):
            return np.sin(x) * np.cos(y)

        def dn(x, y, nx, ny):
            return nx * np.cos(x) * np.cos(y) - ny * np.sin(x) * np.sin(y)

        self.check(
            e.fourth_order(self.d, 2, 1, lambda x, y: 9 * exact(x, y), exact, dn), exact
        )

    def test_circle(self):
        d = e.Domain([e.Arc((0, 0), 1, 0, 2 * np.pi)])
        self.check(e.biharmonic(d, 64), lambda x, y: (1 - x * x - y * y) ** 2)

    def test_reject(self):
        with self.assertRaises(ValueError):
            e.Polygon([(0, 0), (0, 1), (1, 0)])

    def test_custom_curve(self):
        d = e.Domain(
            [
                e.Curve(
                    lambda t: 2 * np.cos(2 * np.pi * t),
                    lambda t: np.sin(2 * np.pi * t),
                    lambda t: -4 * np.pi * np.sin(2 * np.pi * t),
                    lambda t: 2 * np.pi * np.cos(2 * np.pi * t),
                )
            ]
        )
        self.assertAlmostEqual(d.area, 2 * np.pi)

        def exact(x, y):
            return x * y

        self.check(e.laplace(d, exact, tau=0), exact)

    def test_user_particular(self):
        def exact(x, y):
            return np.exp(x + y)

        u = e.poisson(self.d, lambda x, y: -2 * exact(x, y), exact, particular=exact)
        self.check(u, exact)
        np.testing.assert_allclose(
            u.gradient(0.1, 0.2), np.full(2, np.exp(0.3)), rtol=1e-7
        )

    def test_complex(self):
        def exact(x, y):
            return np.exp(2j * x)

        self.check(e.second_order(self.d, -4, g=exact), exact)
