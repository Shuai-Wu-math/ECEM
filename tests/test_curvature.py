"""Local PDE and boundary checks on genuinely curved corners."""

import unittest

import numpy as np

import ecem
from ecem import dirichlet, plate
from examples.stokes import contraction


class CurvatureTests(unittest.TestCase):
    def test_parabola_and_reversed_edge(self):
        d = contraction(M=6, tau=0).domain
        jets = d.corner_jets(4)
        self.assertEqual(len(jets), 8)
        np.testing.assert_allclose([a[1] for a in jets[0.34j]], [0, -0.12j])
        np.testing.assert_allclose([a[1] for a in jets[-0.10j]], [-0.12j, 0])
        e = ecem.Curve(
            lambda t: t, lambda t: 0.12 * (1 - t * t), lambda t: 1, lambda t: -0.24 * t
        )
        self.assertAlmostEqual(e.jet(0, 2)[1], -0.12j, places=11)
        self.assertAlmostEqual(
            e.jet(1, 2)[1], 0.12j / (1 - 0.24j) / abs(1 - 0.24j), places=11
        )

    def test_arc(self):
        arc = ecem.Arc((0, 0), 2, 0, 1)
        np.testing.assert_allclose(arc.jet(0, 3), [1, 0.25j, -1 / 24, -1j / 192])
        np.testing.assert_allclose(arc.jet(1, 3), arc.jet(0, 3).conj())

    def test_dirichlet_resonance(self):
        w = 1.5 * np.pi
        jets = {0j: (np.array([1, -0.12j, 0, 0, 0]), np.array([1, 0, 0, 0, 0]))}
        t = np.array([0.04, 0.02, 0.01])
        z = t * (1 - 0.12j * t)
        for k in (0.0, 1.0, -4.0):
            specs = list(dirichlet.prepare([(0j, 0, w)], jets, k, 4.5, True))
            first = specs[:1]
            self.assertTrue(any(len(c) > 1 for _, c in first[0][-1]))
            err = abs(next(dirichlet.evaluate(z, first, 1, k)))
            self.assertLess(err[-1], 1e-9)
            self.assertLess(err[-1], err[0] / 100)
            h = 1e-4

            def sample(offset, first=first, k=k):
                return next(
                    dirichlet.evaluate(np.array([-0.3 + 0.25j + offset]), first, 1, k)
                )[0]

            lap = (
                sum(sample(step) for step in [h, -h, 1j * h, -1j * h]) - 4 * sample(0)
            ) / h**2
            self.assertAlmostEqual(lap, k * sample(0), places=5)

    def test_plate_traces(self):
        d = contraction(M=6, tau=0).domain
        jets = d.corner_jets(6)
        corner = next(c for c in d.corners if c[0] == -0.10j)
        t = np.array([0.06, 0.03, 0.015])
        z = corner[0] + t * (1 - 0.12j * t)
        for op in [(0, 0), (1, 1), (2, 1), (4, 1)]:
            s = next(plate.complete(op, [corner], 6, jets))
            raw = (*s[:3], s[3][:1], s[4])

            def error(spec, op=op):
                val, dx, dy = next(plate.singular(z, op, [spec]))
                return abs(val) + t * abs(dy + 0.24 * t * dx)

            self.assertLess(error(s)[0], 1e-4 * error(raw)[0])
            self.assertLess(error(s)[-1], error(s)[0] / 100)

    def test_curved_dirichlet(self):
        d = ecem.Domain(
            [
                ecem.Line((0, 0), (1, 0)),
                ecem.Arc((0, 0), 1, 0, 2 * np.pi / 3),
                ecem.Line((-0.5, 3**0.5 / 2), (0, 0)),
            ]
        )
        u = ecem.second_order(
            d,
            1,
            f=lambda x, y: 5 * np.cos(2 * x),
            g=lambda x, y: np.cos(2 * x),
            M=22,
            tau=6,
        )
        self.assertAlmostEqual(float(u(0.2, 0.25)), np.cos(0.4), places=7)
