"""Numerical comparisons on the supplied interior samples."""

from pathlib import Path

import numpy as np
from scipy.special import hankel1

import ecem as e
from examples.laplace import shapes
from examples.stokes import step

from .crack import mouth, slit


def cases(M, tau):
    opts = {"M": M, "tau": tau}
    yield "lshape", e.second_order("L", 1, 1, **opts)
    yield "crack", e.poisson(slit(), 1, extra=mouth, **opts)
    h = 0.55 / np.sqrt(3)
    notch = e.Polygon(
        [(-1, -1), (1, -1), (1, 1), (h, 1), (0, 0.45), (-h, 1), (-1, 1)],
        center=(0, 0),
        radius=1.6,
    )

    def trace(x, y):
        return -0.25j * hankel1(0, 10 * np.hypot(x + 0.4, y - 0.2))

    yield "notch", e.second_order(notch, -100, g=trace, logs=False, **opts)


def plates():
    for name, a, b, tip in [
        ("vnotch_225", 1, 1, []),
        ("vnotch_270", 2, 1, [(0, -1)]),
        ("vnotch_315", 4, 1, [(1, -1)]),
        ("cross", 1, 4, None),
    ]:
        if tip is None:
            v = [
                (x, y)
                for x, y in [
                    (0.4, -1),
                    (0.4, -0.4),
                    (1, -0.4),
                    (1, 0.4),
                    (0.4, 0.4),
                    (0.4, 1),
                    (-0.4, 1),
                    (-0.4, 0.4),
                    (-1, 0.4),
                    (-1, -0.4),
                    (-0.4, -0.4),
                    (-0.4, -1),
                ]
            ]
            center = (0, 0)
        else:
            v = [(0, 0), (1, 0), (1, 1), (-1, 1), (-1, -1)] + tip
            center = (-0.4, 0.3)
        yield name, e.Polygon(v, center=center), a, b


DATA = Path(__file__).parent / "data"


def check_fields():
    with np.load(DATA / "samples.npz") as data:

        def compare(name, u):
            z, ref = data[name]
            delta = np.linalg.norm(u(z.real, z.imag) - ref) / np.linalg.norm(ref)
            print(f"{name:12} {len(z):5d} points   relative difference {delta:.3e}")
            if not delta < 1e-6:
                raise ArithmeticError(name)

        for name, u in cases(45, 14):
            compare(name, u)
        for name, d in shapes():
            compare(name, e.laplace(d, lambda x, y: x * x, M=42, tau=6))
        x, y, w, ref = (
            data["step_" + k] for k in ("x", "y", "weights", "reference_velocity")
        )
        u = step(M=62, tau=8)
        dx, dy = u.gradient(x, y, h=1e-4)
        velocity = np.column_stack((dy, -dx))
        sw = np.sqrt(w[:, None])
        error = np.linalg.norm(sw * (velocity - ref)) / np.linalg.norm(sw * ref)
        print(f"step         {len(x):5d} points   velocity difference {error:.3e}")
        if not error < 1e-3:
            raise ArithmeticError("step")


if __name__ == "__main__":
    check_fields()
