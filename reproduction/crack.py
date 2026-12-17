"""Special treatment for the two traces and the mouth of the slit."""

import numpy as np

from ecem import Line, Polygon
from ecem.basis import corner


class Slit(Polygon):
    def sample(self, *args, **kwargs):
        z, n, w, i = super().sample(*args, **kwargs)
        sides = i >= 4
        z[sides] -= 1e-14 * n[sides]
        return z, n, w, i


def slit():
    d = Slit([(-1, -1), (1, -1), (1, 1), (-1, 1)], center=(-0.5, 0), radius=2)
    d.edges += (Line((0, -1), (0, 0)), Line((0, 0), (0, -1)))
    d.corners = [(0j, -np.pi / 2, 2 * np.pi)]
    d.perimeter += 2
    return d


def mouth(z, tau):
    square = [(-1 - 1j, 0), (1 - 1j, np.pi / 2), (1 + 1j, np.pi), (-1 + 1j, -np.pi / 2)]
    yield from corner(z, [(p, t, np.pi / 2) for p, t in square], 2, 0, tau, True)
    w = np.sqrt(abs(z)) * np.exp(0.5j * np.mod(np.angle(z) + np.pi / 2, 2 * np.pi))
    for a in [-1, 1]:
        for j in range(2, int(tau)):
            h = (w - a) ** j * np.log(np.where(abs(w - a) > 1e-150, w - a, 1e-150 + 0j))
            yield h.real
            yield h.imag
