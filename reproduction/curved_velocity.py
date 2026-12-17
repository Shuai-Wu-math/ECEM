"""Contraction benchmark with velocity traces, excluding the constant gauge."""

from itertools import chain, islice

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import svd

from ecem import basis, plate
from examples.stokes import curved_cavity


def samples(domain, n):
    t, w = leggauss(n)
    z, d = map(np.concatenate, zip(*(edge((t + 1) / 2) for edge in domain.edges)))
    weights = np.tile(w / 2, len(domain.edges)) * abs(d)
    return z, np.sqrt(weights / weights.sum())


def velocity(z, domain, H, specs):
    """Stream function particular solution (x^2+y^2)^2/(32*nu)."""
    x, y = z.real, z.imag
    u = np.r_[y, -x] * np.tile((x * x + y * y) / 0.8, 2)
    regular = basis.polynomial(z, domain, H, True)
    singular = plate.singular(z, (0, 0), specs)
    columns = chain(islice(regular, 1, None), singular)
    A = np.empty((2 * len(z), 4 * len(H) - 3 + sum(1 + int(s[-1]) for s in specs)))
    for i, (_, dx, dy) in enumerate(columns):
        A[:, i] = np.r_[dy, -dx]
    return A, u


def check(curvature=True):
    domain = curved_cavity(center=(0.0, 0.0), radius=1.12)
    jets = domain.corner_jets(9) if curvature else {}
    specs = list(plate.complete((0, 0), domain.corners, 9, jets))
    z, w = samples(domain, 560)
    H = basis.arnoldi(z / domain.radius, w * w, 192)
    A, u = velocity(z, domain, H, specs)
    assert A.shape[1] == 849
    A *= np.tile(w, 2)[:, None]
    norms = np.linalg.norm(A, axis=0)
    A /= norms
    U, s, V = svd(A, full_matrices=False)
    coeff = (V.T @ ((s / (s * s + 1e-24)) * (U.T @ (-np.tile(w, 2) * u)))) / norms
    del A, U
    zz, ww = samples(domain, 1009)

    def field(nodes):
        vals = []
        for chunk in np.array_split(nodes, 8):
            B, v = velocity(chunk, domain, H, specs)
            vals.append((B @ coeff + v).reshape(2, -1))
        return np.hstack(vals)

    error = np.linalg.norm(field(zz) * ww)
    x, y = np.meshgrid(np.linspace(-0.98, 0.98, 45), np.linspace(-0.33, 0.45, 39))
    return error, field((x + 1j * y)[domain.contains(x, y)])


if __name__ == "__main__":
    before, v0 = check(False)
    print("Tangent wedge RMS", before, flush=True)
    after, v1 = check(True)
    print("Curvature-corrected RMS", after)
    print(
        "Sampled relative velocity change", np.linalg.norm(v1 - v0) / np.linalg.norm(v1)
    )
