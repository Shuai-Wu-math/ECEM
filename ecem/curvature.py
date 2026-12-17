"""Local boundary Taylor matching. No mapping of the interior PDE."""

import numpy as np


def power(a, p, n):
    """First n+1 Taylor coefficients of A**p for A(0)=1."""
    y = np.ones(n + 1, complex)
    for j in range(1, n + 1):
        i = np.arange(1, j + 1)
        y[j] = np.sum(((p + 1) * i - j) * a[1 : j + 1] * y[j - 1 :: -1]) / j
    return y


def component(a, v, j, n):
    """Trace of z^(v+j) conjugate(z)^j in coordinates aligned with the ray."""

    def product(p, q):
        return power(a, p, n) @ power(a.conj(), q, n)[::-1]

    return np.array(
        [
            product(v + j, j),
            1j * ((v + j) * product(v + j - 1, j) - j * product(v + j, j - 1)),
        ]
    )


def plate_trace(op, mu, w, sides, n):
    """Rows: value and fixed transverse derivative on each of the two arcs."""
    from .plate import factor

    block = np.zeros((4, 4), complex)
    for j in range(n // 2 + 1):
        for q in (0, 1):
            weight = factor(op, mu, j, q) if j else 1
            if not weight:
                continue
            v = mu - 2 * q
            for i, (angle, a) in enumerate(zip((0, w), sides)):
                plus = np.exp(1j * v * angle) * component(a, v, j + q, n - 2 * j)
                minus = np.exp(-1j * v * angle) * component(
                    a.conj(), v, j + q, n - 2 * j
                )
                minus[1] *= -1
                block[2 * i : 2 * i + 2, 2 * q] += weight * (plus + minus) / 2
                block[2 * i : 2 * i + 2, 2 * q + 1] += weight * (plus - minus) / (2j)
    return block


def continue_plate(op, w, sides, terms, depth):
    from .plate import trace

    lam = terms[0][0]
    for n in range(1, depth + 1):
        rhs = -sum(
            plate_trace(op, mu, w, sides, n - i) @ c for i, (mu, c) in enumerate(terms)
        )
        A = trace(lam + n, w)
        if np.linalg.cond(A) > 1e12:
            if np.linalg.norm(rhs) > 1e-12:
                raise ValueError(
                    "Resonant curved plate branch requires a logarithmic mode"
                )
            coeff = np.zeros(4, complex)
        else:
            coeff = np.linalg.solve(A, rhs)
        terms.append((lam + n, coeff))
