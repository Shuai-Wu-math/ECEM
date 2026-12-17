"""Curved Dirichlet branches, including resonant order derivatives.

A coefficient c[l] multiplies the l-th Taylor coefficient in epsilon of
r^v (r/R)^epsilon exp(i(v+epsilon)theta) times the Bessel series.
Take the real part after summation. Every term is an exact local PDE mode.
"""

import numpy as np

from .curvature import power


def series(v, k, degree, limit):
    """Radial power series coefficients, themselves Taylor series in epsilon."""
    c = np.zeros(degree + 1)
    c[0] = 1
    yield c
    for j in range(1, limit + 1):
        if not k:
            break
        c = c * (k / (4 * j))
        for l in range(degree + 1):
            c[l] = (c[l] - (c[l - 1] if l else 0)) / (v + j)
        yield c


def trace(v, k, a, angle, n, degree):
    """Order jet of the t^(v+n) boundary coefficient prior to log(t/R)."""
    # Write the branch on the arc as A^(v+eps) exp(i angle (v+eps)).
    h = power(a, v, n) * np.exp(1j * angle * v)
    log = np.zeros(n + 1, complex)
    log[0] = 1j * angle
    if n:
        log[1:] = np.convolve(a[1 : n + 1] * np.arange(1, n + 1), power(a, -1, n))[
            :n
        ] / np.arange(1, n + 1)
    jets = [h]
    for l in range(1, degree + 1):
        jets.append(np.convolve(jets[-1], log)[: n + 1] / l)
    result = np.zeros(degree + 1, complex)
    for j, c in enumerate(series(v, k, degree, n // 2)):
        j2 = n - 2 * j
        mag = np.convolve(power(a, j, j2), power(a.conj(), j, j2))[: j2 + 1]
        result += np.convolve([a[: j2 + 1] @ mag[::-1] for a in jets], c)[: degree + 1]
    return result


def complete(v, k, w, sides, depth, seed):
    terms = [(v, np.array(seed, complex))]
    for n in range(1, depth + 1):
        order = v + n
        size = max(len(c) for _, c in terms)
        rhs = np.zeros((2, size))
        for i, (mu, c) in enumerate(terms):
            for side, (a, theta) in enumerate(zip(sides, (0, w))):
                t = trace(mu, k, a, theta, n - i, len(c) - 1)
                for j in range(len(c)):
                    rhs[side, j] -= (c[j:] @ t[: len(c) - j]).real
        # Match descending powers of log(t/R). At resonance the derivative
        # of the sine mode provides the missing second trace.
        phase = np.exp(1j * w * order)
        resonant = abs(phase.imag) < 1e-10
        c = np.zeros(size + int(resonant), complex)
        jet = trace(order, k, sides[1], w, 0, len(c) - 1)
        for j in reversed(range(size)):
            c[j] += rhs[0, j]
            residual = rhs[1, j] - (c[j:] @ jet[: len(c) - j]).real
            if resonant:
                c[j + 1] -= 1j * residual / (w * phase.real)
            else:
                c[j] -= 1j * residual / phase.imag
        terms.append((order, c))
    return terms


def prepare(corners, jets, k, tau, logs):
    for p, start, w in corners:
        if p not in jets:
            continue
        for n in range(1, int(tau * w / np.pi) + 2):
            v = n * np.pi / w
            if v >= tau:
                break
            depth = max(0, int(np.ceil(tau - v)) - 1)
            seeds = ([0, 1], [0, -1j]) if logs else ()
            if abs(v - round(v)) > 1e-10:
                seeds = ([-1j],)
            for seed in seeds:
                yield p, start, w, v, complete(v, k, w, jets[p], depth, seed)


def evaluate(z, specs, R, k):
    for p, start, w, lam, terms in specs:
        r = np.maximum(abs(z - p), 1e-300)
        cut = (2 * np.pi - w) / 2
        theta = np.mod(np.angle(z - p) - start + cut, 2 * np.pi) - cut
        log = np.log(r / R) + 1j * theta
        out = np.zeros_like(r)
        for v, c in terms:
            h = np.zeros((len(c), len(z)))
            for j, b in enumerate(series(v, k, len(c) - 1, 199)):
                term = b[:, None] * r ** (2 * j)
                h += term
                if j and np.max(abs(term)) < 1e-17:
                    break
            else:
                if j == 199:
                    raise ArithmeticError("Radial series failed to converge")
            power_log = 1
            factor = 0j
            for l in range(len(c)):
                factor += power_log * (c[l:] @ h[: len(c) - l])
                power_log = power_log * log / (l + 1)
            out += (
                (r / R) ** lam * r ** (v - lam) * (np.exp(1j * v * theta) * factor).real
            )
        yield out
