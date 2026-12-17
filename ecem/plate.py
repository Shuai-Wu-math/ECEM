"""Clamped-plate radial families and boundary-completed corner columns."""

from functools import lru_cache

import numpy as np
from scipy.linalg import svd
from scipy.optimize import root


@lru_cache(maxsize=256)
def exponents(w, tau):
    """Roots lambda=1+s of the clamped wedge pencil in the upper half-plane."""
    roots = []
    for sign in (-1, 1):

        def equation(pair, sign=sign):
            s = pair[0] + 1j * pair[1]
            value = np.sin(s * w) - sign * s * np.sin(w)
            return [value.real, value.imag]

        for x in np.arange(0.3, tau + 1e-8, 0.45):
            for y in (0.02, 0.4, 1.0, 2.0):
                z = root(equation, [x, y], tol=1e-11).x
                s = z[0] + 1j * z[1]
                if (
                    np.linalg.norm(equation(z)) < 1e-8
                    and 0.01 < s.real <= tau - 1 + 1e-10
                    and -1e-7 < s.imag < 6
                    and abs(s - 1) > 1e-5
                    and all(abs(s - r) > 1e-5 for r in roots)
                ):
                    roots.append(s.real + 1j * max(s.imag, 0.0))
    return tuple(1 + s for s in sorted(roots, key=lambda t: (t.real, t.imag)))


def trace(mu, w):
    v = mu - 2
    c, s = np.cos(mu * w), np.sin(mu * w)
    C, S = np.cos(v * w), np.sin(v * w)
    return np.array(
        [[1, 0, 1, 0], [0, mu, 0, v], [c, s, C, S], [-mu * s, mu * c, -v * S, v * C]],
        complex,
    )


def factor(op, mu, j, q):
    """Coefficient at degree mu+2j in P_mu or Q_(mu-2)."""
    a, b = op
    nu = mu - 2 * q
    last, current = (0j, 1 + 0j) if q else (1 + 0j, a / 2 + 0j)
    for _ in range(1, j + q):
        last, current = current, a * current - b * last
    den = 1 + 0j
    for h in range(1, j + q + 1):
        den *= 4 * h * (nu + h)
    return (4 * (mu - 1) if q else 1) * current / den


def complete(op, corners, tau, jets=None):
    """One real column per real branch, two per conjugate pair."""
    for p, start, w in corners:
        for lam in exponents(w, tau):
            c = svd(trace(lam, w))[2][-1].conj()
            c *= np.exp(-1j * np.angle(c[np.argmax(abs(c))]))
            if lam.imag < 1e-7:
                c = c.real.astype(complex)
            terms = [(lam, c)]
            if jets and p in jets:
                from .curvature import continue_plate

                depth = int(np.floor(tau - lam.real + 1e-10))
                continue_plate(op, w, jets[p], terms, depth)
            elif op != (0, 0):
                depth = int(np.floor((tau - lam.real + 1e-10) / 2))
                for j in range(1, depth + 1):
                    rhs = np.zeros(4, complex)
                    for i, (mu, b) in enumerate(terms):
                        pair = [factor(op, mu, j - i, q) for q in (0, 1)]
                        rhs -= trace(mu, w) @ (b * np.repeat(pair, 2))
                    mu = lam + 2 * j
                    T = trace(mu, w)
                    if np.linalg.cond(T) > 1e12:
                        raise ValueError(
                            "Resonant corner recurrence requires a limiting mode"
                        )
                    terms.append((mu, np.linalg.solve(T, rhs)))
            yield p, start, w, terms, lam.imag > 1e-7


def radial(op, nu, r, q):
    """Mean and scaled divided difference, also valid at repeated roots."""
    a, b = op
    dtype = np.result_type(r.dtype, np.complex128).type
    nu = dtype(nu) if r.dtype.itemsize > 8 else complex(nu)
    past, now = (0j, 1 + 0j) if q else (1 + 0j, a / 2 + 0j)
    power = r.astype(dtype) ** nu
    value = np.zeros_like(power)
    deriv = np.zeros_like(power)
    quiet = 0
    for j in range(180):
        coeff = past if j == 0 else now
        term = (4 * (nu + 1) * coeff if q else coeff) * power
        dt = (nu + 2 * j) * term / r
        value += term
        deriv += dt
        if j >= 6 and np.max(abs(term)) < 2e-16 and np.max(abs(dt)) < 2e-16:
            quiet += 1
            if quiet >= 5:
                return value, deriv
        else:
            quiet = 0
        if j:
            past, now = now, a * now - b * past
        power = power * r * r / (4 * (j + 1) * (nu + j + 1))
    raise ArithmeticError("Radial series failed to converge")


def regular(z, domain, op, M):
    dx = z.real - domain.center[0]
    dy = z.imag - domain.center[1]
    r = np.maximum(np.hypot(dx, dy), 1e-30)
    t = np.arctan2(dy, dx)
    ca, sa = np.cos(t), np.sin(t)
    for m in range(M + 1):
        c, s = np.cos(m * t), np.sin(m * t)
        for q in (0, 1):
            u, v = radial(op, m, r, q)
            u, v = u.real, v.real
            scale = r.dtype.type(domain.radius) ** (m + 2 * q)
            for h, dh in [(c, -m * s), (s, m * c)][: 1 + (m > 0)]:
                yield (
                    u * h / scale,
                    (v * h * ca - u * dh * sa / r) / scale,
                    (v * h * sa + u * dh * ca / r) / scale,
                )


def singular(z, op, specs):
    for p, start, w, terms, complex_pair in specs:
        dx, dy = z.real - p.real, z.imag - p.imag
        r = np.maximum(np.hypot(dx, dy), 1e-30)
        t = np.arctan2(dy, dx)
        pi = np.arccos(np.longdouble(-1)) if r.dtype.itemsize > 8 else np.pi
        cut = (2 * pi - w) / 2
        theta = np.mod(t - start + cut, 2 * pi) - cut
        result = np.zeros((3, len(z)), z.dtype)
        for mu, (a, b, c, d) in terms:
            if r.dtype.itemsize > 8:
                mu = np.clongdouble(mu)
            nu = mu - 2
            P, Pr = radial(op, mu, r, False)
            Q, Qr = radial(op, nu, r, True)
            C, S = np.cos(mu * theta), np.sin(mu * theta)
            U, V = np.cos(nu * theta), np.sin(nu * theta)
            g, h = a * C + b * S, c * U + d * V
            dg, dh = mu * (-a * S + b * C), nu * (-c * V + d * U)
            dr = Pr * g + Qr * h
            dt = (P * dg + Q * dh) / r
            result[0] += P * g + Q * h
            result[1] += dr * np.cos(t) - dt * np.sin(t)
            result[2] += dr * np.sin(t) + dt * np.cos(t)
        yield result.real
        if complex_pair:
            yield result.imag
