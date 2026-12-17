"""Regular disk columns and second-order corner responses."""

import numpy as np


def arnoldi(z, w, M):
    """Weighted Arnoldi with two passes, on scaled complex coordinates."""
    H = np.zeros((M + 1, M), complex)
    Q = np.ones((len(z), M + 1), complex)
    for k in range(M):
        A = Q[:, : k + 1]
        v = z * Q[:, k]
        for _ in range(2):
            h = A.conj().T @ (w * v)
            H[: k + 1, k] += h
            v -= A @ h
        norm = np.sqrt(w @ abs(v) ** 2)
        if norm < 1e-14:
            raise ValueError("Arnoldi breakdown; increase boundary sampling")
        H[k + 1, k] = norm
        Q[:, k + 1] = v / norm
    return H


def polynomial(z, domain, H, plate):
    u = (z - domain.origin) / domain.radius
    V = np.ones((len(z), len(H)), complex)
    D = np.zeros_like(V)
    for m in range(len(H) - 1):
        h = H[: m + 1, m]
        V[:, m + 1] = (u * V[:, m] - V[:, : m + 1] @ h) / H[m + 1, m]
        D[:, m + 1] = (V[:, m] + u * D[:, m] - D[:, : m + 1] @ h) / H[m + 1, m]
    D /= domain.radius
    for j in range(len(H)):
        v, d = V[:, j], D[:, j]
        yield v.real, d.real, -d.imag
        if j:
            yield v.imag, d.imag, d.real
        if plate:
            # Polynomial biharmonic companion |u|^2 h, orthogonalized in angle.
            r2 = abs(u) ** 2
            a, b = 2 * u.real / domain.radius, 2 * u.imag / domain.radius
            p, px, py = r2 * v, r2 * d + a * v, 1j * r2 * d + b * v
            yield p.real, px.real, py.real
            if j:
                yield p.imag, px.imag, py.imag


def radial(r, R, k, v, log=False):
    """Normalized Fourier–Bessel mode and optional derivative in its order."""
    y = k * r * r / 4
    term = np.ones_like(r)
    total = term.copy()
    derivative = np.zeros_like(r)
    harmonic = 0.0
    for j in range(1, 200):
        term = term * y / (j * (v + j))
        total += term
        if log:
            harmonic += 1 / (v + j)
            derivative -= harmonic * term
        if np.max(abs(term)) < (1e-17 if log else 2e-16 * max(1.0, np.max(abs(total)))):
            prefactor = (r / R) ** v
            if log:
                return prefactor * total, prefactor * (
                    np.log(r / R) * total + derivative
                )
            return prefactor * total
    raise ArithmeticError("Bessel series did not converge")


def disk(z, domain, k, M):
    r = abs(z - domain.origin)
    t = np.angle(z - domain.origin)
    for m in range(M + 1):
        u = radial(r, domain.radius, k, m)
        yield u * np.cos(m * t)
        if m:
            yield u * np.sin(m * t)


def corner(z, corners, R, k, tau, logs):
    for p, start, w in corners:
        r = np.maximum(abs(z - p), 1e-300)
        cut = (2 * np.pi - w) / 2
        t = np.mod(np.angle(z - p) - start + cut, 2 * np.pi) - cut
        for n in range(1, int(tau * w / np.pi) + 2):
            v = n * np.pi / w
            if v >= tau:
                break
            s = np.sin(v * t)
            if abs(v - round(v)) > 1e-10:
                yield radial(r, R, k, v) * s
            elif logs:
                c = np.cos(v * t)
                f, df = radial(r, R, k, v, True)
                yield df * c - f * t * s
                yield df * s + f * t * c


def validate_cuts(domain):
    for p, a, w in domain.corners:
        if w >= 2 * np.pi:
            continue
        q = (np.r_[domain.outline, domain.outline[0]] - p) * np.exp(-1j * (a + w / 2))
        lo, hi = q[:-1], q[1:]
        mask = (lo.imag > 0) != (hi.imag > 0)
        t = -lo[mask].imag / (hi[mask] - lo[mask]).imag
        if np.any((lo[mask] + t * (hi[mask] - lo[mask])).real < -1e-9):
            raise ValueError(
                "Corner branch cut enters the domain; use tau=0 or split the domain"
            )
