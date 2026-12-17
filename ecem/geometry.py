"""Oriented boundary primitives. Parameter intervals are [0,1]."""

import numpy as np
from matplotlib.path import Path

pi = np.pi


class Curve:
    def __init__(self, x, y, dx, dy, *, derivative=None):
        self.derivative = derivative
        self.funcs = x, y, dx, dy

    def __call__(self, t):
        t = np.asarray(t, float)
        x, y, a, b = [np.broadcast_to(f(t), t.shape) for f in self.funcs]
        return x + 1j * y, a + 1j * b

    def jet(self, end, depth):
        """Coefficients of z-z0 = tangent*s*(1+c1*s+...), with s pointing away."""
        from math import factorial

        sign = 1 - 2 * end
        velocity = complex(self(float(end))[1])
        speed = abs(velocity)
        coeff = np.zeros(depth + 1, complex)
        coeff[0] = 1
        if not depth:
            return coeff
        if self.derivative is None:
            # Differentiate the supplied tangent from the interior of the edge.
            h = 0.001 * sign
            u = end + h * np.arange(5)
            acc = np.dot([-25, 48, -36, 16, -3], self(u)[1] - velocity) / (12 * h)
            coeff[1] = sign * acc / (2 * velocity * speed)
        else:
            for k in range(1, depth + 1):
                coeff[k] = (
                    self.derivative(k + 1, end)
                    / velocity
                    * (sign / speed) ** k
                    / factorial(k + 1)
                )
        if not np.all(np.isfinite(coeff)):
            raise ValueError("Nonfinite endpoint derivatives")
        return coeff


class Line(Curve):
    def jet(self, end, depth):
        return np.r_[1.0 + 0j, np.zeros(depth, complex)]

    def __init__(self, start, end):
        p, q = complex(*start), complex(*end)
        if p == q:
            raise ValueError("Zero length edge")
        self.p, self.d = p, q - p

    def __call__(self, t):
        return self.p + self.d * np.asarray(t), np.full_like(t, self.d, dtype=complex)


class Arc(Curve):
    def jet(self, end, depth):
        t = 1j * np.sign(self.span) * (1 - 2 * end) / self.r
        return np.r_[1.0 + 0j, np.cumprod(t / np.arange(2, depth + 2))]

    def __init__(self, center, radius, start, end):
        if radius <= 0 or end == start:
            raise ValueError("Invalid arc")
        self.c, self.r, self.a, self.span = complex(*center), radius, start, end - start

    def __call__(self, t):
        v = self.r * np.exp(1j * (self.a + self.span * np.asarray(t)))
        return self.c + v, 1j * self.span * v


class Domain:
    def __init__(self, edges, *, center=None, radius=None):
        self.edges = tuple(edges)
        if not self.edges:
            raise ValueError("Empty boundary")
        self.corners = []
        self._sides = {}
        for prev, edge in zip(self.edges[-1:] + self.edges[:-1], self.edges):
            q, d = prev(1.0)
            p, e = edge(0.0)
            if abs(p - q) > 1e-10 or min(abs(e), abs(d)) == 0:
                raise ValueError("Disconnected boundary or zero endpoint tangent")
            start = np.arctan2(e.imag, e.real)
            w = float(np.mod(np.arctan2(-d.imag, -d.real) - start, 2 * pi))
            if abs(w - pi) > 1e-9:
                self.corners.append((complex(p), float(start), w))
                if not (isinstance(edge, Line) and isinstance(prev, Line)):
                    self._sides[complex(p)] = (edge, prev)
        self.outline = z = np.concatenate(
            [e(np.arange(256) / 256)[0] for e in self.edges]
        )
        self.path = Path(np.c_[z.real, z.imag])
        pts, normals, weights, _ = self.sample(80, 1)
        self.area = 0.5 * np.sum(weights * (pts * normals.conj()).real)
        self.perimeter = weights.sum()
        if not self.area > 0:
            raise ValueError("Provide a simple counterclockwise boundary")
        if center is None:
            x, y = np.meshgrid(
                np.linspace(z.real.min(), z.real.max(), 33),
                np.linspace(z.imag.min(), z.imag.max(), 33),
            )
            candidates = (x + 1j * y)[self.contains(x, y)]
            if not candidates.size:
                raise ValueError("Supply an interior center")
            from scipy.spatial import cKDTree

            dist = cKDTree(self.path.vertices).query(
                np.c_[candidates.real, candidates.imag]
            )[0]
            self.origin = candidates[np.argmax(dist)]
        else:
            self.origin = complex(*center)
        if not self.contains(self.origin.real, self.origin.imag):
            raise ValueError("Center must be interior")
        r = max(abs(z - self.origin))
        self.radius = 1.05 * r if radius is None else radius
        if self.radius <= r:
            raise ValueError("Disk must enclose domain strictly")
        self.center = (self.origin.real, self.origin.imag)

    def corner_jets(self, depth):
        """Outgoing side first, then incoming side traversed in reverse."""
        return {
            p: (edge.jet(0, depth), prev.jet(1, depth))
            for p, (edge, prev) in self._sides.items()
        }

    def contains(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        return self.path.contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)

    def sample(self, n, grading=2.6, *, plate=False):
        if n < 2 or grading < 1:
            raise ValueError("Invalid boundary sampling")
        t, w = np.polynomial.legendre.leggauss(n)
        if plate:
            u = (t + 1) / 2
            s = 0.5 * u**grading
            h = (w / 2) * (0.5 * grading * u ** (grading - 1))
            v = np.r_[s, 1 - s[::-1]]
            weight = np.r_[h, h[::-1]]
        else:
            h = np.tanh(grading * t)
            v = 0.5 * (1 + h / np.tanh(grading))
            weight = w * (0.5 * grading * (1 - h * h) / np.tanh(grading))
        if len(self.edges) == 1 and not self.corners:
            v = (np.arange(n) + 0.5) / n
            weight = np.full(n, 1 / n)
        z, d = map(np.concatenate, zip(*(e(v) for e in self.edges)))
        if np.any(abs(d) == 0):
            raise ValueError("Zero tangent")
        return (
            z,
            -1j * d / abs(d),
            abs(d) * np.tile(weight, len(self.edges)),
            np.repeat(np.arange(len(self.edges)), len(v)),
        )

    def plot(self):
        import matplotlib.pyplot as plt

        z = np.r_[self.outline, self.outline[0]]
        ax = plt.gca()
        ax.plot(z.real, z.imag)
        ax.set_aspect("equal")
        return ax


class Polygon(Domain):
    def __init__(self, vertices, **kw):
        v = np.asarray(vertices, float)
        if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3 or not np.isfinite(v).all():
            raise ValueError("Provide at least three finite (x,y) vertices")
        v = list(v)
        super().__init__([Line(a, b) for a, b in zip(v, v[1:] + v[:1])], **kw)
        self.corners = []
        for j, p in enumerate(v):
            a, b = v[j - 1] - p, v[(j + 1) % len(v)] - p
            start = float(np.arctan2(b[1], b[0]))
            omega = float(np.mod(np.arctan2(a[1], a[0]) - start, 2 * pi))
            if abs(omega - pi) > 1e-9:
                self.corners.append((complex(*p), start, omega))
        if kw.get("radius") is None:
            self.radius = float(
                1.05 * np.max(np.linalg.norm(np.array(v) - self.center, axis=1))
            )


def lshape():
    return Polygon(
        [(-1, -1), (0, -1), (0, 0), (1, 0), (1, 1), (-1, 1)],
        center=(-0.5, 0.5),
        radius=1.6,
    )
