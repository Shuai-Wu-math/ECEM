"""Stream functions for the manuscript's three Stokes configurations."""

import numpy as np

import ecem as e


def lid(z, direction=None):
    """Biharmonic r*Phi(theta) lift of the two unit-lid velocity jumps."""
    out = np.zeros_like(z.real)
    w = np.pi / 2
    for vertex, start, v0, v1 in [(1 + 1j, np.pi, -1, 0), (-1 + 1j, -np.pi / 2, 0, 1)]:
        # Phi(0)=Phi(w)=0, Phi'(0)=v0, Phi'(w)=v1, w=pi/2.
        B, C, D = np.linalg.solve([[1, 1, 0], [1, 0, w], [0, -w, 1]], [v0, 0, v1])
        angle = np.angle(z - vertex)
        t = (angle - start + 3 * np.pi / 4) % (2 * np.pi) - 3 * np.pi / 4
        s, c = np.sin(t), np.cos(t)
        phi = B * s + C * t * c + D * t * s
        if direction is None:
            out += abs(z - vertex) * phi
        else:
            dphi = B * c + C * (c - t * s) + D * (s + t * c)
            d = direction * np.exp(-1j * angle)
            out += phi * d.real + dphi * d.imag
    return out


def cavity(**kw):
    square = e.Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    return e.biharmonic(
        square,
        particular=lambda x, y: lid(x + 1j * y),
        particular_normal=lambda x, y, nx, ny: lid(x + 1j * y, nx + 1j * ny),
        g1=[0, 0, 1, 0],
        **kw,
    )


def step(**kw):
    d = e.Polygon([(-2, 0), (0, 0), (0, -1), (4, -1), (4, 1), (-2, 1)], center=(1, 0))

    def inlet(x, y):
        return 2 * y * y - 4 * y**3 / 3

    def outlet(x, y):
        return 1 / 3 + y / 2 - y**3 / 6

    return e.biharmonic(d, g0=[0, 0, 0, outlet, 2 / 3, inlet], **kw)


def curved_cavity(center=(0, 0.12), radius=None):
    def wall(x0, s, h):
        return e.Curve(
            lambda t: x0 + s * t,
            lambda t: 0.12 * (1 - (x0 + s * t) ** 2) + h,
            lambda t: s,
            lambda t: -0.24 * (x0 + s * t) * s,
            derivative=lambda order, t: -0.24j if order == 2 else 0j,
        )

    d = e.Domain(
        [
            wall(-1, 1, -0.34),
            e.Line((0, -0.22), (0, -0.10)),
            wall(0, 1, -0.22),
            e.Line((1, -0.22), (1, 0.22)),
            wall(1, -1, 0.22),
            e.Line((0, 0.34), (0, 0.46)),
            wall(0, -1, 0.34),
            e.Line((-1, 0.34), (-1, -0.34)),
        ],
        center=center,
        radius=radius,
    )
    return d


def contraction(**kw):
    return e.biharmonic(curved_cavity(), f=20, **kw)


if __name__ == "__main__":
    for case in (cavity, step, contraction):
        u = case(M=52, tau=7)
        assert np.isfinite(u.boundary_residual) and u.boundary_residual < 2e-7
        if case != cavity:
            v = case(M=62, tau=8)
            x, y = np.meshgrid(
                np.linspace(-1.95, 3.95, 49), np.linspace(-0.97, 0.97, 28)
            )
            mask = u.domain.contains(x, y)
            z = u(x[mask], y[mask])
            ref = v(x[mask], y[mask])
            change = np.linalg.norm(z - ref) / np.linalg.norm(ref)
            print(case.__name__, "relative change", change)
            assert change < 1e-4
        print(
            case.__name__,
            float(u(0.5, 0.15) if case == step else u(0, 0)),
            u.boundary_residual,
            flush=True,
        )
        if case == cavity:
            assert abs(u(0, 0) + 0.117902311184435) < 1e-6
