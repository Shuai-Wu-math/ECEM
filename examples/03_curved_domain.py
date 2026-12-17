"""A parabolic arc, its derivative, and two straight edges."""

import ecem

wall = ecem.Curve(
    lambda t: t,
    lambda t: 0.15 * t * (t - 1),
    lambda t: 1,
    lambda t: 0.15 * (2 * t - 1),
    derivative=lambda order, t: 0.3j if order == 2 else 0j,
)
domain = ecem.Domain([wall, ecem.Line((1, 0), (0, 1)), ecem.Line((0, 1), (0, 0))])
u = ecem.biharmonic(domain, f=1, M=30, tau=7)
print("Deflection at (0.2, 0.2):", u(0.2, 0.2))
print(u.summary())
