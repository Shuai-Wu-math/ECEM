"""Clamped plate with repeated factors (-Delta + 1)^2."""

import ecem

domain = ecem.Polygon(
    [(0, 0), (1, 0), (1, 1), (-1, 1), (-1, -1), (0, -1)], center=(-0.4, 0.3)
)
u = ecem.fourth_order(domain, a=2, b=1, f=1, M=45, tau=8.25, boundary_points=108)
print("Regular and corner columns:", u.regular_dof, u.corner_dof)
print("Deflection:", u(-0.5, 0.5))
