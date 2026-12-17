"""A custom polygon with one Dirichlet value or function per edge."""

import numpy as np

import ecem

square = ecem.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
# The exact solution is y. List data counterclockwise from the bottom edge.
u = ecem.laplace(square, g=[0, lambda x, y: y, 1, lambda x, y: y])
x = np.linspace(0.1, 0.9, 9)
np.testing.assert_allclose(u(x, x), x, atol=1e-10)
print(u.summary())
