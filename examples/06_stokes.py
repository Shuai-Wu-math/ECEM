"""Recover the Stokes velocity from the stream function."""

import numpy as np

from examples.stokes import cavity

psi = cavity(M=52, tau=7)
dx, dy = psi.gradient(0, 0)
print("Velocity at the center:", dy, -dx)
np.testing.assert_allclose(psi(0, 0), -0.117902311184435, rtol=0, atol=1e-7)
