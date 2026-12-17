"""Complex plane wave and a nonconstant load for -Delta u - 2u = f."""

import numpy as np

import ecem


def wave(x, y):
    return np.exp(1j * x)


u = ecem.second_order("L", kappa=-2, f=lambda x, y: -wave(x, y), g=wave, M=26, N=32)
x = np.array([-0.3, 0.1, 0.6])
np.testing.assert_allclose(u(x, 0.3), wave(x, 0.3), atol=1e-7)
print(u.summary())
