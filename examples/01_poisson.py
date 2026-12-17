"""Constant load on the L-shaped domain."""

import matplotlib.pyplot as plt

import ecem

u = ecem.poisson("L", f=1, M=32, tau=8)
print("u(-0.4, 0.2) =", u(-0.4, 0.2))
u.plot(n=91).set_title("Poisson equation on an L-shaped domain")
plt.show()
