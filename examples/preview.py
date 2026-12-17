"""Render the README preview from computed fields."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import ecem
from examples.stokes import contraction


def main():
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 3.3),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1.65]},
    )
    plate = ecem.Polygon(
        [(0, 0), (1, 0), (1, 1), (-1, 1), (-1, -1), (1, -1)], center=(-0.4, 0.3)
    )
    fields = [
        ecem.second_order("L", 1, 1, M=32, tau=8),
        ecem.fourth_order(plate, 4, 1, 1, M=45, tau=8.25, boundary_points=108),
        contraction(M=52, tau=7),
    ]
    for ax, u, title in zip(
        axes,
        fields,
        ["Screened Poisson", "Clamped plate", "Stokes stream function"],
        strict=True,
    ):
        z = u.domain.outline
        x, y = np.meshgrid(
            np.linspace(z.real.min(), z.real.max(), 137),
            np.linspace(z.imag.min(), z.imag.max(), 137),
        )
        mask = u.domain.contains(x, y)
        h = np.full_like(x, np.nan)
        h[mask] = u(x[mask], y[mask])
        ax.contourf(x, y, h, levels=36, cmap="viridis")
        ax.contour(x, y, h, levels=10, colors="white", linewidths=0.55, alpha=0.75)
        ax.plot(z.real, z.imag, color="#183047", lw=1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, color="#183047", fontsize=14)
    fig.savefig(Path(__file__).with_name("fields.png"), dpi=150)


if __name__ == "__main__":
    main()
