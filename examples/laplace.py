"""Laplace equation on the two polygonal comparison domains."""

import numpy as np

import ecem as e


def shapes():
    j = np.arange(12)
    r = np.where(j % 2 == 0, 6 / 7, 4 / 7)
    yield (
        "snowflake",
        e.Polygon(
            np.c_[r * np.cos(j * np.pi / 6), r * np.sin(j * np.pi / 6)], center=(0, 0)
        ),
    )
    vertices = np.array(
        [(1, 2), (1, 3), (0, 2), (1, 1), (2, 1), (2, 0), (3, 1), (3, 2)]
    )
    yield "drum", e.Polygon((vertices - 1.5) / 1.8)


if __name__ == "__main__":
    for name, d in shapes():
        u = e.laplace(d, lambda x, y: x * x, M=42, tau=6)
        print(name, u.summary())
