"""Recompute the four clamped-plate errors on fixed quadrature nodes."""

import numpy as np

import ecem
from ecem import plate

from .check import DATA, plates


def table_row(name, d, a, b):
    u = ecem.fourth_order(d, a, b, 1, M=45, tau=8.25, boundary_points=108)
    specs = list(plate.complete((a, b), d.corners, 8.25))
    dtype = np.float64 if name == "cross" else np.longdouble

    def fields(z, normal=None):
        z = z.astype(np.complex128 if name == "cross" else np.clongdouble)
        out = np.zeros((3, len(z)), dtype=dtype)
        out[0] += 1 / b
        coeff = u.coefficients.astype(dtype)
        cols = list(plate.regular(z, d, (a, b), 45))
        for k in range(3):
            out[k] += np.column_stack([v[k] for v in cols]) @ coeff[:182]
        for c, col in zip(coeff[182:], plate.singular(z, (a, b), specs), strict=True):
            out += c * col
        if normal is None:
            return out[0]
        return out[0], out[1] * normal.real + out[2] * normal.imag

    with np.load(DATA / f"{name}.npz") as ref:
        z = ref["x"] + 1j * ref["y"]
        w = ref["w"]
        r = ref["u"].astype(dtype)
    values = np.concatenate([fields(z[i : i + 1800]) for i in range(0, len(z), 1800)])
    diff = values - r
    interior = np.sqrt((w @ (diff * diff)) / (w @ (r * r)))
    z, n, w, _ = d.sample(213, 3.0, plate=True)
    traces = np.hstack(
        [
            np.asarray(fields(z[i : i + 1800], n[i : i + 1800]))
            for i in range(0, len(z), 1800)
        ]
    )
    rms = np.sqrt((traces**2 @ w) / w.sum())
    return u.corner_dof, interior, *rms


if __name__ == "__main__":
    print("Domain          L    Relative L2     Value RMS     Normal RMS")
    for args in plates():
        L, e, v, g = table_row(*args)
        print(f"{args[0]:12} {L:4d}   {e:12.5e}  {v:12.5e}  {g:12.5e}", flush=True)
        if not (e < 1e-5 and v < 1e-7 and g < 1e-7):
            raise ArithmeticError(args[0])
