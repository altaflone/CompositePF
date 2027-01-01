"""Sharp crack in the centre-notched lamina with the fibres along the load (theta = 90 deg).

    python sharp_crack.py

The crack is a slit in an elastic lamina. It grows either across the fibres, in the line of the
notch, or along them, as a vertical split that starts at each end of the notch (upwards at the right
end, downwards at the left end). The stiffness k(a) = F/u is calculated for two crack lengths, and
the edge displacement at which the crack is in equilibrium follows from G = Gc with

    G = -(1/2) u^2 dk/d(crack area),     crack area = 2 a x 1 mm.

The displacement of the crossing crack is for Gc across the fibres = Gc (1 + beta)^(1/2) and is
therefore proportional to (1 + beta)^(1/4). Units: N, mm, MPa.
"""
import numpy as np
from scipy.sparse.linalg import splu

from assembly import Model
from specimens import hta6376

TOL = 1e-9
A0 = 4.8                                    # half notch length
# half width and half height
PLATES = {"tested": (24.0, 75.0),           # plies of the tests, 48 mm x 150 mm
          "calculated": (12.5, 24.0)}       # plate of the phase-field calculations, 25 mm x 48 mm


def spaced(a, b, h, ratio=1.25, largest=1.0):
    """Points from a to b. The spacing is h at a and grows towards b."""
    step = [h]
    while sum(step) < b - a:
        step.append(min(step[-1] * ratio, largest))
    return a + (b - a) * np.r_[0.0, np.cumsum(step)] / sum(step)


def grid_lines(fine, half, h):
    """Grid lines from -half to half that are close to each other at the points in fine."""
    points = np.unique(np.r_[-half, fine, half])
    lines = [-half]
    for a, b in zip(points[:-1], points[1:]):
        if a in fine and b in fine:
            part = spaced(a, 0.5 * (a + b), h)
            part = np.r_[part, (a + b - part)[::-1][1:]]
        elif a in fine:
            part = spaced(a, b, h)
        else:
            part = (a + b - spaced(a, b, h))[::-1]
        lines += list(part[1:])
    return np.array(lines)


def eight_node_grid(xl, yl):
    """Nodes and elements of a rectangular grid, numbered as in element.py."""
    nx, ny = len(xl) - 1, len(yl) - 1
    X, Y = np.zeros(2*nx + 1), np.zeros(2*ny + 1)
    X[::2], X[1::2] = xl, 0.5 * (xl[1:] + xl[:-1])
    Y[::2], Y[1::2] = yl, 0.5 * (yl[1:] + yl[:-1])
    used = np.ones((2*nx + 1, 2*ny + 1), bool)
    used[1::2, 1::2] = False                                     # no node at the element centre
    number = np.full(used.shape, -1)
    number[used] = np.arange(used.sum())
    i, j = np.nonzero(used)
    a, b = [m.ravel() for m in np.meshgrid(2*np.arange(nx), 2*np.arange(ny), indexing="ij")]
    around = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    elements = np.column_stack([number[a + p, b + r] for p, r in around])
    return np.column_stack((X[i], Y[j])), elements


def stiffness(path, a, h, plate):
    """k = F/u of the plate with cracks of length a. Returns k and the number of elements."""
    W, H = PLATES[plate]
    if path == "along":
        xl, yl = grid_lines(np.array([-A0, A0]), W, h), grid_lines(np.array([-a, 0.0, a]), H, h)
    else:
        xl, yl = grid_lines(np.array([-A0 - a, -A0, A0, A0 + a]), W, h), grid_lines(np.array([0.0]), H, h)
    nodes, elements = eight_node_grid(xl, yl)
    x, y = nodes.T
    cx, cy = nodes[elements].mean(axis=1).T
    copies = []

    def cut(on_face, one_side):
        """Give the elements on one side of a slit their own copies of the nodes on it."""
        for node in np.flatnonzero(on_face):
            row, column = np.nonzero(elements == node)
            keep = one_side[row]
            elements[row[keep], column[keep]] = len(nodes) + len(copies)
            copies.append(nodes[node])

    end = A0 if path == "along" else A0 + a
    cut((abs(y) < TOL) & (abs(x) < end - TOL), cy > 0)
    if path == "along":
        cut((abs(x - A0) < TOL) & (y > -TOL) & (y < a - TOL), (cx < A0) & (cy > 0))
        cut((abs(x + A0) < TOL) & (y < TOL) & (y > -a + TOL), (cx > -A0) & (cy < 0))
    nodes = np.vstack((nodes, copies))

    model = Model(nodes, elements, np.full(len(elements), 90.0), {**hta6376(0.0), "k": 0.0})
    K = model.assemble(np.zeros(model.n), np.zeros(len(nodes)), "u")[1].tocsc()
    upper, lower = np.flatnonzero(nodes[:, 1] > H - TOL), np.flatnonzero(nodes[:, 1] < -H + TOL)
    edges = np.r_[upper, lower]
    fixed = np.r_[3*edges, 3*edges + 1, np.arange(2, model.n, 3)]
    free = np.setdiff1d(np.arange(model.n), fixed)
    v = np.zeros(model.n)
    v[3*upper + 1], v[3*lower + 1] = 0.5, -0.5
    v[free] = splu(K[free][:, free]).solve(-(K @ v)[free])
    return v @ K @ v, len(elements)


def equilibrium_displacement(path, a, h, plate):
    """Edge displacement (mm) and load (N) for G = Gc = toughness along the fibres."""
    k1, k2 = stiffness(path, 0.9 * a, h, plate)[0], stiffness(path, 1.1 * a, h, plate)[0]
    u = np.sqrt(2 * hta6376(0.0)["Gc"] * 2 * 0.2 * a / (k1 - k2))
    return u, 0.5 * (k1 + k2) * u


if __name__ == "__main__":
    lengths = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0])
    for plate in PLATES:
        rows = []
        print(f"{plate} plate\n a (mm)   along the fibres (um)   across them with beta = 0 (um)   load of the split (N)")
        for a in lengths:
            h = min(a / 16, 0.1)
            (along, load), (across, _) = [equilibrium_displacement(path, a, h, plate) for path in ("along", "across")]
            along, across = 1e3 * along, 1e3 * across
            rows.append([a, along, across, load])
            print(f"{a:6.2f}   {along:12.2f} {across:22.2f} {load:16.0f}", flush=True)
        table = np.array(rows)
        np.savetxt(f"data/sharp_crack_90_{plate}.csv", table, delimiter=",", fmt="%.6g", comments="",
                   header="crack_length_mm,u_along_fibres_um,u_across_fibres_beta0_um,load_along_fibres_N")
        along, across = table[:, 1], table[:, 2]
        print(f"  a split can start above beta = {(along[1] / across[1])**4 - 1:.0f} (a = 0.05 mm)")
        print(f"  and passes its maximum before a crossing crack starts above beta = {(along.max() / across[1])**4 - 1:.0f}\n")
