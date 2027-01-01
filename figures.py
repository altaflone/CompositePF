"""Figures: mesh with supports and load, load curve, phase field."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from element import shape_functions

COLOURS = LinearSegmentedColormap.from_list("phase", [
    (0.0, "#0a1fe0"), (0.25, "#12c3e8"), (0.5, "#2fd06a"), (0.75, "#f4e90a"), (0.9, "#f98c0a"), (1.0, "#e00f0a")])


def element_sizes(nodes, elements):
    """Smallest side of every element."""
    corner = nodes[elements[:, [0, 2, 4, 6]]]
    side = np.linalg.norm(np.roll(corner, -1, axis=1) - corner, axis=2)
    return side.min(axis=1)


def element_edges(nodes, elements):
    """Outline of every element through its eight nodes."""
    return nodes[elements[:, [0, 1, 2, 3, 4, 5, 6, 7, 0]]]


def notch_nodes(nodes):
    """Nodes that exist twice at the same place: the two faces of the notch."""
    _, first, count = np.unique(np.round(nodes, 9), axis=0, return_index=True, return_counts=True)
    return first[count > 1]


# point where the crack starts, for the enlarged part of the mesh figure
CRACK_START = {"beam_holes": (4.0, 1.0), "beam_off": (2.8, 0.4), "beam": (4.0, 0.4), "hole": (0.1, 0.0),
               "ply": (0.0, 0.15), "notched": (4.8, 0.0), "layup": (0.0, 0.35)}


def crack_start(name):
    for start, point in CRACK_START.items():
        if name.startswith(start):
            return np.array(point)
    return np.array([0.5, 0.5])                           # end of the slit in the square plates


def mesh(path, name, title, nodes, elements, fixed, v, l):
    """Whole mesh with the prescribed values, and the elements where the crack starts."""
    x, y = nodes.T
    n = 3 * len(nodes)
    load = np.flatnonzero(v[:n])
    is_fixed = np.zeros(n, bool)
    is_fixed[fixed[fixed < n]] = True
    is_fixed[load] = False
    held_x, held_y, held_d = (np.flatnonzero(is_fixed[i::3]) for i in range(3))
    moved = np.unique(load // 3)
    notch = notch_nodes(nodes)

    tall = np.ptp(y) > 1.5 * np.ptp(x)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 6) if tall else (12, 6), constrained_layout=True)
    for axis, width in ((a, 0.25), (b, 0.6)):
        axis.add_collection(LineCollection(element_edges(nodes, elements), colors="0.25", linewidths=width))
        axis.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")

    a.plot(x[held_d], y[held_d], "o", color="#ffc27a", ms=2.5, zorder=0, label="d prescribed")
    a.plot(x[held_x], y[held_x], "b|", ms=9, mew=1.2, label="ux prescribed")
    a.plot(x[held_y], y[held_y], "g_", ms=9, mew=1.2, label="uy prescribed")
    a.plot(x[moved], y[moved], "m.", ms=5, label="applied displacement")
    if len(notch):
        a.plot(x[notch], y[notch], "r.", ms=3, label="notch (double nodes)")
    dx, dy = np.ptp(x), np.ptp(y)
    a.set(xlim=(x.min() - 0.05*dx, x.max() + 0.05*dx), ylim=(y.min() - 0.05*dy, y.max() + 0.05*dy))
    a.set_title(f"{len(elements)} eight-node elements, {len(nodes)} nodes", fontsize=10)

    r = 6 * l
    cx, cy = crack_start(name)
    near = (abs(x - cx) < r) & (abs(y - cy) < r)
    b.plot(x[near], y[near], "ko", ms=1.8)
    b.plot(x[notch], y[notch], "r.", ms=6)
    b.set(xlim=(cx - r, cx + r), ylim=(cy - r, cy + r))
    b.set_title(f"Enlarged part of {12*l:g} mm where the crack starts, l = {l:g} mm", fontsize=10)
    a.add_patch(plt.Rectangle((cx - r, cy - r), 2*r, 2*r, fill=False, color="blue", lw=1.2, zorder=5))

    fig.suptitle(title, fontsize=11)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=8, frameon=False)
    fig.savefig(path, dpi=250)
    plt.close(fig)


def load_curve(path, title, curve, stored, labels):
    fig, a = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
    a.plot(*stored.T, color="0.65", lw=3, label="stored result")
    a.plot(*curve.T, "k.-", lw=1, ms=4, label="this calculation")
    a.set(xlabel=labels[0], ylabel=labels[1], title=title)
    a.legend(frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def crack(path, title, nodes, elements, d, parts=4):
    """Phase field, interpolated inside every element with the shape functions."""
    s = np.linspace(-1, 1, parts + 1)
    N = np.array([shape_functions(xi, eta)[0][0] for eta in s for xi in s])
    points = (N @ nodes[elements]).reshape(-1, 2)
    values = (d[elements] @ N.T).ravel()

    # two triangles in each of the small squares of an element
    k = np.arange((parts + 1)**2).reshape(parts + 1, parts + 1)
    p1, p2, p3, p4 = (c.ravel() for c in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    triangles = np.vstack((np.column_stack((p1, p2, p3)), np.column_stack((p1, p3, p4))))
    triangles = (triangles + len(N) * np.arange(len(elements))[:, None, None]).reshape(-1, 3)

    fig, a = plt.subplots(figsize=(7, 5.4), constrained_layout=True)
    colour = a.tripcolor(*points.T, triangles, np.clip(values, 0, 1), cmap=COLOURS, vmin=0, vmax=1,
                         shading="gouraud", rasterized=True)
    a.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
    a.set_title(title, fontsize=10)
    fig.colorbar(colour, ax=a, shrink=0.8, label="phase field d")
    fig.savefig(path, dpi=250)
    plt.close(fig)
