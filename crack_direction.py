"""Direction in which a sharp crack leaves the notch of the centre-notched lamina.

    python crack_direction.py

The elastic plate with its notch is solved first. Its displacements are then prescribed on a circle
of radius 4 mm around the end of the notch, and a straight branch of 0.05 mm is added inside the
circle at an angle phi. The difference of the elastic energy without and with the branch gives the
energy release rate G(phi). By Griffith's criterion the crack takes the direction with the largest

    G(phi) / (1 + beta sin^2(phi - theta))^(1/2).

The results are written to data/crack_direction.csv. Units: N, mm, MPa.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import splu

from assembly import Model
from element import shape_functions
from sharp_crack import A0, PLATES, TOL, eight_node_grid, grid_lines, spaced
from specimens import hta6376

BRANCH, RADIUS = 0.05, 4.0


def solve_elastic(nodes, elements, theta, fixed, values):
    """Displacements (number of nodes, 2) and elastic energy."""
    model = Model(nodes, elements, np.full(len(elements), theta), {**hta6376(0.0), "k": 0.0})
    K = model.assemble(np.zeros(model.n), np.zeros(len(nodes)), "u")[1].tocsc()
    q = np.zeros(model.n)
    q[fixed] = values
    used = np.zeros(len(nodes), bool)
    used[elements] = True
    unknown = np.flatnonzero(np.repeat(used, 3) & (np.arange(model.n) % 3 != 2))
    free = np.setdiff1d(unknown, fixed)
    q[free] = splu(K[free][:, free]).solve(-(K @ q)[free])
    return np.column_stack((q[0::3], q[1::3])), 0.5 * q @ K @ q


def notched_plate(theta, plate, h=0.02):
    """Plate with the notch only. Returns a function that gives the displacement near the right end,
    and the stiffness F/u."""
    W, H = PLATES[plate]
    xl, yl = grid_lines(np.array([-A0, A0]), W, h), grid_lines(np.array([0.0]), H, h)
    nodes, elements = eight_node_grid(xl, yl)
    upper = nodes[elements].mean(axis=1)[:, 1] > 0
    face = np.flatnonzero((abs(nodes[:, 1]) < TOL) & (abs(nodes[:, 0]) < A0 - TOL))
    copy = np.arange(len(nodes))
    copy[face] = len(nodes) + np.arange(len(face))
    elements[upper] = copy[elements[upper]]
    nodes = np.vstack((nodes, nodes[face]))
    top, low = np.flatnonzero(nodes[:, 1] > H - TOL), np.flatnonzero(nodes[:, 1] < -H + TOL)
    edges = np.r_[top, low]
    u, energy_1 = solve_elastic(nodes, elements, theta, np.r_[3*edges, 3*edges + 1],
                                np.r_[np.zeros(len(edges)), np.full(len(top), 0.5), np.full(len(low), -0.5)])

    def displacement(x, y, above):
        i = np.clip(np.searchsorted(xl, x) - 1, 0, len(xl) - 2)
        j = np.clip(np.searchsorted(yl, y) - 1, 0, len(yl) - 2)
        if abs(y) < 1e-12:
            j = np.searchsorted(yl, -1e-12) if above else np.searchsorted(yl, -1e-12) - 1
        xi = 2 * (x - xl[i]) / (xl[i+1] - xl[i]) - 1
        eta = 2 * (y - yl[j]) / (yl[j+1] - yl[j]) - 1
        return (shape_functions(xi, eta)[0] @ u[elements[i * (len(yl) - 1) + j]])[0]

    return displacement, 2 * energy_1


def energy(theta, phi, displacement, branch, n):
    """Elastic energy of the disc around the end of the notch, with or without the branch."""
    a = BRANCH
    r_lines = np.r_[spaced(0, a / 2, a / n / 2), (a - spaced(0, a / 2, a / n))[::-1][1:],
                    spaced(a, RADIUS, a / n, largest=0.3)[1:]]
    fine = np.radians(1.5 * 16 / n)
    p_lines = np.r_[(phi - spaced(0, np.pi + phi, fine, largest=0.12))[::-1],
                    (phi + spaced(0, np.pi - phi, fine, largest=0.12))[1:]]
    polar, elements = eight_node_grid(r_lines, p_lines)
    r, p = polar.T
    sector = (polar[elements].mean(axis=1)[:, 1] > phi).astype(int)
    # curved element sides are kept: the mid-side nodes lie on the circles
    nodes = np.column_stack((A0 + r * np.cos(p), r * np.sin(p)))
    centre = r < TOL
    count = len(nodes)
    nodes = np.vstack((nodes, [[A0, 0.0], [A0, 0.0]]))
    for s in (0, 1):                                              # one centre node in each sector
        rows = np.flatnonzero(sector == s)
        part = elements[rows]
        part[centre[part]] = count + (s if branch else 0)
        elements[rows] = part
    if branch:
        face = np.flatnonzero((abs(p - phi) < TOL) & (r < a - TOL) & ~centre)
        copy = np.arange(len(nodes))
        copy[face] = len(nodes) + np.arange(len(face))
        nodes = np.vstack((nodes, nodes[face]))
        elements[sector == 1] = copy[elements[sector == 1]]
    edge = np.flatnonzero(r > RADIUS - TOL)
    values = np.array([displacement(A0 + r[k] * np.cos(p[k]), 0.0 if abs(abs(p[k]) - np.pi) < 1e-9 else
                                    r[k] * np.sin(p[k]), p[k] > 0) for k in edge])
    return solve_elastic(nodes, elements, theta, np.r_[3*edge, 3*edge + 1], values.T.ravel())[1]


def release_rate(theta, angles, plate, n=16):
    """G for an edge displacement of 1 mm at each angle, and the stiffness F/u of the plate."""
    displacement, k = notched_plate(theta, plate)
    return np.array([(energy(theta, np.radians(f), displacement, False, n)
                      - energy(theta, np.radians(f), displacement, True, n)) / BRANCH for f in angles]), k


def direction(angles, G, theta, beta):
    """Angle with the largest G/Gc. A parabola is used between the calculated angles."""
    fine = np.arange(angles[0], angles[-1] + 1e-9, 0.05)
    f = CubicSpline(angles, G)(fine) / np.sqrt(1 + beta * np.sin(np.radians(fine - theta))**2)
    return fine[np.argmax(f)], f.max()


if __name__ == "__main__":
    angles = np.arange(-20.0, 110.1, 5.0)
    for plate in PLATES:
        print(f"{plate} plate")
        rows = []
        for theta in (0.0, 30.0, 45.0, 60.0, 90.0):
            G, k = release_rate(theta, angles, plate)
            rows.append(G)
            line = f"  theta = {theta:2.0f}"
            for beta in (8.0, 3000.0):
                phi, g = direction(angles, G, theta, beta)
                u = np.sqrt(hta6376(0)["Gc"] / g)
                line += f"   beta = {beta:4.0f}: {phi:5.1f} deg, {1e3 * u:5.1f} um, {k * u:5.0f} N"
            if 0 < theta < 90:
                beta = np.arange(1.0, 200.0)
                near = [abs(direction(angles, G, theta, b)[0] - theta) < 2 for b in beta]
                line += f"   within 2 deg for beta > {beta[np.argmax(near)]:.0f}"
            print(line, flush=True)
        np.savetxt(f"data/crack_direction_{plate}.csv", np.column_stack((angles, np.array(rows).T)), delimiter=",",
                   fmt="%.6g", comments="", header="phi_deg,G_theta0,G_theta30,G_theta45,G_theta60,G_theta90 "
                   "(N/mm for an edge displacement of 1 mm)")
