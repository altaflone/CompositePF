"""Checks of the program. Run  python verify.py  (a few minutes).

Part 1 checks the element on a small distorted mesh:
    the residual R is the derivative of the energy, the tangent K is the derivative of R,
    K is symmetric, the two parts of the split energy add up, and a straight crack has the
    energy Gc along the fibres and Gc sqrt(1 + beta) across them.
Part 2 calculates the first load steps of four specimens and compares them with the stored results.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path

import numpy as np

from assembly import Model
from crack_growth import CrackGrowth
from element import element_matrices, shape_functions
from material import split_energy
from solver import load_step, solve
from specimens import build, isotropic, lamina, section_ply

all_passed = True


def report(text, error, limit):
    global all_passed
    passed = error < limit
    all_passed = all_passed and passed
    print(f"  {text:60s} {error:9.1e}   {'passed' if passed else 'FAILED'}")


def distorted_mesh(n=5):
    """n x n elements on the unit square with displaced nodes."""
    s = np.linspace(0, 1, 2*n + 1)
    number, nodes = {}, []
    for j in range(2*n + 1):
        for i in range(2*n + 1):
            if i % 2 == 1 and j % 2 == 1:
                continue                                  # the element has no centre node
            number[i, j] = len(nodes)
            nodes.append((s[i] + 0.02 * np.sin(5*s[j]) * s[i] * (1 - s[i]),
                          s[j] + 0.02 * np.sin(4*s[i]) * s[j] * (1 - s[j])))
    position = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    elements = [[number[2*i + a, 2*j + b] for a, b in position] for j in range(n) for i in range(n)]
    return np.array(nodes), np.array(elements)


def check_shape_functions():
    print("Shape functions")
    xi, eta, h = 0.3, -0.45, 1e-6
    N, dN = shape_functions(xi, eta)
    numerical = np.vstack((shape_functions(xi + h, eta)[0] - shape_functions(xi - h, eta)[0],
                           shape_functions(xi, eta + h)[0] - shape_functions(xi, eta - h)[0])) / (2*h)
    report("sum of the shape functions is 1", abs(N.sum() - 1), 1e-14)
    report("derivatives, against differences", abs(dN - numerical).max(), 1e-8)


def check_element(text, material, angles):
    print(text)
    rng = np.random.default_rng(1)
    nodes, elements = distorted_mesh()
    model = Model(nodes, elements, angles, material)
    q = 1e-3 * rng.standard_normal(model.n)               # random displacements and phase field
    q[2::3] = rng.uniform(-0.05, 1.05, len(nodes))
    d_old = rng.uniform(0, 1, len(nodes))
    z = rng.standard_normal(model.n)                      # random direction
    z[0::3] *= 1e-3
    z[1::3] *= 1e-3

    R, K, _ = model.assemble(q, d_old)
    error_R, error_K = [], []
    for h in 10.0 ** -np.arange(3, 9):
        R1, _, E1 = model.assemble(q + h*z, d_old, "none")
        R2, _, E2 = model.assemble(q - h*z, d_old, "none")
        error_R.append(abs((E1.sum() - E2.sum()) / (2*h) / (R @ z) - 1))
        error_K.append(np.linalg.norm((R1 - R2) / (2*h) - K @ z) / np.linalg.norm(K @ z))
    report("R is the derivative of the energy", min(error_R), 1e-6)
    report("K is the derivative of R", min(error_K), 1e-6)
    report("K is symmetric", abs(K - K.T).max() / abs(K).max(), 1e-12)

    strain = rng.standard_normal((len(elements), 3, 1))
    parts = split_energy(material, strain, model.D, model.S)
    whole = 0.5 * strain.transpose(0, 2, 1) @ model.D @ strain
    report("tensile and compressive energy add up", abs((parts[0] + parts[3]) / whole - 1).max(), 1e-12)


def check_one_element():
    """The same routine used for one element and for all elements together."""
    print("One element alone and all elements together")
    nodes, elements = distorted_mesh()
    m = lamina(split="orthogonal")
    model = Model(nodes, elements, 30.0, m)
    rng = np.random.default_rng(2)
    ue, de = 1e-3 * rng.standard_normal((25, 16, 1)), rng.uniform(0, 1, (25, 8, 1))
    together = element_matrices(model.data, m, model.D, model.A, model.S, ue, de, 0 * de)
    e = 7
    one = slice(e, e + 1)
    data = [(N, Bu[one], Bd[one], dvol[one]) for N, Bu, Bd, dvol in model.data]
    alone = element_matrices(data, m, model.D[one], model.A[one], model.S[one], ue[one], de[one], 0 * de[one])
    error = max(abs(a[0] - t[e]).max() / abs(t[e]).max() for a, t in zip(alone[:5], together[:5]))
    report("largest difference of ru, rd, Kuu, Kud, Kdd", error, 1e-13)


def check_straight_crack(angle, factor):
    """Energy of a straight crack in a long strip. The exact value is Gc times factor."""
    l, n = 0.1, 60
    material = lamina(beta=8.0, l=l)
    s = np.linspace(0, 12 * l * factor, 2*n + 1)          # distance from the crack
    width = 0.1
    nodes = np.vstack((np.column_stack((0*s, s)), np.column_stack((0*s[::2] + width/2, s[::2])),
                       np.column_stack((0*s + width, s))))
    left, middle, right = 0, 2*n + 1, 3*n + 2
    elements = np.array([[left + 2*i, middle + i, right + 2*i, right + 2*i + 1, right + 2*i + 2,
                          middle + i + 1, left + 2*i + 2, left + 2*i + 1] for i in range(n)])
    model = Model(nodes, elements, angle, material)
    crack, rest = 3*np.flatnonzero(nodes[:, 1] == 0) + 2, 3*np.flatnonzero(nodes[:, 1] > 0) + 2
    q = np.zeros(model.n)
    q[2::3] = np.exp(-nodes[:, 1] / (l * factor))         # start from the exact profile, Eq. (6)
    K = model.assemble(q, 0 * nodes[:, 0], "d")[1]
    q[rest] = solve(K[rest][:, rest], -(K[rest][:, crack] @ np.ones(len(crack))))
    energy = 2 * model.assemble(q, 0 * nodes[:, 0], "none")[2][1] / width
    report(f"energy of a crack at {angle:g} deg to the fibres", abs(energy / (factor * 0.38) - 1), 1e-4)


def check_first_steps(name, steps):
    data = np.load(Path(__file__).resolve().parent / "data" / f"{name}.npz")
    model, fixed, free, v, factor = build(name, data)
    q, error = np.zeros(model.n), 0.0
    growth = None
    if "energy" in data:
        growth, q = CrackGrowth(model, free, v), data["start"].astype(float)
    for i in range(steps):
        u = data["displacement"][i]
        if growth is None:
            ratio = u / data["displacement"][i - 1] if i > 0 else 1.0
            q, R, _ = load_step(model, q, fixed, u * v[fixed], free, ratio)
        else:
            q, R, _ = growth.step(q, data["energy"][i] - growth.crack_energy(q)[0])
        error = max(error, abs(factor * (R @ v) / data["reaction"][i] - 1))
    report(f"{name}, force in the first {steps} steps", error, 1e-4)


if __name__ == "__main__":
    print("PART 1: element")
    check_shape_functions()
    angles = np.random.default_rng(0).uniform(-90, 90, 25)
    check_element("Lamina, whole energy", lamina(l=0.1), angles)
    check_element("Lamina, orthogonal split", lamina(l=0.1, split="orthogonal"), angles)
    check_element("Section of a laminate, orthogonal split", {**section_ply(8.0), "l": 0.1}, angles)
    check_element("Isotropic, spectral split", isotropic(121150.0, 80770.0, 2.7, 0.1), 0.0)
    check_one_element()
    print("Straight crack")
    check_straight_crack(0.0, 1.0)
    check_straight_crack(90.0, 3.0)

    print("\nPART 2: first load steps against the stored results")
    for name in ("plate_tension_015", "lamina_30", "bonded_growth", "notched_90_beta3000"):
        check_first_steps(name, 2)

    print("\nAll checks passed." if all_passed else "\nAt least one check FAILED.")
