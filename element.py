"""Eight-node plane element with three unknowns per node: ux, uy and the phase field d.

Node numbers          7---6---5        eta
                      |       |         |
                      8       4         +-- xi
                      |       |
                      1---2---3

All elements are treated together. An array such as Bu has the size (number of elements, 3, 16),
and the operator @ multiplies the matrices of each element. Every line can therefore be read as
the formula for one element.
"""
import numpy as np

from material import T, degradation, penalty, split_energy


def shape_functions(xi, eta):
    """N (1 x 8) and its derivatives with respect to xi and eta, dN (2 x 8). Eq. (A1)."""
    N = np.zeros((1, 8))
    N[0, 0] = 0.25 * (1 - xi) * (1 - eta) * (-xi - eta - 1)
    N[0, 1] = 0.50 * (1 - xi*xi) * (1 - eta)
    N[0, 2] = 0.25 * (1 + xi) * (1 - eta) * (xi - eta - 1)
    N[0, 3] = 0.50 * (1 + xi) * (1 - eta*eta)
    N[0, 4] = 0.25 * (1 + xi) * (1 + eta) * (xi + eta - 1)
    N[0, 5] = 0.50 * (1 - xi*xi) * (1 + eta)
    N[0, 6] = 0.25 * (1 - xi) * (1 + eta) * (-xi + eta - 1)
    N[0, 7] = 0.50 * (1 - xi) * (1 - eta*eta)

    dN = np.zeros((2, 8))
    dN[0, 0] = 0.25 * (1 - eta) * (2*xi + eta)           # derivatives with respect to xi
    dN[0, 1] = -xi * (1 - eta)
    dN[0, 2] = 0.25 * (1 - eta) * (2*xi - eta)
    dN[0, 3] = 0.50 * (1 - eta*eta)
    dN[0, 4] = 0.25 * (1 + eta) * (2*xi + eta)
    dN[0, 5] = -xi * (1 + eta)
    dN[0, 6] = 0.25 * (1 + eta) * (2*xi - eta)
    dN[0, 7] = -0.50 * (1 - eta*eta)

    dN[1, 0] = 0.25 * (1 - xi) * (xi + 2*eta)            # derivatives with respect to eta
    dN[1, 1] = -0.50 * (1 - xi*xi)
    dN[1, 2] = 0.25 * (1 + xi) * (-xi + 2*eta)
    dN[1, 3] = -eta * (1 + xi)
    dN[1, 4] = 0.25 * (1 + xi) * (xi + 2*eta)
    dN[1, 5] = 0.50 * (1 - xi*xi)
    dN[1, 6] = 0.25 * (1 - xi) * (-xi + 2*eta)
    dN[1, 7] = -eta * (1 - xi)
    return N, dN


def gauss_points():
    """The 3 x 3 Gauss points (xi, eta, weight). Section 3.1."""
    x = [-np.sqrt(3/5), 0.0, np.sqrt(3/5)]
    w = [5/9, 8/9, 5/9]
    points = []
    for j in range(3):
        for i in range(3):
            points.append((x[i], x[j], w[i] * w[j]))
    return points


def B_matrices(X, xi, eta):
    """N, Bu (3 x 16), Bd (2 x 8) and det J at one point. X (8 x 2) holds the nodal coordinates."""
    N, dN = shape_functions(xi, eta)
    J = dN @ X                                            # Eq. (A2)
    det_J = np.linalg.det(J)
    if det_J.min() <= 0:
        raise ValueError("An element has a Jacobian that is not positive.")
    dNdx = np.linalg.inv(J) @ dN                          # derivatives with respect to x and y

    Bu = np.zeros((len(X), 3, 16))                        # strain = Bu ue, Eq. (A3)
    Bu[:, 0, 0::2] = dNdx[:, 0]                           # exx
    Bu[:, 1, 1::2] = dNdx[:, 1]                           # eyy
    Bu[:, 2, 0::2] = dNdx[:, 1]                           # gxy
    Bu[:, 2, 1::2] = dNdx[:, 0]
    Bd = dNdx                                             # grad d = Bd de
    return N, Bu, Bd, det_J


def gauss_data(X):
    """N, Bu, Bd and the volume of each of the nine Gauss points. The mesh does not move, so once is enough."""
    data = []
    for xi, eta, weight in gauss_points():
        N, Bu, Bd, det_J = B_matrices(X, xi, eta)
        dvol = (weight * det_J)[:, None, None]            # thickness 1 mm
        data.append((N, Bu, Bd, dvol))
    return data


def element_matrices(data, m, D, A, S, ue, de, de_old, part="all"):
    """Internal force vectors, tangent matrices and energies of the elements.

    ue (16 x 1)  nodal displacements          de (8 x 1)  nodal phase field
    de_old       phase field of the previous load step
    part         "all": all matrices, "u": Kuu only, "d": Kdd only, "none": forces only
    """
    n = len(ue)
    Gc, l = m["Gc"], m["l"]
    ru, rd = np.zeros((n, 16, 1)), np.zeros((n, 8, 1))
    Kuu, Kud, Kdd = np.zeros((n, 16, 16)), np.zeros((n, 16, 8)), np.zeros((n, 8, 8))
    E_elastic = E_crack = E_penalty = 0.0

    for N, Bu, Bd, dvol in data:

        # strain, phase field and its gradient at the Gauss point
        strain = Bu @ ue
        d = N @ de
        d_old = N @ de_old
        grad_d = Bd @ de

        # stress of the uncracked material, split into tension (p) and compression (c)
        psi_p, stress_p, D_p, psi_c, stress_c, D_c = split_energy(m, strain, D, S)

        # reduction of the tensile stress by the crack, and penalty
        g, dg, ddg = degradation(d, m["k"])
        P, p, hp = penalty(d, d_old, m)
        stress = g * stress_p + stress_c

        # internal forces, Eq. (16) and (17)
        ru += dvol * (T(Bu) @ stress)
        rd += dvol * ((dg * psi_p + Gc / l * d + p) * N.T + Gc * l * (T(Bd) @ A @ grad_d))

        # energies
        E_elastic += np.sum(dvol * (g * psi_p + psi_c))
        E_crack += np.sum(dvol * 0.5 * Gc * (d * d / l + l * (T(grad_d) @ A @ grad_d)))
        E_penalty += np.sum(dvol * P)

        # tangent matrices, Eq. (18) to (20)
        if part in ("all", "u"):
            Kuu += dvol * (T(Bu) @ (g * D_p + D_c) @ Bu)
        if part == "all":
            Kud += dvol * dg * (T(Bu) @ stress_p @ N)
        if part in ("all", "d"):
            Kdd += dvol * ((ddg * psi_p + Gc / l + hp) * (N.T @ N) + Gc * l * (T(Bd) @ A @ Bd))

    return ru, rd, Kuu, Kud, Kdd, np.array([E_elastic, E_crack, E_penalty])
