"""Two models that are built from the model of assembly.py.

HalfPlate    right half of a plate that looks the same after half a turn (Section 6.2)
BondedPlies  a ply that can crack, bonded to an elastic ply (Section 7.2)
"""
import numpy as np
from scipy.sparse import bmat, csr_matrix


class HalfPlate:
    """On the cut x = 0:  u(0, -y) = -u(0, y)  and  d(0, -y) = d(0, y).

    The unknowns of the lower nodes on the cut are therefore replaced by those of the upper nodes:
    q_all = L q. The matrix L has one entry, 1 or -1, in every row.
    """

    def __init__(self, model, lower):
        """lower is True for the nodes below the notch. The two notch faces also end on the cut."""
        x, y = model.nodes[:, 0], model.nodes[:, 1]
        cut = np.flatnonzero(x < 1e-9)
        low, up = cut[lower[cut]], cut[~lower[cut]]
        low, up = low[np.argsort(-y[low])], up[np.argsort(y[up])]        # pairs (0, -y) and (0, y)

        column, sign = np.arange(model.n), np.ones(model.n)
        column[3*low], column[3*low + 1], column[3*low + 2] = 3*up, 3*up + 1, 3*up + 2
        sign[3*low], sign[3*low + 1] = -1, -1
        self.L = csr_matrix((sign, (np.arange(model.n), column)), shape=(model.n, model.n))
        self.L_d = self.L[2::3][:, 2::3]
        self.replaced = np.r_[3*low, 3*low + 1, 3*low + 2]
        self.model, self.material, self.elements, self.n = model, model.material, model.elements, model.n

    def nodal_values(self, q):
        return self.L @ q

    def assemble(self, q, d_old, part="all"):
        R, K, energy = self.model.assemble(self.L @ q, self.L_d @ d_old, part)
        if K is not None:
            K = (self.L.T @ K @ self.L).tocsr()
        return self.L.T @ R, K, energy


class BondedPlies:
    """Both plies have the same mesh and are joined by the stiffness k per unit area, Eq. (27).

    q contains the unknowns of the cracking ply (half thickness h), then those of the elastic ply
    (thickness b). The phase field of the elastic ply is not used. Forces are per unit of h.
    """

    def __init__(self, cracking, elastic, h, b, k):
        self.n1 = cracking.n
        self.n = 2 * cracking.n
        self.cracking, self.material, self.elements = cracking, cracking.material, cracking.elements

        # stiffness of the elastic ply
        zero = np.zeros(self.n1)
        K_elastic = elastic.assemble(zero, zero[2::3], "u")[1] * (b / h)

        # stiffness of the joint: integral of k Nu^T Nu, with u = Nu ue
        Ke = np.zeros((len(cracking.elements), 16, 16))
        for N, _, _, dvol in cracking.data:
            Nu = np.zeros((2, 16))
            Nu[0, 0::2] = N
            Nu[1, 1::2] = N
            Ke += dvol * (Nu.T @ Nu)
        K_joint = cracking.global_matrix(Ke, cracking.dof_u) * (k / h)

        self.K = bmat([[K_joint, -K_joint], [-K_joint, K_joint + K_elastic]], format="csr")

    def nodal_values(self, q):
        return q[:self.n1]

    def assemble(self, q, d_old, part="all"):
        R1, K1, energy = self.cracking.assemble(q[:self.n1], d_old[:self.n1 // 3], part)
        force = self.K @ q
        R = np.r_[R1, np.zeros(self.n1)]
        if part != "d":
            R += force
        energy = energy + [0.5 * q @ force, 0.0, 0.0]
        if K1 is None:
            return R, None, energy
        K = bmat([[K1, None], [None, csr_matrix((self.n1, self.n1))]], format="csr")
        if part != "d":
            K = (K + self.K).tocsr()
        return R, K, energy
