"""Assembly of the element matrices into the global system.

The vector of unknowns q contains [ux, uy, d] of node 1, then of node 2, and so on:
    q[0::3] = ux,   q[1::3] = uy,   q[2::3] = d
"""
import numpy as np
from scipy.sparse import coo_matrix

from element import element_matrices, gauss_data
from material import A_matrix, D_matrix, S_matrix


class Model:
    """Mesh and material of one specimen.

    nodes     coordinates (number of nodes, 2)
    elements  node numbers (number of elements, 8), counted from 0
    angles    fibre angle of every element in degrees
    """

    def __init__(self, nodes, elements, angles, material):
        self.nodes, self.elements, self.material = nodes, elements, material
        self.angles = np.broadcast_to(np.asarray(angles, float), (len(elements),))
        self.n = 3 * len(nodes)                           # number of unknowns

        # material matrices, one per element
        different, number = np.unique(self.angles, return_inverse=True)
        self.D = np.array([D_matrix(material, angle) for angle in different])[number]
        self.A = np.array([A_matrix(material, angle) for angle in different])[number]
        self.S = None
        if material["split"] == "orthogonal":
            self.S = np.array([S_matrix(D_matrix(material, angle)) for angle in different])[number]

        # B matrices at the Gauss points
        self.data = gauss_data(nodes[elements])

        # global numbers of the 16 displacements and of the 8 phase-field values of each element
        self.dof_u = np.zeros((len(elements), 16), int)
        self.dof_u[:, 0::2] = 3 * elements
        self.dof_u[:, 1::2] = 3 * elements + 1
        self.dof_d = 3 * elements + 2

    def assemble(self, q, d_old, part="all"):
        """Global residual R, tangent K and the energies [elastic, crack, penalty]."""
        ue = q[self.dof_u][:, :, None]
        de = q[self.dof_d][:, :, None]
        de_old = d_old[self.elements][:, :, None]
        ru, rd, Kuu, Kud, Kdd, energy = element_matrices(
            self.data, self.material, self.D, self.A, self.S, ue, de, de_old, part)

        R = np.zeros(self.n)
        np.add.at(R, self.dof_u, ru[:, :, 0])
        np.add.at(R, self.dof_d, rd[:, :, 0])

        if part == "none":
            return R, None, energy
        if part == "u":
            return R, self.global_matrix(Kuu, self.dof_u), energy
        if part == "d":
            return R, self.global_matrix(Kdd, self.dof_d), energy

        # element matrix 24 x 24 = [Kuu Kud; Kdu Kdd]
        Ke = np.zeros((len(self.elements), 24, 24))
        Ke[:, :16, :16] = Kuu
        Ke[:, :16, 16:] = Kud
        Ke[:, 16:, :16] = Kud.transpose(0, 2, 1)
        Ke[:, 16:, 16:] = Kdd
        return R, self.global_matrix(Ke, np.hstack((self.dof_u, self.dof_d))), energy

    def global_matrix(self, Ke, dof):
        """Add the element matrices into a sparse matrix. Entries with the same position are summed."""
        size = dof.shape[1]
        row = np.repeat(dof, size, axis=1).ravel()
        column = np.tile(dof, (1, size)).ravel()
        return coo_matrix((Ke.ravel(), (row, column)), shape=(self.n, self.n)).tocsr()
