"""Material matrices.

A material is a dictionary with the elastic and the fracture constants, for example

    m = {"type": "lamina", "E1": 135000.0, "E2": 9000.0, "G12": 5000.0, "nu12": 0.30,
         "split": "none", "Gc": 0.38, "l": 0.015, "beta": 8.0, "k": 1.0e-6}

type    "lamina"     unidirectional lamina, plane stress
        "section"    ply of a laminate seen through its thickness, plane strain
        "isotropic"  isotropic solid, plane strain
split   "none"       the whole elastic energy drives the crack
        "spectral"   only the tensile part, isotropic solid
        "orthogonal" only the tensile part, lamina
Gc      toughness along the fibres (N/mm)        l   length scale (mm)
beta    extra resistance across the fibres       k   stiffness left at d = 1

Strain  = [exx, eyy, gxy],  stress = [sxx, syy, sxy].  Units N, mm, MPa.
Equation, section and table numbers refer to the article (see README.md).
"""
import numpy as np

PENALTY_RATIO = 1.0e-4                      # tau in Eq. (12)


def T(M):
    """Transpose of the matrix of every element."""
    return M.transpose(0, 2, 1)


# ----------------------------------------------------------------------------
# Elastic stiffness D (3 x 3) for one fibre angle in degrees
# ----------------------------------------------------------------------------

def D_matrix(m, angle):
    if m["type"] == "lamina":
        return D_lamina(m, angle)
    if m["type"] == "section":
        return D_section(m, angle)
    return D_isotropic(m)


def D_lamina(m, angle):
    """Plane stress stiffness of the lamina, rotated to the x-y axes. Eq. (2) and (3)."""
    E1, E2, G12, nu12 = m["E1"], m["E2"], m["G12"], m["nu12"]
    nu21 = nu12 * E2 / E1
    den = 1.0 - nu12 * nu21

    # stiffness in the material axes 1-2
    D0 = np.array([[E1 / den,        nu21 * E1 / den, 0.0],
                   [nu21 * E1 / den, E2 / den,        0.0],
                   [0.0,             0.0,             G12]])

    # strain in the material axes = R * strain in the x-y axes
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    R = np.array([[c*c,    s*s,   c*s],
                  [s*s,    c*c,   -c*s],
                  [-2*c*s, 2*c*s, c*c - s*s]])
    return R.T @ D0 @ R


def D_section(m, angle):
    """Ply in a section of the laminate: x in the plane of the ply, y through the thickness."""
    E1, E2, G12, nu12, nu23 = m["E1"], m["E2"], m["G12"], m["nu12"], m["nu23"]
    G23 = E2 / (2 * (1 + nu23))

    # compliance in the ply axes, order 11, 22, 33, 23, 13, 12 (3 = thickness)
    C = np.zeros((6, 6))
    C[0, 0], C[1, 1], C[2, 2] = 1/E1, 1/E2, 1/E2
    C[0, 1] = C[1, 0] = C[0, 2] = C[2, 0] = -nu12 / E1
    C[1, 2] = C[2, 1] = -nu23 / E2
    C[3, 3], C[4, 4], C[5, 5] = 1/G23, 1/G12, 1/G12

    # strains in the ply axes from [exx, eyy, gxy] of the section
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    R = np.array([[c*c,    0, 0],
                  [s*s,    0, 0],
                  [0,      1, 0],
                  [0,      0, -s],
                  [0,      0, c],
                  [-2*c*s, 0, 0]])
    return R.T @ np.linalg.inv(C) @ R


def D_isotropic(m):
    """Plane strain stiffness from the Lame constants. Eq. (4)."""
    lam, mu = m["lam"], m["mu"]
    return np.array([[lam + 2*mu, lam,        0.0],
                     [lam,        lam + 2*mu, 0.0],
                     [0.0,        0.0,        mu]])


# ----------------------------------------------------------------------------
# Crack resistance and degradation
# ----------------------------------------------------------------------------

def A_matrix(m, angle):
    """Direction matrix of the crack energy, A = I + beta a a^T, a = fibre direction. Eq. (5)."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    if m["type"] == "section":
        s = 0.0                             # only the part of the fibre in the section counts
    a = np.array([c, s])
    return np.eye(2) + m["beta"] * np.outer(a, a)


def degradation(d, k):
    """g(d) = (1 - d)^2 + k with its first and second derivatives. Eq. (8)."""
    return (1 - d)**2 + k, -2 * (1 - d), 2.0


def penalty(d, d_old, m):
    """Penalty that keeps d >= d_old and 0 <= d <= 1, with its two derivatives. Eq. (12)."""
    kappa = m["Gc"] / (m["l"] * PENALTY_RATIO)
    healed = np.maximum(d_old - d, 0)
    below = np.maximum(-d, 0)
    above = np.maximum(d - 1, 0)
    P = 0.5 * kappa * (healed**2 + below**2 + above**2)
    p = kappa * (above - healed - below)
    hp = kappa * ((d < d_old).astype(float) + (d < 0) + (d > 1))
    return P, p, hp


# ----------------------------------------------------------------------------
# Tensile and compressive parts of the elastic energy
# ----------------------------------------------------------------------------

def split_energy(m, strain, D, S):
    """Energy, stress and stiffness of the tensile part (p) and of the compressive part (c).

    Only the tensile part is reduced by the crack. strain is 3 x 1 and D is 3 x 3 for each element.
    """
    stress = D @ strain
    psi = 0.5 * T(strain) @ stress                                     # Eq. (3)

    if m["split"] == "none":
        return psi, stress, D, 0.0, 0.0, 0.0

    if m["split"] == "spectral":                                       # Eq. (9)
        psi_p, stress_p, D_p = tensile_part(strain, m["lam"], m["mu"])

    if m["split"] == "orthogonal":                                     # Eq. (10)
        psi_p, stress_p, D_p = tensile_part(S @ strain, 0.0, 0.5)
        stress_p = T(S) @ stress_p
        D_p = T(S) @ D_p @ S

    return psi_p, stress_p, D_p, psi - psi_p, stress - stress_p, D - D_p


def S_matrix(D):
    """S strain = D^(1/2) strain, used in the orthogonal split. Eq. (10)."""
    to_tensor = np.diag([1.0, 1.0, np.sqrt(0.5)])                      # gxy -> sqrt(2) exy
    to_engineering = np.diag([1.0, 1.0, np.sqrt(2.0)])
    value, vector = np.linalg.eigh(to_engineering @ D @ to_engineering)
    root = vector @ np.diag(np.sqrt(value)) @ vector.T
    return to_engineering @ root @ to_tensor


def tensile_part(strain, lam, mu):
    """Tensile energy, stress and stiffness from the principal strains. Eq. (9) and (A4) to (A6)."""
    exx, eyy, exy = strain[:, 0:1], strain[:, 1:2], 0.5 * strain[:, 2:3]

    # principal strains e1 >= e2
    mean = 0.5 * (exx + eyy)
    half = 0.5 * (exx - eyy)
    radius = np.hypot(half, exy)
    e1, e2 = mean + radius, mean - radius

    # cosine and sine of twice the angle of the first principal direction
    equal = radius <= 1e-300
    cos2 = np.where(equal, 1.0, half / np.where(equal, 1.0, radius))
    sin2 = np.where(equal, 0.0, exy / np.where(equal, 1.0, radius))

    # vectors of Eq. (A4)
    n1 = 0.5 * np.concatenate((1 + cos2, 1 - cos2, sin2), axis=1)
    n2 = 0.5 * np.concatenate((1 - cos2, 1 + cos2, -sin2), axis=1)
    w = 0.5 * np.concatenate((-sin2, sin2, cos2), axis=1)
    one = np.array([[1.0], [1.0], [0.0]])

    # positive parts, and H = 1 where the value is positive
    tr_p, e1_p, e2_p = np.maximum(e1 + e2, 0), np.maximum(e1, 0), np.maximum(e2, 0)
    H, H1, H2 = (e1 + e2 > 0) * 1.0, (e1 > 0) * 1.0, (e2 > 0) * 1.0

    psi = 0.5 * lam * tr_p**2 + mu * (e1_p**2 + e2_p**2)
    stress = lam * tr_p * one + 2 * mu * (e1_p * n1 + e2_p * n2)       # Eq. (A5)

    # the last term of Eq. (A6) comes from the rotation of the principal directions
    gap = e1 - e2
    close = gap <= 1e-12 * np.maximum(abs(e1), abs(e2)) + 1e-300
    ratio = np.where(close, H1, (e1_p - e2_p) / np.where(close, 1.0, gap))
    D = (lam * H * (one @ one.T)
         + 2 * mu * (H1 * (n1 @ T(n1)) + H2 * (n2 @ T(n2)))
         + 4 * mu * ratio * (w @ T(w)))
    return psi, stress, D
