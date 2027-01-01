"""The specimens of the article: material constants, boundary conditions and list of cases.

Each boundary function receives the nodal coordinates and returns
    fixed   the unknowns with a prescribed value (3n for ux, 3n+1 for uy, 3n+2 for d of node n)
    v       the values of these unknowns when the applied displacement is 1 mm
"""
import numpy as np

from assembly import Model
from joined_models import BondedPlies, HalfPlate

TOL = 1e-9


def ux(nodes):
    return 3 * nodes


def uy(nodes):
    return 3 * nodes + 1


def d(nodes):
    return 3 * nodes + 2


def where(condition):
    """Numbers of the nodes that satisfy a condition."""
    return np.flatnonzero(condition)


# ----------------------------------------------------------------------------
# Materials (N, mm, MPa)
# ----------------------------------------------------------------------------

def isotropic(lam, mu, Gc, l):
    return {"type": "isotropic", "lam": lam, "mu": mu, "split": "spectral",
            "Gc": Gc, "l": l, "beta": 0.0, "k": 1.0e-7}


def lamina(beta=8.0, l=0.015, split="none"):
    """Carbon fibre lamina of Table 4."""
    return {"type": "lamina", "E1": 135000.0, "E2": 9000.0, "G12": 5000.0, "nu12": 0.30, "split": split,
            "Gc": 0.38, "l": l, "beta": beta, "k": 1.0e-6}


def section_ply(beta):
    """The same lamina as a ply in a section of the laminate."""
    return {"type": "section", "E1": 135000.0, "E2": 9000.0, "G12": 5000.0, "nu12": 0.30, "nu23": 0.40,
            "split": "orthogonal", "Gc": 0.38, "l": 0.015, "beta": beta, "k": 1.0e-6}


def hta6376(beta):
    """Lamina of the centre-notched plates (25 mm x 48 mm)."""
    return {"type": "lamina", "E1": 139000.0, "E2": 10000.0, "G12": 5200.0, "nu12": 0.30, "split": "none",
            "Gc": 0.262, "l": 0.05, "beta": beta, "k": 1.0e-6}


def glass_epoxy():
    """90 degree ply of the glass fibre laminates."""
    return {"type": "lamina", "E1": 42000.0, "E2": 14000.0, "G12": 5830.0, "nu12": 0.278, "split": "orthogonal",
            "Gc": 0.24, "l": 0.0075, "beta": 0.0, "k": 1.0e-6}


# ----------------------------------------------------------------------------
# Boundary conditions
# ----------------------------------------------------------------------------

def plate_tension(x, y):
    """Lower edge fixed. Upper edge moved upwards and free to move sideways."""
    lower, upper = where(y < TOL), where(y > 1 - TOL)
    v = np.zeros(3 * len(x))
    v[uy(upper)] = 1.0
    return np.r_[ux(lower), uy(lower), uy(upper)], v


def plate_shear(x, y):
    """Lower edge fixed. Upper edge moved to the right. No vertical displacement on all four edges."""
    lower, upper = where(y < TOL), where(y > 1 - TOL)
    sides = where((x < TOL) | (x > 1 - TOL))
    v = np.zeros(3 * len(x))
    v[ux(upper)] = 1.0
    return np.unique(np.r_[ux(lower), uy(lower), ux(upper), uy(upper), uy(sides)]), v


def clamped_tension(x, y):
    """Lower and upper edges clamped with d = 0. Upper edge moved upwards."""
    upper = where(y > y.max() - TOL)
    edges = where((y < y.min() + TOL) | (y > y.max() - TOL))
    v = np.zeros(3 * len(x))
    v[uy(upper)] = 1.0
    return np.r_[ux(edges), uy(edges), d(edges)], v


def clamped_shear(x, y):
    """Lower and upper edges clamped with d = 0. Upper edge moved to the right."""
    fixed, _ = clamped_tension(x, y)
    upper = where(y > y.max() - TOL)
    v = np.zeros(3 * len(x))
    v[ux(upper)] = 1.0
    return fixed, v


def beam(x, y):
    """Beam 8 x 2 on two bearings of length 0.1, pressed down over a length of 0.2 at midspan."""
    left, right = where((y < TOL) & (x < 0.1 + TOL)), where((y < TOL) & (x > 7.9 - TOL))
    load = where((y > 2 - TOL) & (abs(x - 4) < 0.1 + 1e-6))
    corner = left[np.argmin(x[left])]                                     # holds the beam sideways
    v = np.zeros(3 * len(x))
    v[uy(load)] = -1.0
    return np.unique(np.r_[ux(corner), uy(left), uy(right), uy(load)]), v


def composite_beam(x, y):
    """The same beam with d = 0 near the bearings and near the load."""
    fixed, v = beam(x, y)
    near = where((np.hypot(x - 0.05, y) < 0.25) | (np.hypot(x - 7.95, y) < 0.25) | (np.hypot(x - 4, y - 2) < 0.13))
    return np.unique(np.r_[fixed, d(near)]), v


def beam_with_holes(x, y):
    """Beam 20 x 8 supported at two nodes. d = 0 near the supports and the load."""
    left, right = np.argmin(np.hypot(x - 1, y)), np.argmin(np.hypot(x - 19, y))
    load = where((abs(y - 8) < 1e-7) & (abs(x - 10) < 0.1 + 1e-7))
    near = where((np.hypot(x - 1, y) < 0.3) | (np.hypot(x - 19, y) < 0.3) | (np.hypot(x - 10, y - 8) < 0.3))
    v = np.zeros(3 * len(x))
    v[uy(load)] = -1.0
    return np.unique(np.r_[ux(left), uy(left), uy(right), uy(load), d(near)]), v


def laminate_section(x, y):
    """Section of a laminate. Both ends are pulled apart without rotation, with d = 0 on them."""
    left, right = where(x < -2 + TOL), where(x > 2 - TOL)
    corner = left[np.argmin(y[left])]
    v = np.zeros(3 * len(x))
    v[ux(right)] = 1.0
    return np.unique(np.r_[ux(left), ux(right), uy(corner), d(left), d(right)]), v


def half_plate(model, data):
    """Right half of the centre-notched plate. The clamped edges, with d = 0, move apart by 1 mm."""
    half = HalfPlate(model, data["lower"])
    y = model.nodes[:, 1]
    upper, lower = where(y > 24 - TOL), where(y < -24 + TOL)
    edges = np.r_[upper, lower]
    v = np.zeros(half.n)
    v[uy(upper)], v[uy(lower)] = 0.5, -0.5
    v[half.replaced] = 0.0
    fixed = np.unique(np.r_[ux(edges), uy(edges), d(edges), half.replaced])
    return half, fixed, v


def laminate_plane(model, data):
    """[0/90/0] laminate seen from above. The crack grows along x = 0 from the free edge y = 0.

    The load is the strain of the laminate. The flaw at the edge is 0.15 mm long with d = 1.
    Damage is possible up to a distance of 6.5 l from the crack line.
    """
    b, h = 0.5, float(data["thickness"]) / 2
    x, y = model.nodes[:, 0], model.nodes[:, 1]
    zero_ply = Model(model.nodes, model.elements, 0.0, {**glass_epoxy(), "split": "none", "k": 0.0})
    plies = BondedPlies(model, zero_ply, h, b, float(data["joint"]))

    line, end, far = where(x < TOL), where(x > x.max() - TOL), where(y > y.max() - TOL)
    flaw, ahead = line[y[line] < 0.15 + TOL], line[y[line] > 0.15 - TOL]
    undamaged = where(x > 6.5 * 0.0075 + TOL)
    second = 3 * len(x)                                                   # first unknown of the 0 degree ply
    everywhere = np.arange(len(x))
    fixed = np.unique(np.r_[
        ux(ahead), d(flaw), ux(end), d(end), uy(far), d(undamaged),       # 90 degree ply
        second + np.r_[ux(line), ux(end), uy(far), d(everywhere)]])       # 0 degree plies
    v = np.zeros(plies.n)
    v[ux(end)] = v[second + ux(end)] = x.max()
    return plies, fixed, v


# ----------------------------------------------------------------------------
# List of cases:  name: (section of the article, description, material, boundary conditions)
# ----------------------------------------------------------------------------

CASES = {
    "plate_tension_015": ("5.1", "Isotropic plate, tension, l = 0.015", isotropic(121150.0, 80770.0, 2.7, 0.015), plate_tension),
    "plate_tension_0075": ("5.1", "Isotropic plate, tension, l = 0.0075", isotropic(121150.0, 80770.0, 2.7, 0.0075), plate_tension),
    "plate_shear_015": ("5.2", "Isotropic plate, shear, l = 0.015", isotropic(121150.0, 80770.0, 2.7, 0.015), plate_shear),
    "beam_060": ("5.3", "Isotropic beam, l = 0.06", isotropic(12000.0, 8000.0, 0.5, 0.06), beam),
    "beam_030": ("5.3", "Isotropic beam, l = 0.03", isotropic(12000.0, 8000.0, 0.5, 0.03), beam),
    "beam_holes_growth": ("5.4", "Beam with three holes, prescribed crack growth", isotropic(12000.0, 8000.0, 1.0, 0.025), beam_with_holes),

    "lamina_00": ("6.1", "Notched lamina, 0 deg", lamina(), clamped_tension),
    "lamina_15": ("6.1", "Notched lamina, 15 deg", lamina(), clamped_tension),
    "lamina_30": ("6.1", "Notched lamina, 30 deg", lamina(), clamped_tension),
    "lamina_45": ("6.1", "Notched lamina, 45 deg", lamina(), clamped_tension),
    "lamina_30_beta0": ("6.1", "Notched lamina, 30 deg, beta = 0", lamina(beta=0.0), clamped_tension),
    "lamina_30_beta2": ("6.1", "Notched lamina, 30 deg, beta = 2", lamina(beta=2.0), clamped_tension),
    "lamina_30_beta30": ("6.1", "Notched lamina, 30 deg, beta = 30", lamina(beta=30.0), clamped_tension),

    "notched_00_beta3000": ("6.2", "Centre-notched lamina, 0 deg, beta = 3000", hta6376(3000.0), half_plate),
    "notched_30_beta3000": ("6.2", "Centre-notched lamina, 30 deg, beta = 3000", hta6376(3000.0), half_plate),
    "notched_45_beta3000": ("6.2", "Centre-notched lamina, 45 deg, beta = 3000", hta6376(3000.0), half_plate),
    "notched_60_beta3000": ("6.2", "Centre-notched lamina, 60 deg, beta = 3000", hta6376(3000.0), half_plate),
    "notched_90_beta3000": ("6.2", "Centre-notched lamina, 90 deg, beta = 3000", hta6376(3000.0), half_plate),
    "notched_00_beta8": ("6.2", "Centre-notched lamina, 0 deg, beta = 8", hta6376(8.0), half_plate),
    "notched_30_beta8": ("6.2", "Centre-notched lamina, 30 deg, beta = 8", hta6376(8.0), half_plate),
    "notched_45_beta8": ("6.2", "Centre-notched lamina, 45 deg, beta = 8", hta6376(8.0), half_plate),
    "notched_60_beta8": ("6.2", "Centre-notched lamina, 60 deg, beta = 8", hta6376(8.0), half_plate),
    "notched_90_beta8": ("6.2", "Centre-notched lamina, 90 deg, beta = 8", hta6376(8.0), half_plate),

    "bonded": ("6.3", "Bonded plate, +30/-30 deg", lamina(), clamped_tension),
    "bonded_growth": ("6.3", "Bonded plate, prescribed crack growth", lamina(), clamped_tension),

    "layup_sym_beta0": ("7.1", "Laminate [0/90/90/0], beta = 0", section_ply(0.0), laminate_section),
    "layup_sym_beta8": ("7.1", "Laminate [0/90/90/0], beta = 8", section_ply(8.0), laminate_section),
    "layup_sym_beta30": ("7.1", "Laminate [0/90/90/0], beta = 30", section_ply(30.0), laminate_section),
    "layup_anti_beta0": ("7.1", "Laminate [0/90/0/90], beta = 0", section_ply(0.0), laminate_section),
    "layup_anti_beta8": ("7.1", "Laminate [0/90/0/90], beta = 8", section_ply(8.0), laminate_section),
    "layup_anti_beta30": ("7.1", "Laminate [0/90/0/90], beta = 30", section_ply(30.0), laminate_section),
    "layup_sym_growth": ("7.1", "Laminate [0/90/90/0], prescribed crack growth", section_ply(8.0), laminate_section),
    "layup_anti_growth": ("7.1", "Laminate [0/90/0/90], prescribed crack growth", section_ply(8.0), laminate_section),

    "ply_012": ("7.2", "[0/90/0] laminate, 90 deg ply 0.12 mm thick", glass_epoxy(), laminate_plane),
    "ply_015": ("7.2", "[0/90/0] laminate, 90 deg ply 0.15 mm thick", glass_epoxy(), laminate_plane),
    "ply_025": ("7.2", "[0/90/0] laminate, 90 deg ply 0.25 mm thick", glass_epoxy(), laminate_plane),
    "ply_045": ("7.2", "[0/90/0] laminate, 90 deg ply 0.45 mm thick", glass_epoxy(), laminate_plane),
    "ply_060": ("7.2", "[0/90/0] laminate, 90 deg ply 0.6 mm thick", glass_epoxy(), laminate_plane),
    "ply_120": ("7.2", "[0/90/0] laminate, 90 deg ply 1.2 mm thick", glass_epoxy(), laminate_plane),
    "ply_200": ("7.2", "[0/90/0] laminate, 90 deg ply 2 mm thick", glass_epoxy(), laminate_plane),
    "ply_400": ("7.2", "[0/90/0] laminate, 90 deg ply 4 mm thick", glass_epoxy(), laminate_plane),

    "lamina_shear_00": ("6.4", "Lamina in shear, 0 deg", lamina(split="orthogonal"), clamped_shear),
    "lamina_shear_m45": ("6.4", "Lamina in shear, -45 deg", lamina(split="orthogonal"), clamped_shear),
    "lamina_shear_p45": ("6.4", "Lamina in shear, +45 deg", lamina(split="orthogonal"), clamped_shear),

    "beam_mid_90": ("6.5", "Composite beam, notch at midspan, 90 deg", lamina(l=0.03, split="orthogonal"), composite_beam),
    "beam_mid_45": ("6.5", "Composite beam, notch at midspan, 45 deg", lamina(l=0.03, split="orthogonal"), composite_beam),
    "beam_mid_00": ("6.5", "Composite beam, notch at midspan, 0 deg", lamina(l=0.03, split="orthogonal"), composite_beam),
    "beam_off_90": ("6.5", "Composite beam, notch at x = 2.8, 90 deg", lamina(l=0.03, split="orthogonal"), composite_beam),
    "beam_off_45": ("6.5", "Composite beam, notch at x = 2.8, 45 deg", lamina(l=0.03, split="orthogonal"), composite_beam),

    "hole_00": ("6.6", "Lamina with a hole, 0 deg", lamina(split="orthogonal"), clamped_tension),
    "hole_30": ("6.6", "Lamina with a hole, 30 deg", lamina(split="orthogonal"), clamped_tension),
    "hole_30_beta30": ("6.6", "Lamina with a hole, 30 deg, beta = 30", lamina(beta=30.0, split="orthogonal"), clamped_tension),
}


def build(name, data):
    """Model, fixed and free unknowns, unit load v, and the factor that turns R v into the plotted force."""
    _, _, material, boundary = CASES[name]
    model = Model(data["nodes"], data["elements"].astype(int), data["angles"], material)
    x, y = model.nodes[:, 0], model.nodes[:, 1]
    factor = 1.0
    if boundary is half_plate:
        model, fixed, v = half_plate(model, data)
        factor = 2.0                                      # the other half carries the same force
    elif boundary is laminate_plane:
        h, b = float(data["thickness"]) / 2, 0.5
        model, fixed, v = laminate_plane(model, data)
        factor = h / (x.max() * y.max() * (h + b))        # mean stress of the laminate
    else:
        fixed, v = boundary(x, y)
    free = np.setdiff1d(np.arange(model.n), fixed)
    return model, fixed, free, v, factor
