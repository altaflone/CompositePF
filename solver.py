"""Solution of one load step (Section 3.2 of the article).

The displacements and the phase field are solved together by Newton's method. When a crack is
about to run, Newton's method alone does not find the next stable state. The two fields are then
solved in turn a number of times, which lowers the energy, before Newton's method is tried again.
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu


def factorise(K):
    """LU factorisation of a symmetric sparse matrix. Returns a function that solves K x = r.

    The equations of u and d have very different sizes. They are first scaled with the diagonal of K,
    so that the diagonal becomes 1. This makes the factorisation faster and does not change x.
    """
    scale = diags(1 / np.sqrt(abs(K.diagonal())))
    lu = splu((scale @ K @ scale).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
              options={"SymmetricMode": True})
    return lambda r: scale @ lu.solve(scale @ r)


def solve(K, r):
    return factorise(K)(r)


def is_stable(K):
    """True if K is positive definite: all pivots are positive when they are taken from the diagonal."""
    try:
        lu = splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    except RuntimeError:
        return False
    return bool(np.array_equal(lu.perm_r, lu.perm_c) and (lu.U.diagonal() > 0).all())


def newton(model, q, d_old, free, max_iter=40):
    """Newton's method for u and d together, Eq. (21). Returns (converged, q, R, K, energy, iterations)."""
    for i in range(1, max_iter + 1):
        R, K, energy = model.assemble(q, d_old)
        size = np.linalg.norm(R[free])
        if i == 1:
            tolerance = max(1e-10, 1e-8 * max(size, 1.0))                  # Eq. (21)
        if size <= tolerance:
            return True, q, R, K, energy, i
        if not size < 1e6:
            break
        dq = solve(K[free][:, free], -R[free])
        if not np.isfinite(dq).all():
            break
        q = q.copy()
        q[free] += dq
    return False, q, R, K, energy, i


def solve_in_turn(model, q, d_old, free, max_cycles):
    """Solve u with d fixed, then d with u fixed, and repeat. Returns q, cycles and the last change of d."""
    q = q.copy()
    free_u, free_d = free[free % 3 != 2], free[free % 3 == 2]
    change = 1.0
    for cycle in range(1, max_cycles + 1):
        d_before = q[free_d].copy()
        accuracy = min(max(1e-2 * change, 1e-6), 1e-3)

        for part, dof in (("u", free_u), ("d", free_d)):
            for i in range(20):
                R, K, _ = model.assemble(q, d_old, part)
                dq = solve(K[dof][:, dof], -R[dof])
                q[dof] += dq
                if abs(dq).max() <= accuracy * abs(q[dof]).max():
                    break
                if part == "u" and model.material["split"] == "none":
                    break                                                  # linear, one solution is enough

        d_new = q[free_d]
        change = abs(d_new - d_before).max()
        if change < 1e-7 or cycle == max_cycles:
            break
        # enlarge the change of d by 1.6, within the limits d_old and 1
        q[free_d] = np.clip(d_before + 1.6 * (d_new - d_before),
                            np.minimum(d_new, d_old[free_d // 3]), np.maximum(d_new, 1.0))
    return q, cycle, change


def load_step(model, q, fixed, values, free, ratio=1.0, max_cycles=6000):
    """One load step from the accepted state q (Section 3.2). Returns q, R and the energies.

    fixed, values  prescribed unknowns and their new values
    ratio          new load divided by the previous load, used for the first estimate of u
    """
    d_old = q[2::3].copy()
    q = q.copy()
    q[0::3] *= ratio
    q[1::3] *= ratio
    q[fixed] = values

    cycles, block, change = 0, 8, 0.0
    while True:
        if change < 0.02:
            converged, q_new, R, K, energy, _ = newton(model, q, d_old, free)
            near = abs(q_new[2::3] - q[2::3]).max() < 0.2
            if converged and near and is_stable(K[free][:, free]):
                return q_new, R, energy
        if cycles >= max_cycles or 0 < change < 1e-7:
            R, _, energy = model.assemble(q, d_old, "none")
            return q, R, energy
        q, n, change = solve_in_turn(model, q, d_old, free, block)
        cycles += n
        block = min(int(1.5 * block), 60)
