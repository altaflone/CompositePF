"""Load steps in which the growth of the crack is prescribed (Section 3.3 of the article).

In each step the crack energy is increased by a given amount, and the size of the load is an
unknown. The load can become smaller while the crack grows, which is not possible when the
displacement is prescribed.
"""
import numpy as np

from solver import factorise, solve


class CrackGrowth:

    def __init__(self, model, free, v):
        """v contains the prescribed displacements for a load of 1."""
        self.model, self.free, self.v = model, free, v
        self.free_u, self.free_d = free[free % 3 != 2], free[free % 3 == 2]
        # The crack energy is d^T Kc d / 2, Eq. (22). Kc is Kdd without displacements and penalty.
        q = np.zeros(model.n)
        q[2::3] = 0.5
        self.Kc = model.assemble(q, np.zeros(model.n // 3), "d")[1]

    def crack_energy(self, q):
        """Crack energy and its derivative with respect to the unknowns."""
        d = np.zeros(self.model.n)
        d[2::3] = q[2::3]
        derivative = self.Kc @ d
        return 0.5 * d @ derivative, derivative

    def solve_in_turn(self, q, d_old, target, cycles, factor=1.4):
        """Solve u and d in turn. The load is changed with d so that the crack energy reaches the target."""
        model, free_u, free_d = self.model, self.free_u, self.free_d
        for cycle in range(cycles):
            for i in range(6):                                             # displacements
                R, K, _ = model.assemble(q, d_old, "u")
                dq = solve(K[free_u][:, free_u], -R[free_u])
                q[free_u] += dq
                if abs(dq).max() < 1e-5 * abs(q[free_u]).max():
                    break

            d_before = q[free_d].copy()
            for i in range(12):                                            # phase field and load
                R, K, _ = model.assemble(q, d_old, "d")
                unloaded = np.zeros(model.n)
                unloaded[2::3] = q[2::3]
                R_unloaded = model.assemble(unloaded, d_old, "none")[0]
                R_load = R - R_unloaded                                    # grows with the square of the load
                E, dE = self.crack_energy(q)
                solve_K = factorise(K[free_d][:, free_d])
                a, b = solve_K(-R[free_d]), solve_K(-R_load[free_d])
                s = np.clip((target - E - dE[free_d] @ a) / (dE[free_d] @ b), -0.5, 1.0)
                dd = a + s * b
                q[free_d] += dd
                q[0::3] *= np.sqrt(1 + s)
                q[1::3] *= np.sqrt(1 + s)
                if abs(dd).max() < 1e-4 and abs(s) < 1e-5:
                    break

            d_new = q[free_d]
            change = abs(d_new - d_before).max()
            if cycle < cycles - 1:
                q[free_d] = np.clip(d_before + factor * (d_new - d_before),
                                    np.minimum(d_new, d_old[free_d // 3]), np.maximum(d_new, 1.0))
        return q, change

    def newton(self, q, d_old, target):
        """Newton's method for u, d and the load together, Eq. (23)."""
        free, v = self.free, self.v
        d_start = q[2::3].copy()
        for i in range(22):
            R, K, energy = self.model.assemble(q, d_old)
            E, dE = self.crack_energy(q)
            size = np.linalg.norm(R[free])
            moved = abs(q[2::3] - d_start).max()
            if size < 2e-6 and abs(target - E) < 1e-8:
                return True, q, R, energy
            if not size < 1e5 or moved > 1.2:
                break
            solve_K = factorise(K[free][:, free])
            a, b = solve_K(-R[free]), solve_K(-(K @ v)[free])
            load = (target - E - dE[free] @ a) / (dE[free] @ b)
            q = q + load * v
            q[free] += a + load * b
        usable = size < 0.02 and moved < 0.4
        return False, (q if usable else None), None, None

    def step(self, q, increase, max_cycles=80):
        """One step from the accepted state q. Returns q, R and the energies, or None without convergence."""
        d_old = q[2::3].copy()
        target = self.crack_energy(q)[0] + increase
        q, cycles, block = q.copy(), 0, 4
        while cycles < max_cycles:
            q, change = self.solve_in_turn(q, d_old, target, block)
            cycles += block
            if change < 0.08:
                converged, q_new, R, energy = self.newton(q, d_old, target)
                # accept the state if two more cycles do not change it
                if converged and self.solve_in_turn(q_new.copy(), d_old, target, 2, 1.0)[1] < 1e-3:
                    return q_new, R, energy
                if not converged and q_new is not None:
                    q = q_new
            if change < 3e-5:
                R, _, energy = self.model.assemble(q, d_old, "none")
                return q, R, energy
            block = min(int(1.5 * block) + 1, 15)
        return None
