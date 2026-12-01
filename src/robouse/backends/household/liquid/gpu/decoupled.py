"""Warm-start-safe implicit solves for the GPU liquid backend `warp-1.19.0-dfsph-cuda-f32-v3`.

The implicit surface tension (Jeske 2023) and viscosity (Weiler 2018) solves of `solver.WarpFluid` start their
conjugate gradient from the warm start `v + vdiff`, where `vdiff` is the previous step's velocity change of that solve,
and stop on the global relative residual |r| < tol |b| (Eigen semantics; tol 1e-3 and 1e-2), measured over every
particle, before the first iteration too. The warm-start error of a particle that is decoupled or only weakly coupled
from the bulk (no fluid neighbours, or a droplet of a few particles near the edge of each other's support) is far
below that global threshold (a few hundredths of a metre per second against the norm of thousands of particle
velocities). When the bulk is converged the solve returns at zero iterations with that error untouched, and
`apply_vdiff` adds `vdiff / dt` to the particle's acceleration and stores the same `vdiff` again: a fixed point that adds
the same velocity increment every step, whatever the time step. A droplet flung off a pour or a knocked-over bottle then
accelerates at hundreds to thousands of m/s^2 until the adaptive time step falls below `dt_min` (an invalid liquid),
although it should fly ballistically.

`DecoupledWarpFluid` changes two things in `_cg`, nothing else:

1. Before each of these solves, the unknown of every particle without fluid neighbours is set to its row's exact
   solution: the solve's own block preconditioner applied to the right-hand side (identity for surface tension, the
   exact inverse block for viscosity). Neighbour lists are symmetric, so those rows' columns are empty too.
2. The conjugate gradient takes at least one iteration whenever the preconditioned residual is nonzero, then stops on
   the same global test. Both preconditioned systems are close to the identity (I + O(dt)), so one step removes most
   of any warm-start error, decoupled or not, and the error can no longer persist unchanged from step to step.

Kernels, sampler, thinning and `solver.py` are unchanged and pinned with this file (backend v2 is `ThinnedWarpFluid`).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .thinning import ThinnedWarpFluid


@wp.kernel
def exact_decoupled_rows(cnt_f: wp.array(dtype=int), exact: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if cnt_f[i] == 0:
        x[i] = exact[i]


class DecoupledWarpFluid(ThinnedWarpFluid):
    """`ThinnedWarpFluid` whose implicit surface-tension and viscosity solves start every particle without fluid
    neighbours at its row's exact solution and always take at least one conjugate-gradient iteration (backend
    descriptors with `decoupled_rows: "exact"` and `cg_min_iterations: 1`)."""

    def _cg(self, matvec, precond, b, x, tol: float, max_iters: int) -> int:
        """`WarpFluid._cg` (Eigen::ConjugateGradient::solveWithGuess) with exact decoupled rows and the convergence
        test moved after the first iteration. Returns the number of iterations taken."""
        wp_, K, n, dev, sc, c = self.wp, self.K, self.n, self.device, self.sc, self.cg
        L = wp_.launch
        wp_.utils.array_inner(b, b, out=sc["rhs2"])
        rhs2 = float(sc["rhs2"].numpy()[0])
        if rhs2 == 0.0:
            x.zero_()
            return 0
        precond(b, c["z"])  # scratch: overwritten below before it is read again
        L(exact_decoupled_rows, dim=n, inputs=[self.cnt_f, c["z"], x], device=dev)
        threshold = max(tol * tol * rhs2, np.finfo(np.float32).tiny)
        matvec(x, c["tmp"])
        L(K.cg_residual, dim=n, inputs=[b, c["tmp"], c["r"]], device=dev)
        precond(c["r"], c["p"])
        wp_.utils.array_inner(c["r"], c["p"], out=sc["abs_new"])
        if float(sc["abs_new"].numpy()[0]) <= 0.0:  # the guess is exact
            return 0
        i = 0
        while i < max_iters:
            matvec(c["p"], c["tmp"])
            wp_.utils.array_inner(c["p"], c["tmp"], out=sc["p_ap"])
            L(K.cg_update_xr, dim=n, inputs=[x, c["r"], c["p"], c["tmp"], sc["abs_new"], sc["p_ap"]], device=dev)
            i += 1
            wp_.utils.array_inner(c["r"], c["r"], out=sc["res2"])
            if float(sc["res2"].numpy()[0]) < threshold:
                break
            precond(c["r"], c["z"])
            wp_.copy(sc["abs_old"], sc["abs_new"])
            wp_.utils.array_inner(c["r"], c["z"], out=sc["abs_new"])
            L(K.cg_update_p, dim=n, inputs=[c["p"], c["z"], sc["abs_new"], sc["abs_old"]], device=dev)
        return i


__all__ = ["DecoupledWarpFluid", "exact_decoupled_rows"]
