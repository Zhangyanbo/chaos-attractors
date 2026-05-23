"""Fixed-step RK4 integrator for 3D autonomous ODE systems.

Supports both single-trajectory and batched (N trajectories) integration.
Batched mode lets the modal operator integrate N initial conditions in
lock-step with the same number of Python loop iterations as a single
trajectory, which is the main speed lever — N trajectories cost roughly
the same wall time as one when N is small enough that the (N, 3) numpy
ops are dominated by per-op overhead.
"""

import numpy as np


def integrate_rk4(deriv, ic, params, dt, steps):
    """Single-trajectory RK4 (kept for tests / scripted use).

    Returns an (steps + 1, 3) numpy array of points.
    """
    pts = np.empty((steps + 1, 3), dtype=np.float64)
    s = np.asarray(ic, dtype=np.float64).copy()
    pts[0] = s

    h = float(dt)
    h2 = h * 0.5
    h6 = h / 6.0

    for i in range(steps):
        k1 = deriv(s, params)
        k2 = deriv(s + h2 * k1, params)
        k3 = deriv(s + h2 * k2, params)
        k4 = deriv(s + h * k3, params)
        s = s + h6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        pts[i + 1] = s

    if not np.all(np.isfinite(pts)):
        finite_mask = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite_mask]

    return pts


def rk4_step_batched(deriv, state, params, dt):
    """One RK4 step on a batched state of shape (N, 3) -> (N, 3).

    Used by the modal operator to advance N trajectories chunk-by-chunk.
    """
    h = float(dt)
    h2 = h * 0.5
    h6 = h / 6.0
    k1 = deriv(state, params)
    k2 = deriv(state + h2 * k1, params)
    k3 = deriv(state + h2 * k2, params)
    k4 = deriv(state + h * k3, params)
    return state + h6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
