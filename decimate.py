"""Curvature-adaptive decimation of a dense 3D polyline.

Given a finely-integrated trajectory we keep more vertices where the curve
turns sharply and fewer where it is nearly straight. Integration step size
controls *numerical* accuracy of the ODE; this decimation controls *visual*
fidelity of the rendered tube — the two are now independent.

Algorithm (per-vertex weighted resampling):

1.  For each interior vertex compute the turning angle between its incoming
    and outgoing chord. This is a pure geometric quantity, invariant to the
    flow speed of the underlying ODE.
2.  Assign each vertex a weight ``1 + bias * angle``. Straight segments have
    weight 1; sharp turns can have weight up to ``1 + bias * pi``.
3.  Walk the cumulative weight and emit vertices at equally-spaced cumulative
    weight values, producing ~``target_points`` output vertices distributed
    densely in high-curvature regions.
"""

import numpy as np


def turning_angles(pts):
    """Return per-vertex turning angle in radians, length == len(pts).

    Endpoints (index 0 and -1) receive their neighbor's angle so they don't
    bias the resampling toward the boundary.
    """
    n = len(pts)
    angles = np.zeros(n, dtype=np.float64)
    if n < 3:
        return angles

    v1 = pts[1:-1] - pts[:-2]      # incoming chord at each interior point
    v2 = pts[2:] - pts[1:-1]       # outgoing chord
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-12) & (n2 > 1e-12)

    cos_a = np.ones_like(n1)
    cos_a[valid] = np.einsum("ij,ij->i", v1[valid], v2[valid]) / (n1[valid] * n2[valid])
    np.clip(cos_a, -1.0, 1.0, out=cos_a)

    angles[1:-1] = np.arccos(cos_a)
    angles[0] = angles[1]
    angles[-1] = angles[-2]
    return angles


def curvature_decimate(pts, target_points, bias=4.0):
    """Resample ``pts`` to roughly ``target_points`` vertices, denser at curves.

    Args:
        pts:           (N, 3) numpy array of dense trajectory points.
        target_points: desired output vertex count. If >= N, ``pts`` is
                       returned unchanged.
        bias:          how strongly curvature pulls samples in. 0 means
                       uniform resampling; higher values concentrate samples
                       around sharp turns. Reasonable range: 0–20.

    Returns:
        (M, 3) numpy array with M <= target_points, M >= 2.
    """
    n = len(pts)
    if n <= target_points or target_points < 2:
        return pts

    angles = turning_angles(pts)
    weights = 1.0 + max(bias, 0.0) * angles
    cum = np.cumsum(weights)
    total = cum[-1]

    # Pick target_points cumulative-weight positions, evenly spaced.
    targets = np.linspace(0.0, total, target_points)
    idx = np.searchsorted(cum, targets, side="left")
    np.clip(idx, 0, n - 1, out=idx)

    # Drop duplicates while preserving order; guarantee first & last vertex.
    idx = np.unique(idx)
    if idx[0] != 0:
        idx = np.concatenate(([0], idx))
    if idx[-1] != n - 1:
        idx = np.concatenate((idx, [n - 1]))

    return pts[idx]
