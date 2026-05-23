"""Definitions of six classic chaotic attractor systems.

Each system exposes:
- key:        short identifier used by the EnumProperty
- label:      UI display name
- params:     ordered list of (name, default, ui_min, ui_max) tuples
- ic:         default initial condition (x, y, z)
- dt:         recommended integration step
- steps:      recommended number of RK4 steps
- deriv(state, p):  returns dx/dt with the same shape as ``state``

Derivative functions accept either ``(3,)`` for a single trajectory or
``(N, 3)`` for a batch of N trajectories, written with broadcasting so the
RK4 loop can vectorize across initial conditions for free.

The parameter defaults are the canonical values that produce the well-known
chaotic structures.
"""

import numpy as np


# --- Derivative functions ---------------------------------------------------
# All functions slice ``state`` with ``[..., k]`` so the same code handles a
# single point (3,) and a batch (N, 3). Output buffer is allocated with
# ``empty_like(state)`` to preserve the input shape.


def _lorenz(s, p):
    x = s[..., 0]; y = s[..., 1]; z = s[..., 2]
    out = np.empty_like(s)
    out[..., 0] = p["sigma"] * (y - x)
    out[..., 1] = x * (p["rho"] - z) - y
    out[..., 2] = x * y - p["beta"] * z
    return out


def _rossler(s, p):
    x = s[..., 0]; y = s[..., 1]; z = s[..., 2]
    out = np.empty_like(s)
    out[..., 0] = -y - z
    out[..., 1] = x + p["a"] * y
    out[..., 2] = p["b"] + z * (x - p["c"])
    return out


def _chen(s, p):
    x = s[..., 0]; y = s[..., 1]; z = s[..., 2]
    out = np.empty_like(s)
    out[..., 0] = p["a"] * (y - x)
    out[..., 1] = (p["c"] - p["a"]) * x - x * z + p["c"] * y
    out[..., 2] = x * y - p["b"] * z
    return out


def _aizawa(s, p):
    x = s[..., 0]; y = s[..., 1]; z = s[..., 2]
    out = np.empty_like(s)
    out[..., 0] = (z - p["b"]) * x - p["d"] * y
    out[..., 1] = p["d"] * x + (z - p["b"]) * y
    out[..., 2] = (p["c"] + p["a"] * z - z**3 / 3.0
                   - (x * x + y * y) * (1.0 + p["e"] * z)
                   + p["f"] * z * x**3)
    return out


def _thomas(s, p):
    x = s[..., 0]; y = s[..., 1]; z = s[..., 2]
    b = p["b"]
    out = np.empty_like(s)
    out[..., 0] = np.sin(y) - b * x
    out[..., 1] = np.sin(z) - b * y
    out[..., 2] = np.sin(x) - b * z
    return out


def _halvorsen(s, p):
    x = s[..., 0]; y = s[..., 1]; z = s[..., 2]
    a = p["a"]
    out = np.empty_like(s)
    out[..., 0] = -a * x - 4.0 * y - 4.0 * z - y * y
    out[..., 1] = -a * y - 4.0 * z - 4.0 * x - z * z
    out[..., 2] = -a * z - 4.0 * x - 4.0 * y - x * x
    return out


# --- System registry --------------------------------------------------------

SYSTEMS = {
    "LORENZ": {
        "label": "Lorenz",
        "deriv": _lorenz,
        "params": [
            ("sigma", 10.0, 0.0, 50.0),
            ("rho",   28.0, 0.0, 100.0),
            ("beta",  8.0 / 3.0, 0.0, 10.0),
        ],
        "ic":    (0.1, 0.0, 0.0),
        "dt":    0.005,
        "steps": 20000,
    },
    "ROSSLER": {
        "label": "Rössler",
        "deriv": _rossler,
        "params": [
            ("a", 0.2, -2.0, 2.0),
            ("b", 0.2, -2.0, 2.0),
            ("c", 5.7,  0.0, 20.0),
        ],
        "ic":    (0.1, 0.0, 0.0),
        "dt":    0.02,
        "steps": 20000,
    },
    "CHEN": {
        "label": "Chen",
        "deriv": _chen,
        "params": [
            ("a", 35.0, 0.0, 60.0),
            ("b",  3.0, 0.0, 10.0),
            ("c", 28.0, 0.0, 60.0),
        ],
        "ic":    (-10.0, 0.0, 37.0),
        "dt":    0.002,
        "steps": 20000,
    },
    "AIZAWA": {
        "label": "Aizawa",
        "deriv": _aizawa,
        "params": [
            ("a", 0.95, 0.0, 2.0),
            ("b", 0.7,  0.0, 2.0),
            ("c", 0.6,  0.0, 2.0),
            ("d", 3.5,  0.0, 5.0),
            ("e", 0.25, 0.0, 2.0),
            ("f", 0.1,  0.0, 2.0),
        ],
        "ic":    (0.1, 0.0, 0.0),
        "dt":    0.01,
        "steps": 30000,
    },
    "THOMAS": {
        "label": "Thomas",
        "deriv": _thomas,
        "params": [
            ("b", 0.208186, 0.0, 1.0),
        ],
        "ic":    (1.0, 0.0, 0.0),
        "dt":    0.05,
        "steps": 30000,
    },
    "HALVORSEN": {
        "label": "Halvorsen",
        "deriv": _halvorsen,
        "params": [
            ("a", 1.4, 0.0, 5.0),
        ],
        "ic":    (-5.0, 0.0, 0.0),
        "dt":    0.005,
        "steps": 20000,
    },
}


# Stable Enum order for the UI dropdown.
SYSTEM_ORDER = ["LORENZ", "ROSSLER", "CHEN", "AIZAWA", "THOMAS", "HALVORSEN"]


def enum_items():
    """Items list for EnumProperty: (identifier, name, description)."""
    return [(key, SYSTEMS[key]["label"], f"{SYSTEMS[key]['label']} attractor")
            for key in SYSTEM_ORDER]
