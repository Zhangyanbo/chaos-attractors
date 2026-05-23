# Chaos Attractors

A Blender 4.2+ extension that generates 3D solid models of six classic
strange attractors — Lorenz, Rössler, Chen, Aizawa, Thomas, and Halvorsen —
with full control over system parameters, integration settings, and tube
geometry.

## Features

- **Six canonical systems** with the parameter values that produce their
  textbook structures preloaded.
- **Vectorized RK4** integrator: N independent trajectories run in roughly
  the same wall time as one (numpy `(N, 3)` broadcasting). Seed-controlled
  IC jitter gives a reproducible ensemble.
- **Curvature-adaptive sampling**: more vertices on sharp turns, fewer on
  smooth segments, so a small vertex budget still resolves the attractor's
  fine structure.
- **NURBS or POLY splines**: NURBS gives a smooth tube even from a sparse
  control polygon; POLY is the classic straight-segment look.
- **Auto-fit scaling** normalizes attractors with very different native
  ranges (Lorenz ~60, Aizawa ~3) to a consistent viewport size.
- **Per-trajectory burn-in** discards the transient swoop-in toward the
  attractor's invariant manifold.
- **Modal progress bar** in Blender's status bar; ESC cancels. The operator
  chunks work across timer ticks so it doesn't saturate the CPU.

## Requirements

- Blender 4.2 or later (uses the `blender_manifest.toml` extension format
  and the `layout.progress()` widget).

## Installation

1. Download this repository as a zip — click the green **Code** button on
   GitHub, then **Download ZIP**.
2. In Blender: `Edit ▸ Preferences ▸ Get Extensions ▸ ▼ ▸ Install from Disk…`
3. Select the downloaded zip.
4. In the 3D viewport press `N` to open the sidebar, then switch to the
   **Attractors** tab.

## Usage

1. Pick a model from the dropdown.
2. Click **Load Recommended Defaults** to snap `dt`, `Steps`, and the
   initial condition to canonical values for that model.
3. Tune parameters if you want to explore.
4. Click **Generate**. A progress bar appears in Blender's status bar; press
   `ESC` to cancel.
5. Adjust **Thickness** or **Bevel Resolution** and click **Update Geometry
   Only** to refresh without re-integrating.

### Parameter cheatsheet

| Group | Field | What it does |
|-------|-------|--------------|
| Integration | `dt` | RK4 step size. Hard ceiling 0.1; recommended defaults vary per model. |
| Integration | `Steps` | Number of integration steps per trajectory. |
| Integration | `Burn-in` | Fraction of each trajectory's prefix to discard. |
| Integration | `Trajectories` | Independent trajectories to overlay (vectorized; near-free). |
| Integration | `Seed` | RNG seed for the small IC jitter applied to non-primary trajectories. |
| Sampling | `Adaptive Sampling` | Turn on curvature-weighted vertex resampling. |
| Sampling | `Target Points` | Output vertex count **per trajectory**. |
| Sampling | `Curvature Bias` | How strongly to concentrate samples in curved regions (0 = uniform). |
| Geometry | `Spline` | NURBS (smooth) or POLY (straight). |
| Geometry | `Thickness` | Tube radius in world units. |
| Geometry | `Bevel Resolution` | Cross-section subdivisions. |
| Geometry | `Target Size` | World-space size along the longest axis (auto-scale). |

## Repository layout

```
chaos-attractors/
├── blender_manifest.toml   # Extension manifest (Blender 4.2+ format)
├── __init__.py             # register / unregister entry point
├── systems.py              # ODE definitions + canonical defaults
├── integrator.py           # RK4 (single-traj + batched)
├── decimate.py             # Curvature-adaptive vertex resampling
├── properties.py           # PropertyGroup for the UI
├── operators.py            # Modal Generate / Update / Load Defaults
├── ui.py                   # N-panel + statusbar progress widget
├── README.md
└── LICENSE
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
