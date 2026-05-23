"""PropertyGroup holding all user-tweakable settings for the add-on.

A single flat PropertyGroup exposes every parameter for every model. The UI
only shows the parameters relevant to the currently selected model, which
avoids the complexity of swapping PropertyGroups on the fly.
"""

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
)
from bpy.types import PropertyGroup

from . import systems


def _build_param_props(cls):
    """Attach a FloatProperty for every (model, param) pair.

    Field name pattern: ``p_<MODEL_KEY>_<param>`` (e.g. ``p_LORENZ_sigma``).
    """
    annotations = cls.__dict__.get("__annotations__", {})
    for key, info in systems.SYSTEMS.items():
        for pname, default, pmin, pmax in info["params"]:
            field = f"p_{key}_{pname}"
            annotations[field] = FloatProperty(
                name=pname,
                default=default,
                soft_min=pmin,
                soft_max=pmax,
                precision=4,
            )
    cls.__annotations__ = annotations
    return cls


@_build_param_props
class AttractorProps(PropertyGroup):
    model: EnumProperty(
        name="Model",
        description="Chaotic system to generate",
        items=systems.enum_items(),
        default="LORENZ",
    )

    initial_condition: FloatVectorProperty(
        name="Initial Condition",
        description="Starting point of the trajectory",
        size=3,
        default=(0.1, 0.0, 0.0),
        subtype="XYZ",
    )

    dt: FloatProperty(
        name="Time Step",
        description=("RK4 step size. Chaotic systems are highly sensitive to "
                     "step size; values above ~0.05 already give visibly wrong "
                     "structure for most models. Hard ceiling 0.1"),
        default=0.005,
        min=1e-6,
        max=0.1,
        precision=5,
    )

    steps: IntProperty(
        name="Steps",
        description="Number of integration steps (numerical samples, not output verts)",
        default=20000,
        min=10,
        soft_max=200000,
    )

    burn_in: FloatProperty(
        name="Burn-in",
        description=("Fraction of each trajectory's initial segment to "
                     "discard. Lets each trajectory relax onto the "
                     "attractor's invariant manifold so the transient "
                     "swooping-in segment does not contaminate the visual"),
        default=0.05,
        min=0.0,
        max=0.9,
        subtype="FACTOR",
        precision=3,
    )

    n_trajectories: IntProperty(
        name="Trajectories",
        description=("Number of independent trajectories integrated in "
                     "parallel. Each trajectory uses the full Steps and "
                     "Target Points settings; this is simple repetition "
                     "with seed-controlled IC jitter, so wall time stays "
                     "roughly constant (vectorized RK4) while output "
                     "scales linearly with N"),
        default=4,
        min=1,
        soft_max=32,
    )

    seed: IntProperty(
        name="Seed",
        description=("Controls the small random jitter applied to the "
                     "initial condition for each additional trajectory. "
                     "Same seed + same parameters -> identical result"),
        default=42,
        min=0,
    )

    # --- Runtime state for the modal progress bar ---------------------------
    # SKIP_SAVE keeps these from being serialized into .blend files; HIDDEN
    # keeps them out of search/automatic-UI surfaces (the panel reads them
    # explicitly via layout.progress).
    progress: FloatProperty(
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        options={"SKIP_SAVE", "HIDDEN"},
    )

    is_generating: BoolProperty(
        default=False,
        options={"SKIP_SAVE", "HIDDEN"},
    )

    spline_type: EnumProperty(
        name="Spline",
        description=("How the curve interpolates between vertices. NURBS "
                     "smoothly fills in between control points so a low vertex "
                     "count still renders as a clean curved tube; POLY only "
                     "connects vertices with straight segments"),
        items=[
            ("NURBS", "NURBS (smooth)", "Cubic B-spline interpolation"),
            ("POLY",  "Poly (straight)", "Straight-line segments between vertices"),
        ],
        default="NURBS",
    )

    thickness: FloatProperty(
        name="Thickness",
        description="Tube radius in world units (curve bevel depth, applied after auto-scale)",
        default=0.04,
        min=0.0,
        soft_max=1.0,
        precision=4,
    )

    bevel_resolution: IntProperty(
        name="Bevel Resolution",
        description="Cross-section subdivisions; higher = smoother tube wall",
        default=4,
        min=0,
        soft_max=16,
    )

    target_size: FloatProperty(
        name="Target Size",
        description=("Desired world-space size along the longest axis. The "
                     "trajectory is auto-scaled so attractors with very "
                     "different native ranges (Lorenz ~60, Aizawa ~3) all "
                     "fit consistently in the viewport"),
        default=5.0,
        min=0.01,
        soft_max=100.0,
        precision=3,
    )

    adaptive_sampling: BoolProperty(
        name="Adaptive Sampling",
        description=("Keep more vertices where the trajectory turns sharply "
                     "and fewer in smooth regions, so a small vertex budget "
                     "still resolves the attractor's structure"),
        default=True,
    )

    target_points: IntProperty(
        name="Target Points",
        description=("Approximate output vertex count when adaptive sampling "
                     "is on. Integration still uses the full Steps for "
                     "numerical accuracy"),
        default=4000,
        min=50,
        soft_max=50000,
    )

    curvature_bias: FloatProperty(
        name="Curvature Bias",
        description=("How strongly to concentrate samples in curved regions. "
                     "0 = uniform resampling; higher values cluster samples "
                     "at sharp turns"),
        default=4.0,
        min=0.0,
        soft_max=20.0,
        precision=2,
    )

    def load_recommended_defaults(self):
        """Snap dt / steps / IC to the recommended values for current model."""
        info = systems.SYSTEMS[self.model]
        self.dt = info["dt"]
        self.steps = info["steps"]
        self.initial_condition = info["ic"]

    def model_params(self):
        """Return {param_name: value} for the currently selected model."""
        info = systems.SYSTEMS[self.model]
        return {pname: getattr(self, f"p_{self.model}_{pname}")
                for pname, *_ in info["params"]}


CLASSES = (AttractorProps,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.attractor_props = bpy.props.PointerProperty(
        type=AttractorProps)


def unregister():
    del bpy.types.Scene.attractor_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
