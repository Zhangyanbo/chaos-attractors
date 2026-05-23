"""N-panel UI for the Chaos Attractors add-on.

Also registers a statusbar header draw callback so that while a generation
is running, an actual progress bar widget appears in Blender's bottom
status bar (the same surface where the render progress bar lives), not
just a cursor-attached number.
"""

import bpy
from bpy.types import Panel

from . import systems


def _draw_statusbar_progress(self, context):
    """Drawn into ``STATUSBAR_HT_header`` while generation is in flight."""
    scene = context.scene
    props = getattr(scene, "attractor_props", None)
    if props is None or not props.is_generating:
        return
    layout = self.layout
    # Push the bar toward the right side of the statusbar so it sits where
    # users are used to seeing the render progress.
    layout.separator_spacer()
    pct = int(props.progress * 100)
    model_label = systems.SYSTEMS[props.model]["label"]
    layout.progress(
        factor=props.progress,
        type="BAR",
        text=f"Attractor ({model_label}): {pct}%",
    )


class CA_PT_main(Panel):
    bl_label = "Chaos Attractors"
    bl_idname = "CA_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Attractors"

    def draw(self, context):
        layout = self.layout
        props = context.scene.attractor_props

        # --- Model selection --------------------------------------------
        box = layout.box()
        box.label(text="Model", icon="FORCE_TURBULENCE")
        box.prop(props, "model", text="")
        box.operator("chaos_attractor.load_defaults",
                     icon="LOOP_BACK",
                     text="Load Recommended Defaults")

        # --- Model-specific parameters ----------------------------------
        info = systems.SYSTEMS[props.model]
        box = layout.box()
        box.label(text=f"{info['label']} Parameters", icon="PREFERENCES")
        col = box.column(align=True)
        for pname, *_ in info["params"]:
            col.prop(props, f"p_{props.model}_{pname}", text=pname)

        # --- Integration ------------------------------------------------
        box = layout.box()
        box.label(text="Integration", icon="DRIVER")
        col = box.column(align=True)
        col.prop(props, "dt")
        col.prop(props, "steps")
        col.prop(props, "burn_in", slider=True)
        row = box.row(align=True)
        row.prop(props, "n_trajectories")
        row.prop(props, "seed")
        box.prop(props, "initial_condition", text="IC")

        # --- Sampling ---------------------------------------------------
        box = layout.box()
        box.label(text="Sampling", icon="PARTICLE_POINT")
        box.prop(props, "adaptive_sampling")
        sub = box.column(align=True)
        sub.enabled = props.adaptive_sampling
        sub.prop(props, "target_points")
        sub.prop(props, "curvature_bias")

        # --- Geometry ---------------------------------------------------
        box = layout.box()
        box.label(text="Geometry", icon="MESH_CIRCLE")
        box.prop(props, "spline_type")
        col = box.column(align=True)
        col.prop(props, "thickness")
        col.prop(props, "bevel_resolution")
        col.prop(props, "target_size")

        # --- Actions ----------------------------------------------------
        layout.separator()
        if props.is_generating:
            # In-panel mirror of the statusbar progress so the user sees
            # feedback right where they clicked Generate.
            pct = int(props.progress * 100)
            layout.progress(
                factor=props.progress,
                type="BAR",
                text=f"Generating... {pct}%  (ESC to cancel)",
            )
        else:
            layout.operator("chaos_attractor.generate",
                            icon="MESH_TORUS",
                            text="Generate")
        row = layout.row()
        row.enabled = not props.is_generating
        row.operator("chaos_attractor.update_geometry",
                     icon="MOD_THICKNESS",
                     text="Update Geometry Only")


CLASSES = (CA_PT_main,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.STATUSBAR_HT_header.append(_draw_statusbar_progress)


def unregister():
    bpy.types.STATUSBAR_HT_header.remove(_draw_statusbar_progress)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
