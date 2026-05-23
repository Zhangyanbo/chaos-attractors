"""Operators that build / update attractor curve objects.

The Generate operator runs as a Blender modal operator: it advances RK4
integration in small chunks driven by a window timer, updates a progress
indicator each chunk, and yields control back to Blender between chunks so
the UI stays responsive and CPU usage stays well below saturation.
"""

import bpy
import numpy as np
from bpy.types import Operator

from . import systems
from .decimate import curvature_decimate
from .integrator import integrate_rk4, rk4_step_batched

# Scale of the Gaussian jitter applied to each non-primary trajectory's
# initial condition. Small enough to stay inside every supported system's
# basin of attraction; chaotic divergence + burn-in turns this into a
# fully-spread ensemble on the attractor.
IC_JITTER_STD = 0.1


# --- Geometry helpers shared by Generate and Update -------------------------

def _apply_geometry_settings(curve_data, props):
    curve_data.dimensions = "3D"
    curve_data.bevel_mode = "ROUND"
    curve_data.bevel_depth = props.thickness
    curve_data.bevel_resolution = props.bevel_resolution
    curve_data.fill_mode = "FULL"
    curve_data.use_fill_caps = True
    curve_data.resolution_u = 6 if props.spline_type == "NURBS" else 1


def _add_spline(curve, points, spline_type):
    """Append one spline of ``spline_type`` to ``curve`` from (N,3) points."""
    spline = curve.splines.new(spline_type)
    n = len(points)
    spline.points.add(n - 1)

    coords4d = np.empty((n, 4), dtype=np.float64)
    coords4d[:, :3] = points
    coords4d[:, 3] = 1.0
    spline.points.foreach_set("co", coords4d.ravel())

    if spline_type == "NURBS":
        spline.order_u = 4
        spline.use_endpoint_u = True


# --- Generate (modal, batched, progress-reported) ---------------------------

class CA_OT_generate(Operator):
    bl_idname = "chaos_attractor.generate"
    bl_label = "Generate Attractor"
    bl_description = ("Integrate the selected system and create a tube object. "
                      "Runs incrementally — press ESC to cancel")
    bl_options = {"REGISTER", "UNDO"}

    # --- Modal lifecycle ----------------------------------------------------

    def invoke(self, context, event):
        props = context.scene.attractor_props
        info = systems.SYSTEMS[props.model]

        n_traj = max(1, int(props.n_trajectories))
        # Each trajectory uses the full Steps budget independently — N just
        # controls how many parallel copies to integrate, not how each
        # individual trajectory's parameters are shaped.
        steps_per_traj = max(10, int(props.steps))

        # Build N initial conditions: the user's IC plus seeded Gaussian
        # jitter for trajectories 2..N. Trajectory 0 always uses the exact
        # user IC so the ``n_trajectories=1`` case is deterministic and
        # matches the previous single-trajectory behavior.
        ic = np.asarray(props.initial_condition, dtype=np.float64)
        initial_states = np.tile(ic, (n_traj, 1))
        if n_traj > 1:
            rng = np.random.default_rng(int(props.seed))
            initial_states[1:] += rng.standard_normal((n_traj - 1, 3)) * IC_JITTER_STD

        # Allocate the full output buffer up front; ``foreach_set`` later
        # ships sliced views straight to Blender without copies.
        self._buffer = np.empty((n_traj, steps_per_traj + 1, 3), dtype=np.float64)
        self._buffer[:, 0] = initial_states
        self._state = initial_states.copy()

        self._info = info
        self._props = props
        self._params = props.model_params()
        self._dt = float(props.dt)
        self._n_traj = n_traj
        self._steps_per_traj = steps_per_traj
        self._step_idx = 0

        # ~200 chunks across the run gives smooth progress without per-tick
        # overhead dominating runtime. Floor of 50 prevents excessively
        # tiny chunks for short integrations.
        self._chunk = max(50, steps_per_traj // 200)

        # Flip the runtime flag so the panel and statusbar draw callbacks
        # start rendering the progress widget.
        props.progress = 0.0
        props.is_generating = True
        self._tag_redraws(context)

        wm = context.window_manager
        # 0.02s timer = 50Hz wakeup ceiling; actual chunk work fits in well
        # under that, leaving plenty of headroom for Blender's own redraws.
        self._timer = wm.event_timer_add(0.02, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            self.report({"INFO"}, "Cancelled")
            return self._cleanup(context, status="CANCELLED")

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        # Integrate the next chunk in vectorized form across all trajectories.
        deriv = self._info["deriv"]
        params = self._params
        dt = self._dt
        s = self._state
        end = min(self._step_idx + self._chunk, self._steps_per_traj)

        for i in range(self._step_idx, end):
            s = rk4_step_batched(deriv, s, params, dt)
            self._buffer[:, i + 1] = s

        self._state = s
        self._step_idx = end

        # Drive the visible progress widget — both in the panel and in the
        # main statusbar at the bottom of the Blender window.
        self._props.progress = self._step_idx / self._steps_per_traj
        self._tag_redraws(context)

        if self._step_idx >= self._steps_per_traj:
            return self._finalize(context)

        return {"RUNNING_MODAL"}

    # --- Finalization -------------------------------------------------------

    def _finalize(self, context):
        try:
            self._build_object(context)
        except Exception as exc:  # noqa: BLE001 — surface build errors to user
            self.report({"ERROR"}, f"Build failed: {exc}")
            return self._cleanup(context, status="CANCELLED")

        return self._cleanup(context, status="FINISHED")

    def _build_object(self, context):
        props = self._props
        info = self._info
        buf = self._buffer  # (N, steps+1, 3)

        # Drop any rows that blew up numerically.
        finite_per_traj = np.all(np.isfinite(buf), axis=2)

        burn = int(buf.shape[1] * props.burn_in)
        # Target Points applies per trajectory, not as a shared budget,
        # so each trajectory is treated as an independent generation.
        target_per_traj = max(2, int(props.target_points))

        trajectories = []
        raw_total = 0
        for i in range(self._n_traj):
            traj = buf[i][finite_per_traj[i]]
            if burn > 0 and burn < len(traj) - 2:
                traj = traj[burn:]
            if len(traj) < 2:
                continue
            raw_total += len(traj)
            if props.adaptive_sampling and target_per_traj < len(traj):
                traj = curvature_decimate(traj, target_per_traj,
                                          props.curvature_bias)
            trajectories.append(traj)

        if not trajectories:
            raise RuntimeError("All trajectories diverged or were eaten by burn-in")

        # Auto-fit using the union of all trajectories so they share scale.
        all_pts = np.vstack(trajectories)
        extent = float((all_pts.max(0) - all_pts.min(0)).max())
        centroid = all_pts.mean(0)
        scale = (props.target_size / extent) if extent > 0 else 1.0
        trajectories = [(t - centroid) * scale for t in trajectories]

        name = f"Attractor_{info['label']}"
        curve_data = bpy.data.curves.new(name=name, type="CURVE")
        for traj in trajectories:
            _add_spline(curve_data, traj, props.spline_type)
        _apply_geometry_settings(curve_data, props)

        obj = bpy.data.objects.new(name, curve_data)
        obj.location = context.scene.cursor.location
        context.collection.objects.link(obj)

        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj

        kept_total = sum(len(t) for t in trajectories)
        if props.adaptive_sampling:
            msg = (f"Generated {info['label']}: {kept_total} verts across "
                   f"{len(trajectories)} traj (adaptive, from {raw_total} samples)")
        else:
            msg = (f"Generated {info['label']}: {kept_total} verts across "
                   f"{len(trajectories)} traj")
        self.report({"INFO"}, msg)

    # --- Helpers ------------------------------------------------------------

    @staticmethod
    def _tag_redraws(context):
        """Force the statusbar and 3D viewport headers to redraw so the
        progress widget reflects the latest ``props.progress`` value."""
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type in {"STATUSBAR", "VIEW_3D"}:
                    area.tag_redraw()

    def _cleanup(self, context, status):
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        # Reset runtime flags and force one final redraw so the progress
        # widget disappears immediately instead of waiting for next refresh.
        self._props.is_generating = False
        self._props.progress = 0.0
        self._tag_redraws(context)
        # Drop big buffers so they can be GC'd promptly.
        self._buffer = None
        self._state = None
        return {status}


# --- Update geometry (cheap, no integration) --------------------------------

class CA_OT_update_geometry(Operator):
    bl_idname = "chaos_attractor.update_geometry"
    bl_label = "Update Geometry"
    bl_description = ("Apply thickness and bevel resolution to the active "
                      "attractor curve without re-integrating")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "CURVE"

    def execute(self, context):
        props = context.scene.attractor_props
        obj = context.active_object
        _apply_geometry_settings(obj.data, props)
        return {"FINISHED"}


class CA_OT_load_defaults(Operator):
    bl_idname = "chaos_attractor.load_defaults"
    bl_label = "Load Recommended Defaults"
    bl_description = ("Reset dt / steps / initial condition to the canonical "
                      "values for the selected model")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        context.scene.attractor_props.load_recommended_defaults()
        return {"FINISHED"}


# Touch ``integrate_rk4`` so static analysers don't flag the unused-import
# (kept exported for ad-hoc scripted use / testing).
_ = integrate_rk4


CLASSES = (CA_OT_generate, CA_OT_update_geometry, CA_OT_load_defaults)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
