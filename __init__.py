"""Chaos Attractors — generate 3D solid models of classic strange attractors.

Registered as a Blender 4.2+ extension; see blender_manifest.toml for metadata.
"""

from . import properties, operators, ui

_MODULES = (properties, operators, ui)


def register():
    for m in _MODULES:
        m.register()


def unregister():
    for m in reversed(_MODULES):
        m.unregister()
