"""Blender background mesh simplification. Retain the source GLB and topology."""

import sys
from pathlib import Path

import bpy

root = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root / "raw.glb"))
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if len(meshes) != 1:
    raise ValueError("expected one generated object")
obj = meshes[0]
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
before = len(obj.data.polygons)
mod = obj.modifiers.new("lowpoly", "DECIMATE")
mod.ratio = min(1.0, (1024 if "--cup" in sys.argv else 256) / before)
mod.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier=mod.name)
print("triangles", before, len(obj.data.polygons))
bpy.ops.export_scene.gltf(
    filepath=str(root / "low.glb"), export_format="GLB", use_selection=True
)
