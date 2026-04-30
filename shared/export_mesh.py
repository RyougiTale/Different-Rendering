"""Export lego.blend -> data/lego.obj for SDF-based demos.

Run via:
    blender --background data/nerf_synthetic/lego/lego.blend \
            --python shared/export_mesh.py

Joins all mesh objects in the scene and writes a single .obj. We don't need
materials for the SDF demo (only geometry).
"""
import bpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "lego.obj"
OUT.parent.mkdir(parents=True, exist_ok=True)

# select every mesh in the scene
bpy.ops.object.select_all(action="DESELECT")
for obj in bpy.data.objects:
    if obj.type == "MESH":
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

# Blender 4.x: export_scene.obj was removed in favor of wm.obj_export
bpy.ops.wm.obj_export(
    filepath=str(OUT),
    export_selected_objects=True,
    apply_modifiers=True,
    export_materials=False,
    export_uv=False,
    export_normals=False,
    # Use Blender's native axes (no rotation applied on export). The camera
    # poses in transforms_test.json are in Blender world coords, so the mesh
    # must stay in Blender world coords too.
    forward_axis="NEGATIVE_Y",
    up_axis="Z",
)
print(f"[export_mesh] wrote {OUT}", file=sys.stderr)
