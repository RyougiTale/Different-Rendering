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
sys.path.insert(0, str(ROOT))
from shared.blender_lego_scene import hide_non_lego_meshes, scene_bbox

lego_objs, skipped_objs = hide_non_lego_meshes(bpy)
if not lego_objs:
    raise RuntimeError("No Lego model instances found in the blend scene")
bb_min, bb_max = scene_bbox(lego_objs)
print(
    f"[export_mesh] kept {len(lego_objs)} lego mesh instances, skipped {len(skipped_objs)} templates; "
    f"bbox {tuple(bb_min)} -> {tuple(bb_max)}",
    file=sys.stderr,
)

bpy.ops.object.select_all(action="DESELECT")
for obj in lego_objs:
    obj.select_set(True)
bpy.context.view_layer.objects.active = lego_objs[0]

# Blender 4.x: export_scene.obj was removed in favor of wm.obj_export
bpy.ops.wm.obj_export(
    filepath=str(OUT),
    export_selected_objects=True,
    apply_modifiers=True,
    export_materials=False,
    export_uv=False,
    export_normals=False,
    # Preserve Blender/NeRF Synthetic world axes for the SDF renderer.
    forward_axis="Y",
    up_axis="Z",
)
print(f"[export_mesh] wrote {OUT}", file=sys.stderr)
