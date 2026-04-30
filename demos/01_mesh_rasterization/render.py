"""Demo 1: Mesh + Rasterization (Blender Eevee).

Run via:
    blender --background data/nerf_synthetic/lego/lego.blend \
            --python demos/01_mesh_rasterization/render.py

Reads shared/camera_r0.json for the camera pose.
Outputs outputs/01_mesh_rasterization.png.

Eevee is Blender's realtime rasterizer (z-buffer + shaders + screen-space tricks).
This is the canonical "Mesh + Rasterization" cell of the matrix.
"""
import bpy
import json
import sys
from pathlib import Path
from mathutils import Matrix

# locate project root: .blend is opened by Blender, so cwd is project root if invoked from there
ROOT = Path(__file__).resolve().parent.parent.parent
CAM_JSON = ROOT / "shared" / "camera_r0.json"
OUT_PNG = ROOT / "outputs" / "01_mesh_rasterization.png"
sys.path.insert(0, str(ROOT))
from shared.blender_lego_scene import hide_non_lego_meshes, scene_bbox

with open(CAM_JSON) as f:
    cam = json.load(f)

scene = bpy.context.scene

# render engine: Eevee (rasterizer). Blender 4.2+ uses BLENDER_EEVEE_NEXT.
try:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
except TypeError:
    scene.render.engine = "BLENDER_EEVEE"

scene.render.resolution_x = cam["image_width"]
scene.render.resolution_y = cam["image_height"]
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = str(OUT_PNG)

lego_objs, skipped_objs = hide_non_lego_meshes(bpy)
if not lego_objs:
    raise RuntimeError("No Lego model instances found in the blend scene")
bb_min, bb_max = scene_bbox(lego_objs)
mesh_center = (bb_min + bb_max) * 0.5
mesh_extent = max(bb_max - bb_min)
print(
    f"[demo1] kept {len(lego_objs)} lego mesh instances, skipped {len(skipped_objs)} templates; "
    f"bbox {tuple(bb_min)} -> {tuple(bb_max)}, center {tuple(mesh_center)}, extent {mesh_extent:.3f}",
    file=sys.stderr,
)

# pick or create a camera
cam_obj = bpy.data.objects.get("Camera")
if cam_obj is None:
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_obj.matrix_world = Matrix(cam["c2w_opengl"])
cam_obj.data.angle_x = cam["fov_x_radians"]
# extend clip range so the (now possibly distant) camera still sees the mesh
cam_obj.data.clip_start = 0.01
cam_obj.data.clip_end = 1.0e6

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.render.render(write_still=True)
print(f"[demo1] wrote {OUT_PNG}", file=sys.stderr)
