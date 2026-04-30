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
from mathutils import Matrix, Vector

# locate project root: .blend is opened by Blender, so cwd is project root if invoked from there
ROOT = Path(__file__).resolve().parent.parent.parent
CAM_JSON = ROOT / "shared" / "camera_r0.json"
OUT_PNG = ROOT / "outputs" / "01_mesh_rasterization.png"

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

# Compute the mesh's world bounding box so we can adjust the camera. The
# .blend's lego may not be at NeRF Synthetic's normalized scale (origin +
# extent ~1.5); transforms_test.json's r_0 camera is at radius ~4 from
# origin. Move the camera to orbit the actual mesh center at the matching
# relative distance, keeping orientation unchanged.
TARGET_EXTENT = 1.5
bb_min = Vector((float("inf"),) * 3)
bb_max = Vector((float("-inf"),) * 3)
for obj in bpy.data.objects:
    if obj.type != "MESH":
        continue
    for corner in obj.bound_box:
        wc = obj.matrix_world @ Vector(corner)
        bb_min = Vector([min(a, b) for a, b in zip(bb_min, wc)])
        bb_max = Vector([max(a, b) for a, b in zip(bb_max, wc)])
mesh_center = (bb_min + bb_max) * 0.5
mesh_extent = max(bb_max - bb_min)
dist_scale = mesh_extent / TARGET_EXTENT
print(f"[demo1] mesh center {tuple(mesh_center)}, extent {mesh_extent:.3f}, "
      f"camera distance scale {dist_scale:.3f}", file=sys.stderr)

# pick or create a camera
cam_obj = bpy.data.objects.get("Camera")
if cam_obj is None:
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

# Build adjusted c2w: keep rotation, replace translation with
# mesh_center + dist_scale * P_norm.
c2w_norm = Matrix(cam["c2w_opengl"])
P_norm = c2w_norm.to_translation()
new_pos = mesh_center + dist_scale * P_norm
c2w_new = c2w_norm.copy()
c2w_new[0][3] = new_pos.x
c2w_new[1][3] = new_pos.y
c2w_new[2][3] = new_pos.z
cam_obj.matrix_world = c2w_new
cam_obj.data.angle_x = cam["fov_x_radians"]
# extend clip range so the (now possibly distant) camera still sees the mesh
cam_obj.data.clip_start = 0.01
cam_obj.data.clip_end = 1.0e6

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.render.render(write_still=True)
print(f"[demo1] wrote {OUT_PNG}", file=sys.stderr)
