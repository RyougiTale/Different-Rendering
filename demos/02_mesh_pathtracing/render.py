"""Demo 2: Mesh + Path Tracing (Blender Cycles).

Run via:
    blender --background data/nerf_synthetic/lego/lego.blend \
            --python demos/02_mesh_pathtracing/render.py

Same mesh, same camera as demo 1 — only the renderer differs. Cycles is a
physically based unidirectional path tracer (BVH over triangles, secondary rays
for shadows / reflections / global illumination).
"""
import bpy
import json
import sys
from pathlib import Path
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent.parent
CAM_JSON = ROOT / "shared" / "camera_r0.json"
OUT_PNG = ROOT / "outputs" / "02_mesh_pathtracing.png"

with open(CAM_JSON) as f:
    cam = json.load(f)

scene = bpy.context.scene
scene.render.engine = "CYCLES"

# GPU on the 5090. OPTIX is best on RTX cards.
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
for d in prefs.devices:
    d.use = True
scene.cycles.device = "GPU"

scene.cycles.samples = 512
scene.cycles.use_denoising = True

scene.render.resolution_x = cam["image_width"]
scene.render.resolution_y = cam["image_height"]
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.filepath = str(OUT_PNG)

# See demo 1 for explanation: rescale the camera to orbit the mesh's actual
# world center at a matching relative distance.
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
print(f"[demo2] mesh center {tuple(mesh_center)}, extent {mesh_extent:.3f}, "
      f"camera distance scale {dist_scale:.3f}", file=sys.stderr)

cam_obj = bpy.data.objects.get("Camera")
if cam_obj is None:
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

c2w_norm = Matrix(cam["c2w_opengl"])
P_norm = c2w_norm.to_translation()
new_pos = mesh_center + dist_scale * P_norm
c2w_new = c2w_norm.copy()
c2w_new[0][3] = new_pos.x
c2w_new[1][3] = new_pos.y
c2w_new[2][3] = new_pos.z
cam_obj.matrix_world = c2w_new
cam_obj.data.angle_x = cam["fov_x_radians"]
cam_obj.data.clip_start = 0.01
cam_obj.data.clip_end = 1.0e6

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.render.render(write_still=True)
print(f"[demo2] wrote {OUT_PNG}", file=sys.stderr)
