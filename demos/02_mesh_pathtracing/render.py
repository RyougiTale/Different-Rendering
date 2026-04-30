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
from mathutils import Matrix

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

cam_obj = bpy.data.objects.get("Camera")
if cam_obj is None:
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj
cam_obj.matrix_world = Matrix(cam["c2w_opengl"])
cam_obj.data.angle_x = cam["fov_x_radians"]

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.render.render(write_still=True)
print(f"[demo2] wrote {OUT_PNG}", file=sys.stderr)
