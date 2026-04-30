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
sys.path.insert(0, str(ROOT))
from shared.blender_lego_scene import hide_non_lego_meshes, scene_bbox

with open(CAM_JSON) as f:
    cam = json.load(f)

scene = bpy.context.scene
scene.render.engine = "CYCLES"

# Prefer GPU on RTX cards, but fall back to CPU so the demo still runs on
# machines without OptiX/CUDA configured.
prefs = bpy.context.preferences.addons["cycles"].preferences
gpu_enabled = False
for device_type in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = device_type
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type != "CPU"
        gpu_enabled = any(device.use for device in prefs.devices)
        if gpu_enabled:
            scene.cycles.device = "GPU"
            print(f"[demo2] using {device_type} GPU rendering", file=sys.stderr)
            break
    except TypeError:
        pass
if not gpu_enabled:
    scene.cycles.device = "CPU"
    print("[demo2] no OptiX/CUDA device found; using CPU rendering", file=sys.stderr)

scene.cycles.samples = 512
scene.cycles.use_denoising = True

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
    f"[demo2] kept {len(lego_objs)} lego mesh instances, skipped {len(skipped_objs)} templates; "
    f"bbox {tuple(bb_min)} -> {tuple(bb_max)}, center {tuple(mesh_center)}, extent {mesh_extent:.3f}",
    file=sys.stderr,
)

cam_obj = bpy.data.objects.get("Camera")
if cam_obj is None:
    cam_data = bpy.data.cameras.new("Camera")
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

cam_obj.matrix_world = Matrix(cam["c2w_opengl"])
cam_obj.data.angle_x = cam["fov_x_radians"]
cam_obj.data.clip_start = 0.01
cam_obj.data.clip_end = 1.0e6

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.render.render(write_still=True)
print(f"[demo2] wrote {OUT_PNG}", file=sys.stderr)
