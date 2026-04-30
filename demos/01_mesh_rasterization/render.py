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

# pick or create a camera, set its world matrix from r_0's c2w (OpenGL == Blender)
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
print(f"[demo1] wrote {OUT_PNG}", file=sys.stderr)
