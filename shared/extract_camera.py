"""Extract the r_0 test camera from NeRF Synthetic transforms_test.json.

Outputs shared/camera_r0.json with c2w matrix, intrinsics, and image size.
All 5 demos read this file so they render the same viewpoint.

NeRF Synthetic convention:
  - transform_matrix is camera-to-world (c2w), OpenGL camera (looks -Z, up +Y, right +X)
  - camera_angle_x is horizontal FoV in radians
  - images are 800x800 with alpha (transparent background)
"""
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "nerf_synthetic" / "lego"
OUT = Path(__file__).resolve().parent / "camera_r0.json"

W = H = 800
FRAME_NAME = "./test/r_0"  # the canonical "front-three-quarter" view of Lego


def main():
    with open(DATA / "transforms_test.json") as f:
        meta = json.load(f)

    fov_x = meta["camera_angle_x"]
    fx = 0.5 * W / math.tan(0.5 * fov_x)
    fy = fx  # square pixels, square image
    cx, cy = W / 2, H / 2

    frame = next(fr for fr in meta["frames"] if fr["file_path"] == FRAME_NAME)
    c2w = frame["transform_matrix"]  # 4x4

    out = {
        "image_width": W,
        "image_height": H,
        "fov_x_radians": fov_x,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "c2w_opengl": c2w,
        "frame_name": FRAME_NAME,
        "ground_truth_image": str(DATA / "test" / "r_0.png"),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {OUT}")
    print(f"  fov_x = {math.degrees(fov_x):.2f} deg, fx = {fx:.2f}")


if __name__ == "__main__":
    main()
