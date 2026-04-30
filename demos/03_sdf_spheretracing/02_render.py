"""Demo 3, step 2: sphere-trace the lego SDF from the shared r_0 camera.

Run with:
    uv run python demos/03_sdf_spheretracing/02_render.py

Inputs : data/lego_sdf.npz, shared/camera_r0.json
Output : outputs/03_sdf_spheretracing.png

Pedagogy: this is the "Mesh-distance representation + sphere tracing" cell —
the textbook example of representation/renderer mathematical compatibility.
Each iteration steps the ray forward by exactly the SDF value (the radius of
the largest sphere we know is empty), so a handful of iterations converges
onto the surface. No fixed step size, no marching-cubes, no rasterization.

Dependencies (install on the 5090):
    uv pip install torch numpy pillow
"""
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
SDF_NPZ = ROOT / "data" / "lego_sdf.npz"
CAM_JSON = ROOT / "shared" / "camera_r0.json"
OUT_PNG = ROOT / "outputs" / "03_sdf_spheretracing.png"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_STEPS = 96
HIT_EPS = 1e-3
T_MAX = 12.0


def load_sdf():
    npz = np.load(SDF_NPZ)
    sdf = torch.from_numpy(npz["sdf"]).to(DEVICE)        # (N, N, N)
    bb_min = torch.from_numpy(npz["bb_min"]).to(DEVICE)  # (3,)
    bb_max = torch.from_numpy(npz["bb_max"]).to(DEVICE)  # (3,)
    return sdf, bb_min, bb_max


def trilinear_sdf(p, sdf, bb_min, bb_max):
    """Sample SDF at points p (..., 3). Outside bbox: return distance-to-bbox
    (a safe lower bound on the true SDF, which keeps sphere tracing efficient
    when starting from far away).
    """
    inside_off = torch.maximum(bb_min - p, p - bb_max)              # (..., 3)
    outside_d = inside_off.clamp(min=0).norm(dim=-1)                 # (...)
    inside = inside_off.max(dim=-1).values <= 0                      # (...)

    # trilinear sample using F.grid_sample (5D path).
    # grid_sample input shape (1, 1, D, H, W); we built sdf as sdf[i,j,k] for
    # (xs[i], ys[j], zs[k]) so axes are (X, Y, Z). grid_sample's grid coords are
    # (x, y, z) where x picks W (last dim), z picks D (first dim) -> we need to
    # permute sdf to (Z, Y, X) so first axis (D) corresponds to z.
    p_clamped = p.clamp(bb_min, bb_max)
    u = (p_clamped - bb_min) / (bb_max - bb_min)         # in [0, 1]
    grid = (2 * u - 1)                                    # in [-1, 1], (..., 3)
    grid_flat = grid.reshape(1, 1, 1, -1, 3)              # (1, 1, 1, P, 3)

    sdf_dhw = sdf.permute(2, 1, 0).contiguous()           # (Z, Y, X) = (D, H, W)
    sdf_in = sdf_dhw.unsqueeze(0).unsqueeze(0)            # (1, 1, D, H, W)
    sampled = F.grid_sample(
        sdf_in, grid_flat, mode="bilinear",
        padding_mode="border", align_corners=True,
    )  # (1, 1, 1, 1, P)
    sampled = sampled.reshape(p.shape[:-1])               # (...)

    return torch.where(inside, sampled, outside_d)


def make_rays(cam):
    """Build (origin, dirs) for every pixel from the c2w (OpenGL convention)."""
    W, H = cam["image_width"], cam["image_height"]
    fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    c2w = torch.tensor(cam["c2w_opengl"], dtype=torch.float32, device=DEVICE)

    i, j = torch.meshgrid(
        torch.arange(W, device=DEVICE, dtype=torch.float32),
        torch.arange(H, device=DEVICE, dtype=torch.float32),
        indexing="xy",
    )  # (H, W)
    # OpenGL camera: +X right, +Y up, looks down -Z
    dirs_cam = torch.stack(
        [(i - cx) / fx, -(j - cy) / fy, -torch.ones_like(i)], dim=-1
    )  # (H, W, 3)
    R = c2w[:3, :3]
    t = c2w[:3, 3]
    dirs = (dirs_cam @ R.T)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    origin = t.expand_as(dirs)
    return origin, dirs


def sphere_trace(origin, dirs, sdf, bb_min, bb_max):
    H, W, _ = dirs.shape
    t = torch.zeros(H, W, device=DEVICE)
    for _ in range(MAX_STEPS):
        p = origin + t.unsqueeze(-1) * dirs
        d = trilinear_sdf(p, sdf, bb_min, bb_max)
        # don't step backwards through the surface; clamp to small positive
        step = d.clamp(min=HIT_EPS * 0.1)
        t = t + step
        if (t > T_MAX).all():
            break
    p_final = origin + t.unsqueeze(-1) * dirs
    d_final = trilinear_sdf(p_final, sdf, bb_min, bb_max)
    hit = (d_final.abs() < HIT_EPS) & (t < T_MAX)
    return p_final, hit


def sdf_normal(p, sdf, bb_min, bb_max, h=2e-3):
    """Central differences on SDF for surface normal."""
    eps = torch.eye(3, device=DEVICE) * h        # (3, 3)
    n = []
    for k in range(3):
        plus = trilinear_sdf(p + eps[k], sdf, bb_min, bb_max)
        minus = trilinear_sdf(p - eps[k], sdf, bb_min, bb_max)
        n.append(plus - minus)
    n = torch.stack(n, dim=-1)                    # (H, W, 3)
    n = n / (n.norm(dim=-1, keepdim=True) + 1e-8)
    return n


def shade(p, n, hit, view_dir):
    """Simple Lambertian + ambient with a key light from upper-right."""
    light_dir = torch.tensor([0.6, 0.7, 0.4], device=DEVICE)
    light_dir = light_dir / light_dir.norm()

    diffuse = (n * light_dir).sum(-1).clamp(min=0.0)            # (H, W)
    ambient = 0.25
    base = torch.tensor([0.85, 0.65, 0.25], device=DEVICE)      # warm yellow (lego-ish)
    rgb = base * (ambient + 0.75 * diffuse).unsqueeze(-1)       # (H, W, 3)

    # rim light along view (subtle)
    rim = (1.0 - (-view_dir * n).sum(-1).clamp(min=0)).pow(3) * 0.15
    rgb = rgb + rim.unsqueeze(-1)

    rgb = rgb.clamp(0, 1)
    bg = torch.ones_like(rgb)                                    # white background
    rgb = torch.where(hit.unsqueeze(-1), rgb, bg)
    alpha = hit.float().unsqueeze(-1)
    return torch.cat([rgb, alpha], dim=-1)


@torch.no_grad()
def main():
    sdf, bb_min, bb_max = load_sdf()
    with open(CAM_JSON) as f:
        cam = json.load(f)
    origin, dirs = make_rays(cam)

    # ---------- diagnostics ----------
    cam_pos = origin[0, 0]
    H, W = origin.shape[:2]
    center_dir = dirs[H // 2, W // 2]
    print(f"sdf grid: {sdf.shape}, range [{sdf.min().item():+.3f}, {sdf.max().item():+.3f}]")
    print(f"sdf bbox: {bb_min.tolist()} -> {bb_max.tolist()}")
    print(f"cam pos:  {cam_pos.tolist()}")
    print(f"cam looks toward (center pixel dir): {center_dir.tolist()}")
    # SDF at the world origin (should be inside or close to the mesh body)
    origin_val = trilinear_sdf(torch.zeros(3, device=DEVICE), sdf, bb_min, bb_max)
    print(f"sdf at world origin: {origin_val.item():+.3f}")
    # ---------------------------------

    p, hit = sphere_trace(origin, dirs, sdf, bb_min, bb_max)
    n = sdf_normal(p, sdf, bb_min, bb_max)
    rgba = shade(p, n, hit, dirs)
    img = (rgba.clamp(0, 1) * 255).byte().cpu().numpy()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGBA").save(OUT_PNG)
    print(f"wrote {OUT_PNG}  (hit ratio: {hit.float().mean().item():.2%})")


if __name__ == "__main__":
    main()
