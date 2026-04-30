"""Demo 3, step 1: bake the lego mesh into a 256^3 SDF voxel grid.

Run with:
    python3 demos/03_sdf_spheretracing/01_build_sdf.py

Inputs : data/lego.obj           (export with shared/export_mesh.py first)
Outputs: data/lego_sdf.npz       (sdf grid + bbox + resolution)

We use libigl's `signed_distance` with the **fast winding number** sign type
(Barill et al. 2018). The Lego mesh is hundreds of separate brick shells —
not a watertight solid — so pseudo-normal-based libraries like pysdf give
unreliable interior values (only the brick wall thickness counts as
"inside"). Fast winding number is a global integral robust to multi-shell
and non-watertight inputs.

We also normalize the mesh: center to origin and scale to extent ~1.5,
matching the NeRF Synthetic Lego coordinate frame so the test camera poses
in transforms_test.json render the right view.

Dependencies (install on the 5090):
    uv pip install numpy trimesh libigl
"""
import numpy as np
import trimesh
import igl
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MESH = ROOT / "data" / "lego.obj"
OUT = ROOT / "data" / "lego_sdf.npz"

RES = 256             # grid resolution per axis
PAD = 0.3             # bbox padding (world units), so rays have a margin
TARGET_EXTENT = 1.5   # match the NeRF Synthetic Lego scale


def main():
    mesh = trimesh.load(MESH, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)   # newer libigl binding wants int64
    print(f"mesh: {len(verts)} verts, {len(faces)} faces, "
          f"bbox {verts.min(0)} -> {verts.max(0)}")

    bbox_min, bbox_max = verts.min(0), verts.max(0)
    center = (bbox_min + bbox_max) * 0.5
    extent = (bbox_max - bbox_min).max()
    scale = TARGET_EXTENT / extent
    verts = (verts - center) * scale
    print(f"  normalized: center={center}, scale={scale:.5f}")
    print(f"  new bbox: {verts.min(0)} -> {verts.max(0)}")

    bb_min = verts.min(0) - PAD
    bb_max = verts.max(0) + PAD

    xs = np.linspace(bb_min[0], bb_max[0], RES, dtype=np.float64)
    ys = np.linspace(bb_min[1], bb_max[1], RES, dtype=np.float64)
    zs = np.linspace(bb_min[2], bb_max[2], RES, dtype=np.float64)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    # Newer libigl bindings expose the sign_type as an enum (not an int).
    try:
        sign_fast_wn = igl.SignedDistanceType.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER
    except AttributeError:
        sign_fast_wn = igl.pyigl_core.SignedDistanceType.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER

    print(f"computing SDF for {pts.shape[0]:,} points (fast winding number)...")
    result = igl.signed_distance(pts, verts, faces, sign_type=sign_fast_wn)
    # newer binding always returns (S, I, C, N); older returns (S, I, C)
    sdf = np.asarray(result[0], dtype=np.float32).reshape(RES, RES, RES)

    interior_frac = float((sdf < 0).mean())
    print(f"sdf range: [{sdf.min():+.3f}, {sdf.max():+.3f}]")
    print(f"interior: {(sdf < 0).sum():,} / {sdf.size:,} voxels "
          f"({interior_frac * 100:.2f}%)")

    np.savez_compressed(
        OUT,
        sdf=sdf,
        bb_min=bb_min.astype(np.float32),
        bb_max=bb_max.astype(np.float32),
        resolution=np.int32(RES),
    )
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
