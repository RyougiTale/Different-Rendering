"""Demo 3, step 1: bake the lego mesh into a 256^3 SDF voxel grid.

Run with:
    uv run python demos/03_sdf_spheretracing/01_build_sdf.py

Inputs : data/lego.obj           (export with shared/export_mesh.py first)
Outputs: data/lego_sdf.npz       (sdf grid + bbox + resolution)

We use pysdf (CGAL-style AABB tree) for fast signed-distance queries.
The sign convention varies by library version, so we sanity-check on a known
interior point and flip if needed: final convention = NEGATIVE inside, POSITIVE
outside (the standard SDF convention used by sphere tracers).

Dependencies (install on the 5090):
    uv pip install numpy trimesh pysdf
"""
import numpy as np
import trimesh
from pathlib import Path
from pysdf import SDF

ROOT = Path(__file__).resolve().parent.parent.parent
MESH = ROOT / "data" / "lego.obj"
OUT = ROOT / "data" / "lego_sdf.npz"

RES = 256          # grid resolution per axis
PAD = 0.3          # bbox padding (world units), so rays have a margin


def main():
    mesh = trimesh.load(MESH, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    print(f"mesh: {len(verts)} verts, {len(faces)} faces, "
          f"bbox {verts.min(0)} -> {verts.max(0)}")

    # Normalize the mesh to match the NeRF Synthetic camera frame: cameras
    # orbit the world origin at radius ~4 and expect the subject to fit within
    # extent ~1.5. Many lego.blend files online are at modeling scale (large,
    # off-center, sitting on a ground plane), so we recenter and rescale.
    TARGET_EXTENT = 1.5
    bbox_min, bbox_max = verts.min(0), verts.max(0)
    center = (bbox_min + bbox_max) * 0.5
    extent = (bbox_max - bbox_min).max()
    scale = TARGET_EXTENT / extent
    verts = (verts - center) * scale
    print(f"  normalized: center={center}, scale={scale:.5f}")
    print(f"  new bbox: {verts.min(0)} -> {verts.max(0)}")

    bb_min = verts.min(0) - PAD
    bb_max = verts.max(0) + PAD

    # query points: (RES, RES, RES, 3) in original mesh coords
    xs = np.linspace(bb_min[0], bb_max[0], RES, dtype=np.float32)
    ys = np.linspace(bb_min[1], bb_max[1], RES, dtype=np.float32)
    zs = np.linspace(bb_min[2], bb_max[2], RES, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    f = SDF(verts, faces)
    sdf = f(pts).astype(np.float32)  # (RES^3,)

    # Robust sign check: pick a known-inside point (sample random points,
    # find one for which f.contains() reports True), then verify the
    # SDF library's actual sign convention on that point.
    rng = np.random.default_rng(0)
    span = bb_max - bb_min
    inside_pt = None
    for _ in range(2000):
        cand = bb_min + rng.random(3).astype(np.float32) * span
        if bool(f.contains(cand[None, :])[0]):
            inside_pt = cand[None, :]
            break
    assert inside_pt is not None, "couldn't find a point inside the mesh"
    inside_val = float(f(inside_pt)[0])
    print(f"sample-inside point {inside_pt[0]} -> SDF = {inside_val:+.4f}")
    # standard SDF convention = NEGATIVE inside. flip if library returned positive there.
    if inside_val > 0:
        sdf = -sdf
        print("  flipped sign -> (negative inside, positive outside)")

    sdf = sdf.reshape(RES, RES, RES)
    print(f"sdf range: [{sdf.min():.3f}, {sdf.max():.3f}], "
          f"|interior| voxels = {(sdf < 0).sum()} / {sdf.size}")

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
