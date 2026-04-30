"""Demo 3, step 1: bake the filtered Lego mesh into a distance grid.

The original .blend file contains large library/template parts. Those are
filtered out by shared/export_mesh.py before data/lego.obj is written. This
script therefore keeps OBJ world coordinates unchanged so the grid aligns with
the shared NeRF Synthetic r_0 camera.

The Lego CAD model is many overlapping, non-watertight shells, so robustly
signing the distance field is brittle. For the course demo we build an unsigned
distance field (UDF) from dense surface samples; the zero set is sufficient for
sphere tracing the visible surface.
"""
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent.parent
MESH = ROOT / "data" / "lego.obj"
OUT = ROOT / "data" / "lego_sdf.npz"

RES = 192
PAD = 0.3
N_SAMPLES = 1_500_000
BATCH_POINTS = 400_000


def main():
    mesh = trimesh.load(MESH, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    print(
        f"mesh: {len(verts)} verts, {len(faces)} faces, "
        f"bbox {verts.min(0)} -> {verts.max(0)}"
    )

    bb_min = verts.min(0) - PAD
    bb_max = verts.max(0) + PAD
    pitch = (bb_max - bb_min).max() / (RES - 1)
    print(f"  world bbox with pad: {bb_min} -> {bb_max}")
    print(f"  grid: pitch={pitch:.5f}, RES={RES}")

    print(f"dense surface sampling ({N_SAMPLES:,} points)...")
    samples, _ = trimesh.sample.sample_surface(mesh, N_SAMPLES)
    print(f"  drew {len(samples):,} surface samples")

    print("building nearest-surface distance field...")
    tree = cKDTree(samples)
    xs = np.linspace(bb_min[0], bb_max[0], RES, dtype=np.float32)
    ys = np.linspace(bb_min[1], bb_max[1], RES, dtype=np.float32)
    zs = np.linspace(bb_min[2], bb_max[2], RES, dtype=np.float32)
    sdf = np.empty((RES, RES, RES), dtype=np.float32)
    sdf_flat = sdf.reshape(-1)
    flat_count = RES * RES * RES

    for start in range(0, flat_count, BATCH_POINTS):
        stop = min(start + BATCH_POINTS, flat_count)
        ids = np.arange(start, stop)
        ix = ids // (RES * RES)
        iy = (ids // RES) % RES
        iz = ids % RES
        points = np.column_stack((xs[ix], ys[iy], zs[iz]))
        dist, _ = tree.query(points, workers=-1)
        sdf_flat[start:stop] = dist.astype(np.float32)
        print(f"  {stop:,}/{flat_count:,} grid points", end="\r")
    print()

    print(f"udf range: [{sdf.min():+.5f}, {sdf.max():+.3f}]")
    np.savez_compressed(
        OUT,
        sdf=sdf,
        bb_min=bb_min.astype(np.float32),
        bb_max=bb_max.astype(np.float32),
        resolution=np.int32(RES),
        pitch=np.float32(pitch),
        signed=np.bool_(False),
    )
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
