"""Demo 3, step 1: bake mesh -> 256^3 SDF voxel grid via voxelization + flood fill.

Lego CAD meshes (hundreds of separate brick shells, inconsistent winding,
self-intersecting parts) defeat sign-from-pseudo-normals (pysdf) and
sign-from-winding-number (libigl FWN). We use a purely geometric approach:

  1. Voxelize the (normalized) mesh's triangles into a binary surface grid
  2. Morphologically dilate by SEAL_DILATION_ITERS voxels to seal sub-pitch gaps
  3. Flood fill from a corner -> "outside" region
  4. Solid = (everything not flagged outside) ∪ surface voxels
  5. SDF = signed Euclidean distance via scipy distance_transform_edt

No watertight / consistent-normal assumptions — we only need the mesh to
cover enough of its silhouette that the dilated shell is closed.

Dependencies (install on the 5090):
    uv pip install numpy scipy trimesh
"""
import numpy as np
import trimesh
from pathlib import Path
from scipy.ndimage import binary_dilation, distance_transform_edt, label

ROOT = Path(__file__).resolve().parent.parent.parent
MESH = ROOT / "data" / "lego.obj"
OUT = ROOT / "data" / "lego_sdf.npz"

RES = 256
PAD = 0.3
TARGET_EXTENT = 1.5
SEAL_DILATION_ITERS = 2   # bump to 2 or 3 if flood fill leaks into the interior


def main():
    mesh = trimesh.load(MESH, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    print(f"mesh: {len(verts)} verts, {len(faces)} faces, "
          f"bbox {verts.min(0)} -> {verts.max(0)}")

    bbox_min, bbox_max = verts.min(0), verts.max(0)
    center = (bbox_min + bbox_max) * 0.5
    extent = (bbox_max - bbox_min).max()
    scale = TARGET_EXTENT / extent
    mesh.vertices = (verts - center) * scale
    print(f"  normalized: center={center}, scale={scale:.5f}")
    print(f"  new bbox: {mesh.vertices.min(0)} -> {mesh.vertices.max(0)}")

    bb_min = mesh.vertices.min(0) - PAD
    bb_max = mesh.vertices.max(0) + PAD
    pitch = (bb_max - bb_min).max() / RES
    print(f"  fixed grid: pitch={pitch:.5f}, RES={RES}")

    # Dense surface sampling: trimesh.voxelized()'s subdivide method only
    # tags the voxel containing each subdivided-triangle centroid, which
    # leaves a sparse, leaky surface for Lego CAD meshes. Drawing N uniform
    # samples on the (continuous) mesh surface and binning each into its
    # voxel produces a much thicker, more reliable rasterization.
    N_SAMPLES = 8_000_000
    print(f"dense surface sampling ({N_SAMPLES:,} points)...")
    samples, _ = trimesh.sample.sample_surface(mesh, N_SAMPLES)
    print(f"  drew {len(samples):,} surface samples")

    idx = np.floor((samples - bb_min) / pitch).astype(int)
    valid = ((idx >= 0) & (idx < RES)).all(axis=1)
    idx = idx[valid]
    grid = np.zeros((RES, RES, RES), dtype=bool)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    print(f"  unique surface voxels: {grid.sum():,}")

    print(f"sealing surface (dilation iters={SEAL_DILATION_ITERS}) and flood-filling...")
    sealed = binary_dilation(grid, iterations=SEAL_DILATION_ITERS)
    labels, n_comp = label(~sealed)
    outside_lbl = labels[0, 0, 0]
    solid = (labels != outside_lbl) | sealed
    print(f"  components in non-surface space: {n_comp}, outside-label={outside_lbl}")
    print(f"  solid voxels: {solid.sum():,} ({solid.mean()*100:.2f}%)")

    print("computing distance transforms...")
    dist_outside = distance_transform_edt(~solid) * pitch
    dist_inside = distance_transform_edt(solid) * pitch
    sdf = (dist_outside - dist_inside).astype(np.float32)

    print(f"sdf range: [{sdf.min():+.3f}, {sdf.max():+.3f}]")
    print(f"interior (sdf<0): {(sdf < 0).sum():,} / {sdf.size:,} "
          f"({(sdf < 0).mean()*100:.2f}%)")
    if (sdf < 0).mean() < 0.01:
        print("WARNING: interior fraction <1% — flood fill probably leaked. "
              "Try raising SEAL_DILATION_ITERS to 2 or 3 in this script and re-run.")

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
