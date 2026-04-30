# Different-Rendering Demos

Five renders of the **same** Lego bulldozer (NeRF Synthetic dataset), from the
**same** test camera (`r_0`), each using a different (representation, renderer)
pairing. These produce the figure for the course report.

| # | Representation | Renderer | Tool |
|---|---|---|---|
| 1 | Triangle mesh | Rasterization (z-buffer) | Blender Eevee |
| 2 | Triangle mesh | Path tracing | Blender Cycles |
| 3 | SDF (256³ voxel grid) | Sphere tracing | PyTorch (own) |
| 4 | Radiance field | Volume rendering | nerfstudio (`nerfacto`) |
| 5 | 3D Gaussians | Splatting | Official 3DGS |

## Data layout

Place the NeRF Synthetic Lego release at:
```
data/nerf_synthetic/lego/
    transforms_train.json
    transforms_test.json
    transforms_val.json
    train/r_*.png
    test/r_*.png
    val/r_*.png
    lego.blend          # needed for demos 1, 2, 3
```

`lego.blend` is in the original NeRF release zip
(https://drive.google.com/drive/folders/128yBriW1IG_oNqHb44fXEjgvrQp64Hn5).

## Run order

All commands are run from the project root.

### 0. Extract the shared camera pose

```bash
uv run python shared/extract_camera.py
# writes shared/camera_r0.json
```

### 1 + 2. Mesh demos (Blender)

Install Blender 4.x (whatever build runs on your 5090; the system package is
fine — `apt install blender` or download from blender.org). Then:

```bash
blender --background data/nerf_synthetic/lego/lego.blend \
        --python demos/01_mesh_rasterization/render.py

blender --background data/nerf_synthetic/lego/lego.blend \
        --python demos/02_mesh_pathtracing/render.py
```

Outputs: `outputs/01_mesh_rasterization.png`, `outputs/02_mesh_pathtracing.png`.

### 3. SDF + sphere tracing

Step A — export the lego mesh out of `.blend` once:

```bash
blender --background data/nerf_synthetic/lego/lego.blend \
        --python shared/export_mesh.py
# writes data/lego.obj
```

Step B — bake the SDF and render:

```bash
uv pip install numpy trimesh pysdf torch pillow
uv run python demos/03_sdf_spheretracing/01_build_sdf.py   # data/lego_sdf.npz
uv run python demos/03_sdf_spheretracing/02_render.py      # outputs/03_sdf_spheretracing.png
```

### 4. NeRF + volume rendering

See [demos/04_nerf_volume/run.md](demos/04_nerf_volume/run.md). Result lands at
`outputs/04_nerf_volume.png`.

### 5. 3D Gaussians + splatting

See [demos/05_3dgs_splatting/run.md](demos/05_3dgs_splatting/run.md). Result
lands at `outputs/05_3dgs_splatting.png`.

## Final figure

After all five demos finish, `outputs/` will contain five PNGs of the same
view. Drop them into the report side-by-side with the test set's
`data/nerf_synthetic/lego/test/r_0.png` as ground truth.

## Notes on shared assumptions

- All demos render at 800×800 with transparent (or white) background to match
  the NeRF Synthetic convention.
- Demos 1, 2, 3 use the **camera-to-world matrix from `transforms_test.json`**
  for `r_0`. Demos 4 and 5 render their full test set; we just pick `r_0`'s
  output frame.
- Demo 3's SDF is a 256³ voxel grid — visibly less detailed than the mesh.
  That is expected and pedagogically useful: the resolution gap between an
  exact triangle mesh and a sampled distance field is part of the point.
