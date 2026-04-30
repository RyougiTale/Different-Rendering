# Demo 4 — Radiance field (NeRF) + volume rendering

Train a NeRF on the Lego multi-view images, then render the same r_0 viewpoint
the other demos use. This is the classic "radiance field + volume rendering"
cell: continuous density field along each camera ray, integrated by the
emission–absorption equation.

We use **nerfstudio** because it has the simplest CLI and supports the NeRF
Synthetic blender format directly. The model is `nerfacto` (a hash-grid based
radiance field, conceptually a refined Instant-NGP).

## 1. Install (on the 5090)

```bash
# nerfstudio requires PyTorch + tiny-cuda-nn. The cleanest path is their docs;
# minimal sequence with uv:
uv venv .venv-nerf
source .venv-nerf/bin/activate

uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
uv pip install ninja
uv pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
uv pip install nerfstudio
```

If `tiny-cuda-nn` build fails, check the nerfstudio install docs for the
matching CUDA/PyTorch combo. (5090 = sm_120; tiny-cuda-nn must be built with
recent enough CUDA — 12.4+.)

## 2. Train

```bash
ns-train nerfacto \
    --data data/nerf_synthetic/lego \
    --output-dir demos/04_nerf_volume/runs \
    --vis tensorboard \
    --max-num-iterations 30000 \
    blender-data
```

Takes ~20–40 min on a 5090. Watch PSNR climb past 30 dB.

The run config lands in `demos/04_nerf_volume/runs/lego/nerfacto/<timestamp>/config.yml`.

## 3. Render the test set (includes r_0)

```bash
CONFIG=$(ls -td demos/04_nerf_volume/runs/lego/nerfacto/*/config.yml | head -1)

ns-render dataset \
    --load-config "$CONFIG" \
    --output-path demos/04_nerf_volume/test_renders \
    --split test \
    --rendered-output-names rgb
```

This renders all 200 test cameras. The frame for `r_0.png` lands at
`demos/04_nerf_volume/test_renders/test/rgb/00000.png` (nerfstudio sorts by
the image filename, and `r_0` sorts first lexicographically in the test set).

## 4. Copy as the canonical demo output

```bash
cp demos/04_nerf_volume/test_renders/test/rgb/00000.png \
   outputs/04_nerf_volume.png
```
