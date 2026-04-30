# Demo 5 — 3D Gaussians + splatting

Optimize a set of anisotropic 3D Gaussians from the multi-view images, then
splat them to render the r_0 viewpoint. This is the "analytic 2D projection +
front-to-back alpha blending" cell — no ray marching, no integration along
rays.

We use the **official Inria 3DGS** implementation since its NeRF-Synthetic
support is built in (`scene/__init__.py` auto-detects `transforms_*.json`).

## 1. Install (on the 5090)

```bash
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting \
    demos/05_3dgs_splatting/3dgs
cd demos/05_3dgs_splatting/3dgs

uv venv .venv-3dgs
source .venv-3dgs/bin/activate

uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
uv pip install plyfile tqdm
uv pip install ./submodules/diff-gaussian-rasterization
uv pip install ./submodules/simple-knn
uv pip install ./submodules/fused-ssim   # newer 3DGS fork only — skip if missing
```

## 2. Train

```bash
cd demos/05_3dgs_splatting/3dgs
python train.py \
    -s ../../../data/nerf_synthetic/lego \
    -m ../runs/lego \
    --eval \
    --white_background
```

Takes ~20–30 min on a 5090. The flag `--white_background` matches the
ground-truth render compositing of the synthetic dataset.

## 3. Render every test camera (includes r_0)

```bash
python render.py -m ../runs/lego --skip_train
```

Outputs land at `demos/05_3dgs_splatting/runs/lego/test/ours_30000/renders/`.
The 3DGS reader walks `transforms_test.json` in JSON order, so frame 0
corresponds to the first entry in that file — verify by `head` on the json.
For NeRF Synthetic Lego, `r_0` is the first frame, so `00000.png` is r_0.

## 4. Copy as the canonical demo output

```bash
cp demos/05_3dgs_splatting/runs/lego/test/ours_30000/renders/00000.png \
   outputs/05_3dgs_splatting.png
```
