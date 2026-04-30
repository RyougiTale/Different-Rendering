param(
    [string]$Blender = "blender",
    [switch]$SkipBlender,
    [switch]$SkipSdf
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Test-CommandOrPath {
    param([string]$NameOrPath)
    if (Test-Path $NameOrPath) { return $true }
    return [bool](Get-Command $NameOrPath -ErrorAction SilentlyContinue)
}

function Run-Step {
    param(
        [string]$Title,
        [scriptblock]$Command
    )
    Write-Host "`n==> $Title" -ForegroundColor Cyan
    & $Command
}

New-Item -ItemType Directory -Force -Path "outputs" | Out-Null

Run-Step "Extract shared r_0 camera" {
    python "shared/extract_camera.py"
}

if (-not $SkipBlender) {
    if (-not (Test-CommandOrPath $Blender)) {
        Write-Warning "Blender not found. Install Blender 4.x or pass -Blender 'C:\Path\To\blender.exe'. Skipping demos 1, 2 and OBJ export."
    } elseif (-not (Test-Path "data/nerf_synthetic/lego/lego.blend")) {
        Write-Warning "Missing data/nerf_synthetic/lego/lego.blend. Skipping Blender demos and OBJ export."
    } else {
        Run-Step "Demo 1: mesh rasterization" {
            & $Blender --background "data/nerf_synthetic/lego/lego.blend" --python "demos/01_mesh_rasterization/render.py"
        }
        Run-Step "Demo 2: mesh path tracing" {
            & $Blender --background "data/nerf_synthetic/lego/lego.blend" --python "demos/02_mesh_pathtracing/render.py"
        }
        Run-Step "Export mesh for SDF demo" {
            & $Blender --background "data/nerf_synthetic/lego/lego.blend" --python "shared/export_mesh.py"
        }
    }
}

if (-not $SkipSdf) {
    if (-not (Test-Path "data/lego.obj")) {
        Write-Warning "Missing data/lego.obj. Run the Blender export step before demo 3."
    } else {
        Run-Step "Demo 3A: build SDF grid" {
            python "demos/03_sdf_spheretracing/01_build_sdf.py"
        }
        Run-Step "Demo 3B: sphere trace SDF" {
            python "demos/03_sdf_spheretracing/02_render.py"
        }
    }
}

Write-Host "`nExpected required outputs:" -ForegroundColor Green
@(
    "outputs/01_mesh_rasterization.png",
    "outputs/02_mesh_pathtracing.png",
    "outputs/03_sdf_spheretracing.png",
    "outputs/04_nerf_volume.png",
    "outputs/05_3dgs_splatting.png"
) | ForEach-Object {
    if (Test-Path $_) {
        Write-Host "  OK      $_"
    } else {
        Write-Host "  MISSING $_"
    }
}

Write-Host "`nDemos 4 and 5 are long training jobs; follow demos/04_nerf_volume/run.md and demos/05_3dgs_splatting/run.md, then copy their r_0 renders into outputs/."
