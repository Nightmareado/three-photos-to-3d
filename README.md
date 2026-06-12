# 3 Photos → 3D

**MVP**: take 3 photos of the same scene from slightly different angles, get a textured 3D mesh back.

Built for speed of iteration over polish. Pipeline: **MASt3R-SfM** (multi-view 3D reconstruction from NaVer) → **TSDF fusion** (clean watertight mesh) → **GLB** (viewable in any 3D viewer, AR-ready).

## How it works

```
3 photos ─▶ MASt3R ─▶ dense point cloud + camera poses
                │
                ▼
          TSDF fusion ─▶ watertight mesh + vertex colors
                │
                ▼
              GLB file (preview / download)
```

**Why 3 photos?** SfM needs at least 2 views for triangulation; 3 gives enough constraints for reliable camera pose recovery while staying trivial for the user to capture (walk a few steps, snap 3 frames). More photos = better quality, but 3 is the **minimum useful** for an MVP.

**Why MASt3R?** End-to-end transformer that directly regresses dense 3D from image pairs/triplets. No SIFT/ORB matching, no manual intrinsics, no COLMAP pipeline. CVPR 2024 best paper.

**Why TSDF?** Poisson / ball-pivoting surface reconstruction from sparse point clouds gives noisy "balloon" meshes. TSDF fusion is robust to outliers and produces clean watertight surfaces.

## Quick start

### 1. Clone with submodules
```bash
git clone --recursive https://github.com/Nightmareado/three-photos-to-3d.git
cd three-photos-to-3d
```

### 2. Set up Python env
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# MASt3R submodule
cd mast3r
pip install -r requirements.txt
python -m pip install -e .
cd ..
```

### 3. Download MASt3R checkpoint (~2.6 GB)
The first run will auto-download to `mast3r/checkpoints/`. Or grab manually:
```bash
mkdir -p mast3r/checkpoints
# Follow https://github.com/naver/mast3r#model-zoo
```

### 4. Run the UI
```bash
source .venv/bin/activate
python app_gradio.py --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` (or `:7860` from any device on your LAN — the server is `0.0.0.0`-bound).

### 5. Or use the API directly
```python
from reconstruction_service import reconstruct_3_images

result = reconstruct_3_images(
    paths=["photo1.jpg", "photo2.jpg", "photo3.jpg"],
    output_dir="outputs/",
    mesh_format="tsdf",        # "tsdf" | "pointcloud" | "both"
    tsdf_voxel=0.02,           # smaller = finer mesh, longer compute
)
print(result["glb_path"])
```

## Performance

On a CPU-only Intel i5-8259U / 8GB RAM:
- **MASt3R inference**: ~4–5 min / 3 photos
- **TSDF fusion**: ~5 sec

On Apple Silicon (M1/M2/M3) with `torch.backends.mps.is_available()` set, expect ~30–60 sec for MASt3R.

On a GPU (A10G/L4 etc.), MASt3R runs in ~15 sec.

## Configuration knobs

- **`mesh_format`**: `"tsdf"` (default, clean mesh) / `"pointcloud"` (raw MASt3R output) / `"both"`
- **`tsdf_voxel`**: TSDF voxel size in scene units. `0.05` = coarse / fast, `0.02` = balanced, `0.01` = fine / slow / big GLB
- **Image size**: MASt3R auto-resizes to 512px on the long side. Original aspect ratio preserved.

## Project layout

```
.
├── app_gradio.py              # Gradio web UI (port 7860)
├── reconstruction_service.py  # Core API: 3 images → GLB
├── e2e_smoketest.py           # End-to-end test with synthetic box scene
├── spike_run_mast3r.py        # Original MASt3R spike (kept for reference)
├── spike_A_step1_cache.py     # Cache MASt3R output to disk
├── spike_A_step2_tsdf.py      # TSDF mesh generation from cache
├── spike_generate_test_images.py  # Make synthetic test scene
├── preview.html               # Three.js GLB viewer (for spike outputs)
├── preview_best.glb           # Demo mesh (TSDF, voxel=0.02)
├── spike_mesh_preview.png     # Screenshot of the demo mesh
├── mast3r/                    # NaVer MASt3R submodule
├── requirements.txt
└── README.md
```

## Known limitations (MVP scope)

- **CPU inference is slow.** ~5 min per reconstruction. GPU strongly recommended for production.
- **3 photos is the floor.** Quality scales with input. 5–10 photos with ~60% overlap = dramatically better.
- **Textureless / reflective / transparent surfaces fail.** Standard SfM caveat.
- **No texture baking yet.** Vertex colors only. Photorealistic UV-mapped textures need an MVS-texturing pass.
- **No real-time preview.** Each reconstruction is a batch job.

## What's next (roadmap)

- [ ] Switch to VGGT (Meta CVPR 2025) when a CPU-friendly build lands
- [ ] iOS app: snap 3 photos → upload → AR Quick Look preview
- [ ] Texture baking (OpenMVS)
- [ ] GPU cloud deployment (RunPod/Lambda)

## License

TBD
