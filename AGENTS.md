# AGENTS.md — guidance for AI agents working on this repo

> **Read this before touching any code.** This file documents the things we already learned the hard way. Most of the "obvious" approaches here are wrong; the right path is non-obvious and was validated end-to-end on this exact machine.

---

## What this repo is

A **3-photo → 3D mesh** MVP. Input: 3 phone photos of the same scene from slightly different angles. Output: a textured GLB file.

**Pipeline (current, validated):**
```
3 photos
  → MASt3R-SfM sparse_global_alignment()  (4-5 min on CPU)
  → Dense point cloud (per-image confidence filtering, top 30%)
  → Per-view depth backprojection (world pts3d → camera-frame depth)
  → Open3D TSDF fusion across N views        (~5 sec)
  → Vertex colors via kdtree NN from MASt3R pts3d
  → GLB export (trimesh — o3d's writer is broken for vertex colors)
```

**Why TSDF, not Poisson/Ball-Pivoting?** Mesh quality from sparse views is dramatically better with TSDF fusion. Poisson fills in "ghost surfaces" in background regions; Ball-Pivoting produces a holey mesh. TSDF integrates per-view depth maps, which is what sparse-view data naturally provides.

---

## Environment (validated, do not re-derive)

- **Host:** Intel i5-8259U, 8GB RAM, macOS 15.7.7
- **No GPU.** CPU-only inference. ~4-5 min MASt3R per 3-image batch.
- **Python:** 3.11.15 (uv-managed)
- **Working dir:** `~/coding-ai/three-photos-to-3d/`
- **Gradio UI:** `0.0.0.0:7860` (LAN-reachable)
- **Static preview server:** `:8765` (Three.js HTML viewer)

**NumPy < 2 is required** for torch 2.2.x compat. Pin it.

---

## Critical pitfalls (these will bite you if you don't know them)

1. **`dust3r` is a submodule INSIDE `mast3r/`.** To import `from dust3r.viz import add_scene_cam`, you need `sys.path.insert(0, "mast3r/dust3r")` after `git clone --recursive`.

2. **`sparse_global_alignment()` signature is `(imgs_paths, pairs_in, cache_path, model, ...)`** — paths, not loaded dicts. Older docs are wrong.

3. **`make_pairs()` no longer takes a `retriever=` kwarg.** Use `make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)`. `scene_graph="complete"` for n≤10 avoids needing faiss.

4. **`add_scene_cam(scene, pose_c2w, edge_color=...)` not `cam_color=`.** Edge color, not face color.

5. **Confidence is in [0, 1], not [0, ∞].** Filter with `c >= np.percentile(c, 70)` (per-image adaptive top-30%), NOT `c > 1.0` (zero points).

6. **`sparse_ga.get_pts3d_colors()` doesn't exist.** Use `get_pts3d()` + your stored `imgs_loaded` for colors. The `dust3r.viz.pts3d_to_trimesh()` helper handles per-pixel color lookup.

7. **TSDF depth must be in camera frame, not world frame.** Recover by inverting pose:
   ```python
   pose_w2c = np.linalg.inv(cams2world[i])
   depth = (pose_w2c[:3,:3] @ pts_world.T + pose_w2c[:3,3])[:,2].reshape(H,W)
   ```

8. **Open3D `Image()` requires C-contiguous float32 arrays.** Use `np.ascontiguousarray(x.astype(np.float32))` before passing depth, or you'll get "Image can only be initialized from c-style buffer".

9. **`o3d.io.write_triangle_mesh` writes broken GLB for vertex-colored meshes.** Symptom: GLB loads with 0 verts. **Fix**: use trimesh:
   ```python
   trimesh.Trimesh(vertices=v, faces=f,
                   vertex_colors=(colors*255).astype(np.uint8)).export('out.glb')
   ```

10. **Gradio 6.x moved `allowed_paths` to `demo.launch()`**, NOT `gr.Blocks()`. Symptom: `InvalidPathError: Cannot move /Users/jixin/.hermes/.../reconstruction.glb to the gradio cache dir`. Set `allowed_paths=[your_output_dir, tempfile.gettempdir()]` on `launch()`.

11. **`import trimesh` inside a function shadows the module-level import** for the WHOLE function. Either keep it at module top, or use a different alias (`import trimesh as _trimesh`) inside the function. This causes `UnboundLocalError` on the first reference.

12. **TSDF voxel_length should be ~2% of scene extent.** For a ~2-unit box: start at `0.02`. Finer `0.01` = 4× verts, 4× GLB size. Coarser `0.05` = 1/4 verts, slightly blocky.

13. **TSDF depth units must match voxel_length units.** MASt3R depth is in arbitrary units. Don't scale depth without also scaling voxel_length.

14. **For mesh color transfer**, kdtree NN dilutes saturated colors (background "white" points dominate). Better: 5-NN + pick the most saturated.

15. **`np.isfinite()` on object-dtype arrays fails.** When loading `.npz` with `allow_pickle=True`, coerce at load: `[x.astype(np.float64) for x in data["key"]]`. Doing it inside the loop doesn't help.

16. **Long-running servers in sandboxed Hermes shell get killed** when you start a new background process or the shell session is GC'd. **Always verify with `lsof -nP -iTCP:7860 -sTCP:LISTEN` and `:8765` and re-launch if empty.**

17. **Cache-then-loop pattern** for expensive multi-minute stages: split into `step1_cache.py` (run once, write `cache/result.npz`) + `step2_loop.py` (load cache, loop over parameter variants in seconds). Saves 20+ minutes when tuning TSDF.

---

## Workflow conventions

### Spike-driven iteration, not slide-driven

- Make a `spike_X.py` that runs end-to-end on minimal input (synthetic if needed)
- Report what it returned
- Iterate
- If a spike is on the right path, **promote its working code into `reconstruction_service.py` and remove the spike**

### Jerry's working style on this project

Jerry has explicitly said: **"你自己决定技术路径 自己尝试 试错 调整 直到给我 mvp"**.

- **Pick the technical path yourself, justify briefly, then execute.** Don't ask 3 rounds of `clarify()`.
- **Show work via spike scripts**, not slides.
- **When Jerry says "粗糙" / "不清晰"**, the problem is usually the algorithm, not parameters. Jump to a different algorithm (Poisson → Ball-Pivoting → TSDF), not parameter tuning.
- **"服务器" vs "终端" question pattern**: when Jerry asks "is X running on the server or terminal?" or "do other devices do the work?" he is asking **where the compute runs**. Answer: "your Mac is the server; other LAN devices are pure thin clients."

### Service verification checklist

When asked "is the service on?" or before demoing:
1. `lsof -nP -iTCP:7860 -sTCP:LISTEN` (Gradio)
2. `lsof -nP -iTCP:8765 -sTCP:LISTEN` (preview server)
3. If empty, restart both with `terminal(background=True, notify_on_complete=False)`

### Output paths

- **Reconstruction outputs go to `~/.hermes/three_photos_3d_outputs/<timestamp>_<hash>/`** (so they survive across runs and are easy to find)
- **Gradio `allowed_paths` must include that path** (see pitfall #10)

### Repo conventions

- **Never commit**: `.venv/`, `mast3r/checkpoints/`, `test_images/`, `*.log`, `cache/`, `*.npz`, `*.jpg/*.jpeg/*.png` (except `preview*.png`, `spike_*.png`)
- **Demo GLB/PLY files <10MB are fine** (lets repo visitors see what the output looks like)
- **Total repo size budget: <50MB**

---

## Performance benchmarks (validated 2026-06, CPU-only Intel i5)

| Stage | Time |
|-------|------|
| MASt3R inference (3 images) | 4-5 min |
| TSDF fusion (all voxel sizes) | ~5 sec |
| Poisson reconstruction | ~2 sec (lower quality) |
| Ball-Pivoting | ~1 sec (lower quality) |
| GLB export via trimesh | <1 sec |
| Gradio UI startup | ~3 sec |

**Apple Silicon (MPS)** expected: MASt3R ~30-60 sec. Set `device = "mps" if torch.backends.mps.is_available() else "cpu"` in the service.
**GPU (A10G/L4)**: MASt3R ~15 sec.

---

## Reference: the working service

- `reconstruction_service.py` — production-ready wrapper. `reconstruct_3_images(paths, output_dir, mesh_format="tsdf", tsdf_voxel=0.02)` returns `{glb_path, ply_path, n_points, focal_lengths}`.
- `app_gradio.py` — Gradio UI on `:7860`
- `e2e_smoketest.py` — end-to-end test that loads the GLB and asserts properties
- `spike_generate_test_images.py` — synthetic test scene (colored box)
- `spike_run_mast3r.py` — original raw MASt3R spike (kept for debugging)
- `spike_A_step1_cache.py` + `spike_A_step2_tsdf.py` — TSDF fusion cache-then-loop pattern
- `preview.html` — Three.js HTML viewer for headless GLB preview
- `mast3r/` — full NaVer checkout (with checkpoints — do NOT re-clone; the dir is in `.gitignore`'s exclusion for `checkpoints/`)

---

## Photo capture advice (for end users)

- Object stays still; only camera moves
- 15-30° rotation between shots (sweet spot for triangulation)
- 50%+ overlap between consecutive shots
- Try to form a triangle around the object, not all on a line
- Avoid pure white / textureless surfaces
- Avoid mirrors, glass, very dark scenes
- Good lighting, no motion blur

---

## Roadmap (don't start before checking with Jerry)

- [ ] VGGT (Meta CVPR 2025) — single forward pass gives camera + depth + point maps. Best paper. But 1B params = CPU too slow.
- [ ] iOS app: snap 3 photos → upload → AR Quick Look preview
- [ ] Texture baking (OpenMVS) for photorealistic UV-mapped textures
- [ ] GPU cloud deployment (RunPod/Lambda)
- [ ] Support 5-10 photos for higher quality
