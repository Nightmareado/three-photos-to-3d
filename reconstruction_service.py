#!/usr/bin/env python3
"""3-photos-to-3D reconstruction service.

Loads MASt3R once, exposes a `reconstruct_3_images(image_paths) -> GLB path`
function that callers (Gradio UI / FastAPI / scripts) can use.
"""
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

# Resolve module paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MAST3R_DIR = SCRIPT_DIR / "mast3r"
sys.path.insert(0, str(MAST3R_DIR))
sys.path.insert(0, str(MAST3R_DIR / "dust3r"))

# Force CPU (Intel Mac in this environment)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mast3r.utils.path_to_dust3r  # noqa: F401
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.image_pairs import make_pairs
from mast3r.model import AsymmetricMASt3R
from dust3r.utils.image import load_images

import trimesh

CKPT = str(MAST3R_DIR / "checkpoints" / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")


# ---------------------------------------------------------------------------
# TSDF fusion (mesh densification)
# ---------------------------------------------------------------------------

def tsdf_fuse(depths, Ks, poses_c2w, images_hwc,
              voxel_length=0.02, sdf_trunc=0.08, depth_scale=1000.0):
    """Run TSDF fusion over multiple depth maps → trimesh.

    Args:
        depths: list of (H, W) depth arrays
        Ks: list of (3, 3) intrinsics
        poses_c2w: list of (4, 4) camera-to-world poses (OpenCV convention)
        images_hwc: list of (H, W, 3) RGB in [0, 1]
        voxel_length: TSDF voxel size in scene units
        sdf_trunc: SDF truncation distance in scene units
        depth_scale: scale factor applied to depth before uint16 conversion
    """
    import open3d as o3d
    H, W = depths[0].shape

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for i, (depth, K, pose, img) in enumerate(zip(depths, Ks, poses_c2w, images_hwc)):
        # Validate inputs are finite
        d = np.asarray(depth, dtype=np.float64)
        if not np.isfinite(d).any():
            continue
        d_finite = d[np.isfinite(d)]
        depth_max = float(np.percentile(d_finite, 99) * 1.5)

        depth_scaled = np.ascontiguousarray((d * depth_scale).astype(np.float32))
        depth_o3d = o3d.geometry.Image(depth_scaled)
        color_u8 = np.ascontiguousarray((np.clip(np.asarray(img), 0, 1) * 255).astype(np.uint8))
        color_o3d = o3d.geometry.Image(color_u8)

        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width=W, height=H,
            fx=K[0, 0], fy=K[1, 1],
            cx=K[0, 2], cy=K[1, 2],
        )

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=depth_scale,
            depth_trunc=depth_max,
            convert_rgb_to_intensity=False,
        )

        # Open3D TSDF.integrate expects world-to-camera (extrinsic), so invert
        volume.integrate(rgbd, intrinsic, np.linalg.inv(pose))

    mesh_o3d = volume.extract_triangle_mesh()
    mesh_o3d.compute_vertex_normals()

    verts = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    cols = (np.asarray(mesh_o3d.vertex_colors)[:, :3] * 255).astype(np.uint8) \
        if mesh_o3d.has_vertex_colors() \
        else np.full((len(verts), 3), 200, dtype=np.uint8)

    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=cols)


# ---------------------------------------------------------------------------
# Model singleton
# ---------------------------------------------------------------------------

_model_lock = threading.Lock()
_model = None


def get_model(device="cpu"):
    """Lazy singleton — load MASt3R ViT-Large on first call."""
    global _model
    with _model_lock:
        if _model is None:
            print("[service] loading MASt3R model...")
            t0 = time.time()
            _model = AsymmetricMASt3R.from_pretrained(CKPT).to(device)
            print(f"[service] model loaded in {time.time() - t0:.1f}s")
        return _model


# ---------------------------------------------------------------------------
# Core reconstruction
# ---------------------------------------------------------------------------

def reconstruct_3_images(image_paths, output_dir=None, device="cpu",
                         cleanup_cache=True,
                         mesh_format="tsdf",
                         tsdf_voxel_length=0.02,
                         tsdf_sdf_trunc=0.08):
    """Reconstruct a 3D scene from 3 images.

    Args:
        image_paths: list/tuple of 3 paths to images (jpg/png/heic)
        output_dir: where to write outputs (default: ~/.hermes/three_photos_3d_outputs)
        device: "cpu" or "cuda"
        cleanup_cache: remove temporary MASt3R cache after run
        mesh_format: "pointcloud" (raw colored pts), "tsdf" (TSDF mesh + point cloud),
                     or "both" (write GLB containing both)
        tsdf_voxel_length: TSDF voxel size (smaller = more detail)
        tsdf_sdf_trunc: TSDF SDF truncation distance

    Returns:
        dict with:
            - glb_path: path to the GLB file
            - ply_path: path to the colored point cloud PLY
            - mesh_path: path to TSDF mesh GLB (if mesh_format != "pointcloud")
            - elapsed: total seconds
            - n_points: number of points in cloud
            - focal_lengths: list of 3 estimated focal lengths
            - confidence_stats: dict with min/p50/p90/mean
            - mesh_stats: dict with vertices/triangles/extent (if TSDF ran)
    """
    assert mesh_format in ("pointcloud", "tsdf", "both"), \
        f"mesh_format must be 'pointcloud', 'tsdf', or 'both', got {mesh_format!r}"
    assert len(image_paths) == 3, "need exactly 3 images"
    if output_dir is None:
        output_dir = str(Path.home() / ".hermes" / "three_photos_3d_outputs")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Per-call output prefix
    call_id = time.strftime("%Y%m%d_%H%M%S") + "_" + os.urandom(2).hex()
    out_prefix = Path(output_dir) / call_id
    out_prefix.mkdir(parents=True, exist_ok=True)

    cache_path = Path(tempfile.gettempdir()) / f"mast3r_service_{os.urandom(3).hex()}"
    if cache_path.exists():
        shutil.rmtree(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)

    print(f"[service] cache: {cache_path}")
    print(f"[service] outputs: {out_prefix}")

    t_total = time.time()
    try:
        # 1) load images
        print(f"[service] loading 3 images...")
        imgs_loaded = load_images(list(image_paths), size=512, square_ok=True)
        H, W = imgs_loaded[0]["img"].shape[2], imgs_loaded[0]["img"].shape[3]
        print(f"[service] images at {H}x{W}")

        # 2) make pairs (3 images → 6 ordered pairs)
        pairs = make_pairs(imgs_loaded, scene_graph="complete", prefilter=None, symmetrize=True)
        print(f"[service] {len(pairs)} pairs")

        # 3) sparse global alignment (this is the expensive step)
        print("[service] running MASt3R sparse global alignment...")
        t0 = time.time()
        model = get_model(device=device)
        sparse_ga = sparse_global_alignment(
            list(image_paths),
            pairs,
            str(cache_path),
            model,
            device=device,
            dtype=torch.float32,
            shared_intrinsics=False,
            subsample=8,
            lr1=0.07, niter1=300,
            lr2=0.01, niter2=300,
            opt_pp=True,
            opt_depth=True,
            matching_conf_thr=5.0,
        )
        align_time = time.time() - t0
        print(f"[service] alignment done in {align_time:.1f}s")

        # 4) extract outputs
        cams2world = sparse_ga.get_im_poses().detach().cpu().numpy()
        focals = sparse_ga.get_focals().detach().cpu().numpy().tolist()

        pts3d, _, confs = sparse_ga.get_dense_pts3d(clean_depth=True, subsample=8)
        pts3d = [p.detach().cpu().numpy() for p in pts3d]
        confs = [c.detach().cpu().numpy() for c in confs]

        # Reshape to (H, W, 3) and (H, W)
        pts3d_img = [p.reshape(H, W, 3) for p in pts3d]
        confs_img = [c.reshape(H, W) for c in confs]
        imgs_hwc = [a["img"][0].permute(1, 2, 0).cpu().numpy() for a in imgs_loaded]

        # Confidence statistics
        all_conf = np.concatenate([c.ravel() for c in confs_img])
        conf_stats = {
            "min": float(all_conf.min()),
            "max": float(all_conf.max()),
            "mean": float(all_conf.mean()),
            "p50": float(np.percentile(all_conf, 50)),
            "p90": float(np.percentile(all_conf, 90)),
            "p99": float(np.percentile(all_conf, 99)),
        }

        # Adaptive mask: keep top ~30% by confidence per image
        masks = []
        for p, c in zip(pts3d_img, confs_img):
            finite = np.isfinite(p.sum(axis=-1))
            if finite.sum() == 0:
                masks.append(finite)
                continue
            thr = np.percentile(c[finite], 70)
            masks.append(finite & (c >= thr))

        # 5) build colored point cloud
        all_pts = np.concatenate([p[m] for p, m in zip(pts3d_img, masks)])
        all_col = np.concatenate([img_arr[m] for img_arr, m in zip(imgs_hwc, masks)])
        valid = np.isfinite(all_pts.sum(axis=1))
        all_pts = all_pts[valid]
        all_col = all_col[valid]
        print(f"[service] point cloud: {len(all_pts)} points")

        # 6) build GLB
        from dust3r.viz import CAM_COLORS, add_scene_cam
        scene = trimesh.Scene()
        if mesh_format in ("pointcloud", "both"):
            pc = trimesh.PointCloud(all_pts, colors=(all_col * 255).astype(np.uint8))
            scene.add_geometry(pc, geom_name="point_cloud")
        for i, pose_c2w in enumerate(cams2world):
            color = CAM_COLORS[i % len(CAM_COLORS)]
            add_scene_cam(scene, pose_c2w, edge_color=color)

        # Optional: TSDF mesh
        mesh_path = None
        mesh_stats = None
        if mesh_format in ("tsdf", "both"):
            print("[service] running TSDF fusion for watertight mesh...")
            t0 = time.time()
            # Build per-view depth maps (camera-frame z) and intrinsics
            tsdf_depths, tsdf_Ks, tsdf_imgs = [], [], []
            for i in range(len(pts3d_img)):
                pose_w2c = np.linalg.inv(cams2world[i])
                pts_world = pts3d_img[i].reshape(-1, 3)
                pts_cam = (pose_w2c[:3, :3] @ pts_world.T).T + pose_w2c[:3, 3]
                depth = pts_cam[:, 2].reshape(H, W).astype(np.float64)
                K = np.array([
                    [focals[i], 0, pps[i, 0]],
                    [0, focals[i], pps[i, 1]],
                    [0, 0, 1],
                ], dtype=np.float64)
                tsdf_depths.append(depth)
                tsdf_Ks.append(K)
                tsdf_imgs.append(imgs_hwc[i].astype(np.float64))
            try:
                tsdf_mesh = tsdf_fuse(
                    tsdf_depths, tsdf_Ks, cams2world, tsdf_imgs,
                    voxel_length=tsdf_voxel_length,
                    sdf_trunc=tsdf_sdf_trunc,
                )
                print(f"[service] TSDF done in {time.time() - t0:.1f}s: "
                      f"{len(tsdf_mesh.vertices)} V, {len(tsdf_mesh.faces)} T")
                # Center mesh at origin
                tsdf_mesh.apply_translation(-tsdf_mesh.centroid)
                scene.add_geometry(tsdf_mesh, geom_name="tsdf_mesh")

                # Save mesh-only GLB separately
                mesh_scene = trimesh.Scene()
                mesh_scene.add_geometry(tsdf_mesh)
                mesh_path = str(out_prefix / "mesh.glb")
                mesh_scene.export(mesh_path)
                print(f"[service] mesh GLB: {mesh_path} "
                      f"({os.path.getsize(mesh_path)/(1024*1024):.1f} MB)")
                mesh_stats = {
                    "vertices": len(tsdf_mesh.vertices),
                    "triangles": len(tsdf_mesh.faces),
                    "extent": tsdf_mesh.extents.tolist(),
                }
            except Exception as e:
                import traceback
                print(f"[service] TSDF failed: {e}")
                traceback.print_exc()

        glb_path = str(out_prefix / "reconstruction.glb")
        scene.export(glb_path)
        print(f"[service] GLB: {glb_path} ({os.path.getsize(glb_path)/(1024*1024):.1f} MB)")

        # 7) also save PLY (point cloud only)
        ply_path = str(out_prefix / "reconstruction.ply")
        trimesh.PointCloud(all_pts, colors=(all_col * 255).astype(np.uint8)).export(ply_path)

        elapsed = time.time() - t_total
        print(f"[service] DONE in {elapsed:.1f}s")

        return {
            "glb_path": glb_path,
            "ply_path": ply_path,
            "mesh_path": mesh_path,
            "output_dir": str(out_prefix),
            "elapsed": elapsed,
            "align_time": align_time,
            "n_points": int(len(all_pts)),
            "focal_lengths": focals,
            "confidence_stats": conf_stats,
            "mesh_stats": mesh_stats,
            "image_paths": list(image_paths),
            "mesh_format": mesh_format,
        }

    finally:
        if cleanup_cache and cache_path.exists():
            shutil.rmtree(cache_path, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs=3, help="3 input image paths")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    result = reconstruct_3_images(args.images, output_dir=args.out_dir)
    print("\n=== RESULT ===")
    for k, v in result.items():
        print(f"  {k}: {v}")