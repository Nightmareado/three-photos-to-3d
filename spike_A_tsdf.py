#!/usr/bin/env python3
"""Spike A: TSDF fusion instead of Poisson/Ball-Pivoting.

Instead of fusing dense point clouds (which is fragile for sparse views),
use the per-view DEPTH MAPS from MASt3R + estimated camera poses + intrinsics,
back-project to 3D, and fuse them with Open3D's TSDFVolume.

This is the standard photogrammetry pipeline (KinectFusion-style) and should
produce watertight meshes even from sparse views.
"""
import os
import sys
import time
import tempfile
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR / "mast3r"))
sys.path.insert(0, str(SCRIPT_DIR / "mast3r" / "dust3r"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mast3r.utils.path_to_dust3r  # noqa: F401
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.image_pairs import make_pairs
from mast3r.model import AsymmetricMASt3R
from dust3r.utils.image import load_images

import open3d as o3d
import trimesh

CKPT = str(SCRIPT_DIR / "mast3r" / "checkpoints" / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")
TEST_IMAGES = SCRIPT_DIR / "test_images"


def backproject_depth_to_pointcloud(depth, K, pose_c2w, conf=None):
    """Back-project a depth map to a 3D point cloud in world coordinates.

    Args:
        depth: (H, W) depth values
        K: (3, 3) intrinsics matrix
        pose_c2w: (4, 4) camera-to-world pose
        conf: optional (H, W) confidence for filtering

    Returns:
        points: (N, 3) in world coords
        colors: (N, 3) RGB in [0, 1] (placeholder gray)
    """
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    pts_cam_h = np.concatenate([pts_cam, np.ones((len(pts_cam), 1))], axis=-1)
    pts_world = (pose_c2w @ pts_cam_h.T).T[:, :3]

    # Filter by finite and confidence
    valid = np.isfinite(pts_world).all(axis=1) & np.isfinite(z.ravel())
    if conf is not None:
        # adaptive: keep top 40% by confidence
        thr = np.percentile(conf.ravel()[valid], 60)
        valid = valid & (conf.ravel() >= thr)

    return pts_world[valid]


def tsdf_fuse(depths, Ks, poses_c2w, images_hwc, voxel_length=0.02, sdf_trunc=0.08):
    """Run TSDF fusion over multiple depth maps.

    Args:
        depths: list of (H, W) depth arrays
        Ks: list of (3, 3) intrinsics
        poses_c2w: list of (4, 4) camera-to-world poses
        images_hwc: list of (H, W, 3) RGB images in [0, 1]
        voxel_length: TSDF voxel size (smaller = more detail, slower)
        sdf_trunc: truncation distance

    Returns:
        mesh: trimesh.Trimesh with vertex colors
    """
    H, W = depths[0].shape

    # Estimate scene bounds from all back-projected points
    all_pts = []
    for d, K, p in zip(depths, Ks, poses_c2w):
        pts = backproject_depth_to_pointcloud(d, K, p)
        all_pts.append(pts)
    all_pts = np.concatenate(all_pts, axis=0)
    print(f"[tsdf] {len(all_pts)} back-projected points")

    # Bounding box: use 5-95 percentile to be robust
    mins = np.percentile(all_pts, 2, axis=0)
    maxs = np.percentile(all_pts, 98, axis=0)
    print(f"[tsdf] scene bbox: {mins} → {maxs}")

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for i, (depth, K, pose, img) in enumerate(zip(depths, Ks, poses_c2w, images_hwc)):
        # Convert depth → (H, W) float32 in meters
        # NOTE: MASt3R depth is in ARBITRARY UNITS (the reconstruction is up to scale),
        # but TSDF works on whatever units as long as voxel_length and sdf_trunc match.
        depth_scaled = np.ascontiguousarray((depth * 1000).astype(np.float32))  # scale to mm
        depth_o3d = o3d.geometry.Image(depth_scaled)

        # Color → uint8, must be C-contiguous
        color_u8 = np.ascontiguousarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        color_o3d = o3d.geometry.Image(color_u8)

        # Open3D intrinsics
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width=W, height=H,
            fx=K[0, 0], fy=K[1, 1],
            cx=K[0, 2], cy=K[1, 2],
        )

        # Open3D pose is camera-to-world (same convention as ours)
        # Convert numpy to Open3D
        pose_o3d = o3d.core.Tensor(pose.astype(np.float64))
        intrinsic_o3d = o3d.core.Tensor(intrinsic.intrinsic_matrix.astype(np.float64))

        # RGBD image
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1000.0,
            depth_trunc=depth.max() * 1.5,
            convert_rgb_to_intensity=False,
        )

        volume.integrate(rgbd, intrinsic, np.linalg.inv(pose))
        print(f"[tsdf] integrated view {i+1}/{len(depths)}")

    print("[tsdf] extracting mesh...")
    mesh_o3d = volume.extract_triangle_mesh()
    mesh_o3d.compute_vertex_normals()
    print(f"[tsdf] mesh: {len(mesh_o3d.vertices)} verts, {len(mesh_o3d.triangles)} tris")

    # Convert to trimesh (preserving colors)
    verts = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    if mesh_o3d.has_vertex_colors():
        cols = (np.asarray(mesh_o3d.vertex_colors)[:, :3] * 255).astype(np.uint8)
    else:
        cols = np.full((len(verts), 3), 200, dtype=np.uint8)

    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=cols)


def main():
    print("[spike_A] loading model...")
    device = "cpu"
    model = AsymmetricMASt3R.from_pretrained(CKPT).to(device)

    image_files = sorted(TEST_IMAGES.glob("*.jpg"))
    assert len(image_files) == 3
    print(f"[spike_A] inputs: {[p.name for p in image_files]}")

    imgs_loaded = load_images([str(p) for p in image_files], size=512, square_ok=True)
    H, W = imgs_loaded[0]["img"].shape[2], imgs_loaded[0]["img"].shape[3]
    pairs = make_pairs(imgs_loaded, scene_graph="complete", prefilter=None, symmetrize=True)

    cache_path = Path(tempfile.gettempdir()) / f"mast3r_spikeA_{os.urandom(3).hex()}"
    cache_path.mkdir(parents=True, exist_ok=True)

    print("[spike_A] sparse global alignment...")
    t0 = time.time()
    sparse_ga = sparse_global_alignment(
        [str(p) for p in image_files],
        pairs,
        str(cache_path),
        model,
        device=device, dtype=torch.float32, shared_intrinsics=False,
        subsample=8, lr1=0.07, niter1=300, lr2=0.01, niter2=300,
        opt_pp=True, opt_depth=True, matching_conf_thr=5.0,
    )
    print(f"[spike_A] alignment done in {time.time() - t0:.1f}s")

    # Extract depth + camera params per view
    print("[spike_A] extracting per-view depths + intrinsics + poses...")
    cams2world = sparse_ga.get_im_poses().detach().cpu().numpy()  # (N, 4, 4)
    focals = sparse_ga.get_focals().detach().cpu().numpy()  # (N,)
    pps = sparse_ga.get_principal_points().detach().cpu().numpy()  # (N, 2)

    pts3d, _, confs = sparse_ga.get_dense_pts3d(clean_depth=True, subsample=8)
    pts3d = [p.detach().cpu().numpy() for p in pts3d]
    confs = [c.detach().cpu().numpy() for c in confs]

    # For TSDF we need DEPTH MAPS. MASt3R's pts3d are in WORLD frame; we need to
    # project back to camera frame (or back-project to depth via z-component).
    # Strategy: use pts3d[i] and pose[i] to compute per-pixel depth.
    # Depth at (u,v) for view i = z component of (R_c2w^-1 @ pts3d_world)

    depths = []
    Ks = []
    images_hwc = []
    for i in range(len(pts3d)):
        pts = pts3d[i].reshape(H, W, 3)
        pose_w2c = np.linalg.inv(cams2world[i])

        # Transform world pts → camera frame
        pts_flat = pts.reshape(-1, 3)
        pts_cam = (pose_w2c[:3, :3] @ pts_flat.T).T + pose_w2c[:3, 3]
        depth = pts_cam[:, 2].reshape(H, W)

        # Intrinsics from focal + pp
        K = np.array([
            [focals[i], 0, pps[i, 0]],
            [0, focals[i], pps[i, 1]],
            [0, 0, 1],
        ])

        depths.append(depth)
        Ks.append(K)
        img = imgs_loaded[i]["img"][0].permute(1, 2, 0).cpu().numpy()
        images_hwc.append(img)

    print(f"[spike_A] depths shape per view: {depths[0].shape}, range: [{depths[0].min():.2f}, {depths[0].max():.2f}]")

    # TSDF fusion
    print("[spike_A] running TSDF fusion...")
    t0 = time.time()
    # NOTE: voxel_length and sdf_trunc need to match scene scale.
    # MASt3R depth is in arbitrary units; let's pick a voxel_length that gives
    # a reasonable mesh for a ~2-unit-wide object.
    mesh = tsdf_fuse(
        depths, Ks, cams2world, images_hwc,
        voxel_length=0.02,  # adjust based on depth scale
        sdf_trunc=0.08,
    )
    print(f"[spike_A] TSDF done in {time.time() - t0:.1f}s")

    # Save
    out_glb = SCRIPT_DIR / "spike_A_tsdf.glb"
    out_ply = SCRIPT_DIR / "spike_A_tsdf.ply"
    mesh.export(out_glb)
    mesh.export(out_ply)
    print(f"[spike_A] saved {out_glb} ({os.path.getsize(out_glb)//1024} KB)")
    print(f"[spike_A] saved {out_ply} ({os.path.getsize(out_ply)//1024} KB)")

    # Cleanup
    import shutil
    shutil.rmtree(cache_path, ignore_errors=True)
    print("[spike_A] DONE")


if __name__ == "__main__":
    main()