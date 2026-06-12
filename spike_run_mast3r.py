#!/usr/bin/env python3
"""Spike: feed 3 images into MASt3R + sparse global alignment, output GLB."""
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

MAST3R_DIR = os.path.join(os.path.dirname(__file__), "mast3r")
sys.path.insert(0, MAST3R_DIR)
sys.path.insert(0, os.path.join(MAST3R_DIR, "dust3r"))

# Force CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mast3r.utils.path_to_dust3r  # noqa: F401
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.image_pairs import make_pairs
from mast3r.model import AsymmetricMASt3R
from dust3r.demo import set_print_with_timestamp
from dust3r.utils.image import load_images
from dust3r.viz import CAM_COLORS, add_scene_cam, cat_meshes, pts3d_to_trimesh

import trimesh

CKPT = os.path.join(MAST3R_DIR, "checkpoints", "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")
TEST_IMAGES = os.path.join(os.path.dirname(__file__), "test_images")
OUT_GLB = os.path.join(os.path.dirname(__file__), "spike_output.glb")
OUT_PLY = OUT_GLB.replace(".glb", "_pointcloud.ply")


def main():
    set_print_with_timestamp()
    device = "cpu"
    print(f"[spike] device={device}, torch={torch.__version__}")

    print("[spike] loading model...")
    t0 = time.time()
    model = AsymmetricMASt3R.from_pretrained(CKPT).to(device)
    print(f"[spike] model loaded in {time.time() - t0:.1f}s")

    image_files = sorted(
        os.path.join(TEST_IMAGES, f) for f in os.listdir(TEST_IMAGES)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    print(f"[spike] {len(image_files)} images: {[os.path.basename(p) for p in image_files]}")
    assert len(image_files) == 3, "need exactly 3 images"

    print("[spike] loading images (for visualization only)...")
    imgs_loaded = load_images(image_files, size=512, square_ok=True)
    print(f"[spike] loaded {len(imgs_loaded)} images at {imgs_loaded[0]['img'].shape}")

    print("[spike] making pairs...")
    pairs = make_pairs(imgs_loaded, scene_graph="complete", prefilter=None, symmetrize=True)
    print(f"[spike] {len(pairs)} pairs")

    # cache path
    cache_path = os.path.join(tempfile.gettempdir(), "mast3r_spike_cache_" + os.urandom(3).hex())
    if os.path.isdir(cache_path):
        shutil.rmtree(cache_path)
    os.makedirs(cache_path, exist_ok=True)
    print(f"[spike] cache_path: {cache_path}")

    print("[spike] sparse_global_alignment (this will take a while on CPU)...")
    t0 = time.time()
    sparse_ga = sparse_global_alignment(
        image_files,
        pairs,
        cache_path,
        model,
        device=device,
        dtype=torch.float32,
        shared_intrinsics=False,
        subsample=8,
        # optimisation params (kwargs forwarded to sparse_scene_optimizer)
        lr1=0.07,
        niter1=300,
        lr2=0.01,
        niter2=300,
        opt_pp=True,
        opt_depth=True,
        matching_conf_thr=5.0,
    )
    print(f"[spike] alignment done in {time.time() - t0:.1f}s")

    # Extract outputs
    print("[spike] extracting outputs...")
    cams2world = sparse_ga.get_im_poses().detach().cpu().numpy()
    focals = sparse_ga.get_focals().detach().cpu().numpy()
    pps = sparse_ga.get_principal_points().detach().cpu().numpy()
    print(f"[spike] cams2world shape: {cams2world.shape}")
    print(f"[spike] focals: {focals}")
    print(f"[spike] principal points: {pps}")

    # Dense point cloud
    print("[spike] densifying point cloud...")
    pts3d, _, confs = sparse_ga.get_dense_pts3d(clean_depth=True, subsample=8)
    pts3d = [p.detach().cpu().numpy() for p in pts3d]
    confs = [c.detach().cpu().numpy() for c in confs]
    print(f"[spike] pts3d count: {len(pts3d)}, each shape {pts3d[0].shape}")

    imgs_arr = [np.asarray(img["img"]) for img in imgs_loaded]
    print(f"[spike] imgs_arr shapes: {[a.shape for a in imgs_arr]}")

    # If pts3d is flattened (N, 3), reshape to image shape; otherwise assume (H, W, 3)
    H, W = imgs_arr[0].shape[2], imgs_arr[0].shape[3]
    if pts3d[0].ndim == 2:
        pts3d_img = [p.reshape(H, W, 3) for p in pts3d]
        confs_img = [c.reshape(H, W) for c in confs]
    else:
        pts3d_img = pts3d
        confs_img = confs

    # convert imgs_arr to (H, W, 3) for visualization
    imgs_hwc = [a[0].transpose(1, 2, 0) for a in imgs_arr]  # (1,3,H,W) -> (H,W,3)
    # Per-image adaptive threshold: keep top ~30% of points by confidence
    masks = []
    for p, c in zip(pts3d_img, confs_img):
        finite_mask = np.isfinite(p.sum(axis=-1))
        if finite_mask.sum() == 0:
            masks.append(finite_mask)
            continue
        # Use a percentile-based threshold; pick threshold so we keep ~30% of finite pixels
        finite_c = c[finite_mask]
        thr = np.percentile(finite_c, 70)  # keep top 30%
        masks.append(finite_mask & (c >= thr))

    # Build GLB
    print("[spike] building GLB...")
    scene = trimesh.Scene()
    meshes = []
    for i in range(len(imgs_arr)):
        pts3d_i = pts3d_img[i]
        msk_i = masks[i] & np.isfinite(pts3d_i.sum(axis=-1))
        meshes.append(pts3d_to_trimesh(imgs_hwc[i], pts3d_i, msk_i))
    mesh = trimesh.Trimesh(**cat_meshes(meshes))
    scene.add_geometry(mesh)

    # add cameras as visual reference
    for i, pose_c2w in enumerate(cams2world):
        color = CAM_COLORS[i % len(CAM_COLORS)]
        add_scene_cam(scene, pose_c2w, edge_color=color)

    scene.export(OUT_GLB)
    size_mb = os.path.getsize(OUT_GLB) / (1024 * 1024)
    print(f"[spike] GLB saved: {OUT_GLB} ({size_mb:.1f} MB)")

    # Save point cloud as PLY for sanity-check
    all_pts = np.concatenate([p[m] for p, m in zip(pts3d_img, masks)])
    all_col = np.concatenate([img_arr[m] for img_arr, m in zip(imgs_hwc, masks)])
    valid = np.isfinite(all_pts.sum(axis=1))
    pc = trimesh.PointCloud(all_pts[valid], colors=all_col[valid])
    pc.export(OUT_PLY)
    print(f"[spike] point cloud saved: {OUT_PLY} ({len(all_pts[valid])} points)")

    # === Mesh construction ===
    # Strategy: color-saturation filter + statistical outlier removal + ball pivoting
    print("[spike] building clean mesh...")
    import open3d as o3d

    # Step 1: filter by color saturation (drop background / gray points)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts[valid].astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(all_col[valid].astype(np.float64))
    pts_arr = np.asarray(pcd.points)
    cols_arr = np.asarray(pcd.colors)
    gray = cols_arr.mean(axis=1, keepdims=True)
    sat = np.linalg.norm(cols_arr - gray, axis=1)
    sat_mask = sat > np.percentile(sat, 30)  # keep top 70% saturated
    pcd_filt = pcd.select_by_index(np.where(sat_mask)[0])
    print(f"[spike] after color filter: {len(pcd_filt.points)} points")

    # Step 2: statistical outlier removal
    pcd_filt, ind = pcd_filt.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
    print(f"[spike] after outlier removal: {len(pcd_filt.points)} points")

    # Step 3: estimate normals
    pcd_filt.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd_filt.orient_normals_consistent_tangent_plane(k=15)

    # Step 4: ball pivoting surface reconstruction (more robust than Poisson for sparse data)
    radii = [0.03, 0.06, 0.12]
    mesh_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd_filt, o3d.utility.DoubleVector(radii)
    )
    print(f"[spike] Ball-pivoting mesh: {len(mesh_o3d.vertices)} verts, {len(mesh_o3d.triangles)} tris")

    # Remove unconnected components (keep largest)
    triangle_clusters, cluster_n_triangles, cluster_area = (
        mesh_o3d.cluster_connected_triangles()
    )
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    largest_cluster = cluster_n_triangles.argmax()
    keep_mask = triangle_clusters == largest_cluster
    triangles_to_remove = np.where(~keep_mask)[0]
    mesh_o3d.remove_triangles_by_index(triangles_to_remove)
    mesh_o3d.remove_unreferenced_vertices()
    print(f"[spike] After largest-component: {len(mesh_o3d.vertices)} verts, {len(mesh_o3d.triangles)} tris")

    # Export clean mesh
    OUT_MESH = OUT_GLB.replace(".glb", "_mesh.glb")
    OUT_MESH_PLY = OUT_GLB.replace(".glb", "_mesh.ply")

    # Transfer colors from filtered point cloud to mesh via nearest-neighbor
    # (ball pivoting doesn't natively preserve colors per-vertex)
    mesh_verts = np.asarray(mesh_o3d.vertices)
    pcd_tree = o3d.geometry.KDTreeFlann(pcd_filt)
    pcd_colors = np.asarray(pcd_filt.colors)
    mesh_colors = np.zeros((len(mesh_verts), 3))
    for i, v in enumerate(mesh_verts):
        # Use 5-NN and take the most saturated color (preserves dominant face color)
        [k, idx, _] = pcd_tree.search_knn_vector_3d(v, 5)
        cand = pcd_colors[idx]
        # Compute saturation; pick most saturated
        gray = cand.mean(axis=1, keepdims=True)
        sat = np.linalg.norm(cand - gray, axis=1)
        best = cand[sat.argmax()]
        mesh_colors[i] = best
    mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(mesh_colors)

    # Center the mesh at origin for clean viewing
    mesh_center = mesh_o3d.get_center()
    mesh_o3d.translate(-mesh_center)
    mesh_verts_centered = np.asarray(mesh_o3d.vertices)
    mesh_colors_centered = np.asarray(mesh_o3d.vertex_colors)
    print(f"[spike] mesh centered at origin, extent: {(mesh_verts_centered.max(0) - mesh_verts_centered.min(0))}")

    tm_mesh = trimesh.Trimesh(
        vertices=mesh_verts_centered,
        faces=np.asarray(mesh_o3d.triangles),
        vertex_colors=(mesh_colors_centered * 255).astype(np.uint8),
    )
    tm_mesh.export(OUT_MESH)
    tm_mesh.export(OUT_MESH_PLY)
    print(f"[spike] Clean mesh GLB saved: {OUT_MESH} ({os.path.getsize(OUT_MESH)/(1024*1024):.1f} MB)")
    print(f"[spike] Clean mesh PLY saved: {OUT_MESH_PLY} ({os.path.getsize(OUT_MESH_PLY)/(1024*1024):.1f} MB)")

    print("[spike] DONE.")


if __name__ == "__main__":
    main()