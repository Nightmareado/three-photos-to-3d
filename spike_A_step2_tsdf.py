#!/usr/bin/env python3
"""Quick standalone TSDF fusion test on cached MASt3R outputs.

Run spike_A_step1_cache.py once (5 min) to dump the data,
then this script loops fast on TSDF parameter variations.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

SCRIPT_DIR = Path(__file__).parent.resolve()
CACHE = SCRIPT_DIR / "spike_A_cache.npz"


def tsdf_fuse(depths, Ks, poses_c2w, images_hwc, voxel_length=0.02, sdf_trunc=0.08):
    H, W = depths[0].shape

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    # Pose for Open3D TSDF integrate is CAMERA-TO-WORLD (i.e. extrinsic), NOT world-to-camera.
    # Our `poses_c2w` from MASt3R IS camera-to-world.
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=W, height=H,
        fx=Ks[0][0, 0], fy=Ks[0][1, 1],
        cx=Ks[0][0, 2], cy=Ks[0][1, 2],
    )

    for i, (depth, K, pose, img) in enumerate(zip(depths, Ks, poses_c2w, images_hwc)):
        depth_scaled = np.ascontiguousarray((depth * 1000).astype(np.float32))
        depth_o3d = o3d.geometry.Image(depth_scaled)
        color_u8 = np.ascontiguousarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        color_o3d = o3d.geometry.Image(color_u8)

        # If intrinsics differ per view, build per-view intrinsic
        intrinsic_i = o3d.camera.PinholeCameraIntrinsic(
            width=W, height=H,
            fx=K[0, 0], fy=K[1, 1],
            cx=K[0, 2], cy=K[1, 2],
        )

        depth_finite = depth[np.isfinite(depth)]
        if len(depth_finite) == 0:
            depth_max = 10.0
        else:
            depth_max = np.percentile(depth_finite, 99) * 1.5
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1000.0,
            depth_trunc=depth_max,
            convert_rgb_to_intensity=False,
        )

        volume.integrate(rgbd, intrinsic_i, np.linalg.inv(pose))
        print(f"[tsdf] view {i+1}/{len(depths)} integrated (depth_max={depth_max:.2f})")

    mesh_o3d = volume.extract_triangle_mesh()
    mesh_o3d.compute_vertex_normals()
    print(f"[tsdf] mesh: {len(mesh_o3d.vertices)} V, {len(mesh_o3d.triangles)} T")

    verts = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    cols = (np.asarray(mesh_o3d.vertex_colors)[:, :3] * 255).astype(np.uint8) \
        if mesh_o3d.has_vertex_colors() \
        else np.full((len(verts), 3), 200, dtype=np.uint8)
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=cols)


def main():
    if not CACHE.exists():
        print(f"[run] cache not found: {CACHE}")
        print(f"[run] first run: python spike_A_step1_cache.py")
        sys.exit(1)

    print(f"[run] loading cache: {CACHE}")
    data = np.load(CACHE, allow_pickle=True)
    depths = [d.astype(np.float64) for d in data["depths"]]
    Ks = [k.astype(np.float64) for k in data["Ks"]]
    poses_c2w = [p.astype(np.float64) for p in data["poses_c2w"]]
    images_hwc = [i.astype(np.float64) for i in data["images_hwc"]]
    print(f"[run] {len(depths)} views, depth range per view:")
    for i, d in enumerate(depths):
        print(f"  view {i+1}: [{d.min():.2f}, {d.max():.2f}], median={np.median(d):.2f}")

    # Try several voxel lengths
    for vl, tr in [(0.02, 0.08), (0.01, 0.04), (0.005, 0.02), (0.05, 0.2)]:
        print(f"\n[run] === voxel={vl}, trunc={tr} ===")
        t0 = time.time()
        try:
            mesh = tsdf_fuse(depths, Ks, poses_c2w, images_hwc, voxel_length=vl, sdf_trunc=tr)
            out = SCRIPT_DIR / f"spike_A_tsdf_v{vl:.3f}_t{tr:.3f}.glb"
            mesh.export(out)
            print(f"[run] DONE in {time.time()-t0:.1f}s -> {out.name} "
                  f"({os.path.getsize(out)//1024} KB, ext={mesh.extents})")
        except Exception as e:
            print(f"[run] FAILED: {e}")


if __name__ == "__main__":
    main()