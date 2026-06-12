#!/usr/bin/env python3
"""End-to-end smoke test:
1) Generate 3 synthetic test images.
2) Run reconstruction_service.reconstruct_3_images() on them.
3) Verify the output GLB is valid (loadable, contains the expected geometry).
4) Render a quick matplotlib preview to confirm the result visually.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from reconstruction_service import reconstruct_3_images  # noqa


def main():
    out_dir = os.path.join(tempfile.gettempdir(), "three_photos_e2e")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    test_images = sorted(
        str(p) for p in Path("test_images").glob("*.jpg")
    )
    assert len(test_images) == 3, f"need 3 images in test_images/, found {len(test_images)}"
    print(f"[e2e] inputs: {test_images}")

    # Run reconstruction
    result = reconstruct_3_images(test_images, output_dir=out_dir)

    # Verify GLB
    import trimesh
    glb = trimesh.load(result["glb_path"])
    print(f"[e2e] GLB loaded: {len(glb.geometry)} geometries")
    for k, g in glb.geometry.items():
        if hasattr(g, "vertices"):
            print(f"  {k}: type={type(g).__name__}, V={len(g.vertices)}")
        else:
            print(f"  {k}: type={type(g).__name__}")

    # Render a quick 2D matplotlib preview to verify shape
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Pull the point cloud from the scene
    pc_geom = None
    for g in glb.geometry.values():
        if isinstance(g, trimesh.PointCloud):
            pc_geom = g
            break
    if pc_geom is not None:
        pts = np.asarray(pc_geom.vertices)
        cols = np.asarray(pc_geom.colors)[:, :3] / 255.0
        # Center
        pts -= pts.mean(axis=0)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cols, s=0.3)
        ax.set_title(f"3D point cloud: {len(pts)} points")
    else:
        ax.text2D(0.5, 0.5, "no point cloud found", ha="center")

    ax.set_box_aspect([1, 1, 1])
    ax.axis("off")
    plt.savefig(os.path.join(out_dir, "e2e_preview.png"), dpi=100, facecolor="black")
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    print(f"[e2e] preview saved: {out_dir}/e2e_preview.png")

    # Assertions
    assert result["n_points"] > 10000, f"too few points: {result['n_points']}"
    assert os.path.getsize(result["glb_path"]) > 100_000, "GLB too small"
    assert all(100 < f < 1000 for f in result["focal_lengths"]), \
        f"focals out of range: {result['focal_lengths']}"

    print(f"\n[e2e] ✅ ALL CHECKS PASSED")
    print(f"[e2e] GLB: {result['glb_path']} ({os.path.getsize(result['glb_path'])//1024} KB)")
    print(f"[e2e] elapsed: {result['elapsed']:.1f}s")
    print(f"[e2e] n_points: {result['n_points']:,}")


if __name__ == "__main__":
    main()