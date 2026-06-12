#!/usr/bin/env python3
"""Spike A step 1: run MASt3R sparse alignment and dump per-view depths, intrinsics, poses to a .npz cache.

Then spike_A_step2_tsdf.py loops fast on TSDF parameter variations.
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

CKPT = str(SCRIPT_DIR / "mast3r" / "checkpoints" / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")
TEST_IMAGES = SCRIPT_DIR / "test_images"
OUT_CACHE = SCRIPT_DIR / "spike_A_cache.npz"


def main():
    print("[step1] loading model...")
    device = "cpu"
    model = AsymmetricMASt3R.from_pretrained(CKPT).to(device)

    image_files = sorted(TEST_IMAGES.glob("*.jpg"))
    print(f"[step1] inputs: {[p.name for p in image_files]}")

    imgs_loaded = load_images([str(p) for p in image_files], size=512, square_ok=True)
    H, W = imgs_loaded[0]["img"].shape[2], imgs_loaded[0]["img"].shape[3]
    pairs = make_pairs(imgs_loaded, scene_graph="complete", prefilter=None, symmetrize=True)

    cache_path = Path(tempfile.gettempdir()) / f"mast3r_spikeA_step1_{os.urandom(3).hex()}"
    cache_path.mkdir(parents=True, exist_ok=True)

    print("[step1] sparse global alignment...")
    t0 = time.time()
    sparse_ga = sparse_global_alignment(
        [str(p) for p in image_files],
        pairs, str(cache_path), model,
        device=device, dtype=torch.float32, shared_intrinsics=False,
        subsample=8, lr1=0.07, niter1=300, lr2=0.01, niter2=300,
        opt_pp=True, opt_depth=True, matching_conf_thr=5.0,
    )
    print(f"[step1] alignment done in {time.time() - t0:.1f}s")

    cams2world = sparse_ga.get_im_poses().detach().cpu().numpy()
    focals = sparse_ga.get_focals().detach().cpu().numpy()
    pps = sparse_ga.get_principal_points().detach().cpu().numpy()

    pts3d, _, confs = sparse_ga.get_dense_pts3d(clean_depth=True, subsample=8)
    pts3d = [p.detach().cpu().numpy() for p in pts3d]
    confs = [c.detach().cpu().numpy() for c in confs]

    depths, Ks, images_hwc = [], [], []
    for i in range(len(pts3d)):
        pts = pts3d[i].reshape(H, W, 3)
        pose_w2c = np.linalg.inv(cams2world[i])
        pts_cam = (pose_w2c[:3, :3] @ pts.reshape(-1, 3).T).T + pose_w2c[:3, 3]
        depth = pts_cam[:, 2].reshape(H, W)
        K = np.array([[focals[i], 0, pps[i, 0]], [0, focals[i], pps[i, 1]], [0, 0, 1]])
        depths.append(depth)
        Ks.append(K)
        img = imgs_loaded[i]["img"][0].permute(1, 2, 0).cpu().numpy()
        images_hwc.append(img)
        print(f"[step1] view {i+1}: depth [{depth.min():.2f}, {depth.max():.2f}], focal {focals[i]:.1f}")

    print(f"[step1] saving cache: {OUT_CACHE}")
    np.savez_compressed(
        OUT_CACHE,
        depths=np.array([d.astype(np.float64) for d in depths], dtype=object),
        Ks=np.array(Ks, dtype=object),
        poses_c2w=np.array(cams2world, dtype=object),
        images_hwc=np.array([img.astype(np.float64) for img in images_hwc], dtype=object),
    )
    print(f"[step1] DONE")


if __name__ == "__main__":
    main()