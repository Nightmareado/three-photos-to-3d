#!/usr/bin/env python3
"""Generate 3 synthetic test images (same scene, slight angle variation) by
rendering a textured 3D box from 3 camera positions.

This is a STAND-IN for real photos. It lets us verify the MASt3R pipeline
without depending on real captured images.
"""
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def project(points3d, K, R, t):
    """Project 3D points to 2D using pinhole camera."""
    # points3d: (N, 3) in world coords
    # K: (3, 3) intrinsics, R: (3, 3), t: (3,)
    pts_cam = (R @ points3d.T).T + t  # (N, 3)
    pts_img = (K @ pts_cam.T).T  # (N, 3)
    pts_img = pts_img[:, :2] / pts_img[:, 2:3]
    return pts_img


def render_box_view(image_w, image_h, fx, fy, cx, cy, R, t,
                    box_size=2.0, face_colors=None):
    """Render a 3D box (6 colored faces) as a 2D image.

    R: world-to-camera rotation (3x3)
    t: world-to-camera translation (3,)
    """
    if face_colors is None:
        face_colors = [
            (220, 60, 60),    # +X red
            (60, 220, 60),    # -X green
            (60, 100, 220),   # +Y blue
            (220, 220, 60),   # -Y yellow
            (220, 60, 220),   # +Z magenta
            (60, 220, 220),   # -Z cyan
        ]

    s = box_size / 2.0
    # 6 faces, each a quad (4 corners)
    faces = [
        # +X
        ([(s, -s, -s), (s, s, -s), (s, s, s), (s, -s, s)], face_colors[0]),
        # -X
        ([(-s, -s, s), (-s, s, s), (-s, s, -s), (-s, -s, -s)], face_colors[1]),
        # +Y
        ([(-s, s, -s), (-s, s, s), (s, s, s), (s, s, -s)], face_colors[2]),
        # -Y
        ([(-s, -s, s), (-s, -s, -s), (s, -s, -s), (s, -s, s)], face_colors[3]),
        # +Z
        ([(-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s)], face_colors[4]),
        # -Z
        ([(s, -s, -s), (-s, -s, -s), (-s, s, -s), (s, s, -s)], face_colors[5]),
    ]

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ], dtype=np.float64)

    # Painter's algorithm: sort faces by depth (z of camera-space centroid)
    face_data = []
    for corners, color in faces:
        corners_arr = np.array(corners, dtype=np.float64)
        proj = project(corners_arr, K, R, t)
        cam_centroid_z = np.mean([(R @ c + t)[2] for c in corners])
        face_data.append((cam_centroid_z, proj, color))

    # Sort back-to-front (smaller z = farther in OpenCV camera frame; larger = closer)
    face_data.sort(key=lambda x: -x[0])

    img = Image.new("RGB", (image_w, image_h), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    for z, proj, color in face_data:
        poly = [tuple(p) for p in proj]
        # Clip to image
        poly_clipped = [(max(0, min(image_w - 1, x)), max(0, min(image_h - 1, y))) for x, y in poly]
        draw.polygon(poly_clipped, fill=color, outline=(40, 40, 40))
        # Add a face label for debugging
        cxv = sum(p[0] for p in poly) / 4
        cyv = sum(p[1] for p in poly) / 4
        if 0 <= cxv < image_w and 0 <= cyv < image_h:
            try:
                draw.text((cxv - 6, cyv - 6), ".", fill=(0, 0, 0))
            except Exception:
                pass

    return img


def camera_look_at(eye, target, up=np.array([0, 0, 1])):
    """Compute world-to-camera rotation so camera looks at target from eye."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        # Up is parallel to forward; use a different up
        up = np.array([0, 1, 0])
        right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    new_up = np.cross(right, forward)
    # Camera frame: x=right, y=up, z=-forward (OpenCV convention)
    R_w2c = np.stack([right, new_up, -forward], axis=0)
    t_w2c = -R_w2c @ eye
    return R_w2c, t_w2c


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "test_images")
    os.makedirs(out_dir, exist_ok=True)

    W, H = 512, 384
    fx = fy = 500.0
    cx, cy = W / 2.0, H / 2.0

    target = np.array([0.0, 0.0, 0.0])
    distance = 6.0

    # 3 cameras on a small arc around the target, looking at center
    camera_poses = []
    for i, (yaw_deg, pitch_deg) in enumerate([(0, 0), (-20, 8), (-40, -5)]):
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        eye = np.array([
            distance * math.sin(yaw),
            distance * math.sin(pitch),
            distance * math.cos(yaw) * math.cos(pitch),
        ])
        R, t = camera_look_at(eye, target)
        camera_poses.append((R, t))

        img = render_box_view(W, H, fx, fy, cx, cy, R, t)
        out_path = os.path.join(out_dir, f"view_{i+1}.jpg")
        img.save(out_path, quality=92)
        print(f"Saved {out_path} (camera at {eye})")

    print(f"\nGenerated 3 test images in {out_dir}")
    print("Use them with MASt3R to verify the pipeline produces a 3D model.")


if __name__ == "__main__":
    main()