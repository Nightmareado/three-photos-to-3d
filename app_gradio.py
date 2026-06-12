#!/usr/bin/env python3
"""Gradio UI for the 3-photos-to-3D reconstruction service.

Run:
    python app_gradio.py            # localhost:7860
    python app_gradio.py --share    # public link
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import gradio as gr

# Re-use the service module
sys.path.insert(0, str(Path(__file__).parent))
from reconstruction_service import reconstruct_3_images


def reconstruct_gradio(img1, img2, img3, output_dir, mesh_format, voxel_length):
    """Gradio entry point: 3 image numpy arrays → GLB path + status text."""
    if img1 is None or img2 is None or img3 is None:
        return None, None, "❌ Please upload 3 images."

    # Save uploaded images to a temp dir
    tmp = tempfile.mkdtemp(prefix="gradio_3photo_")
    paths = []
    for i, img in enumerate([img1, img2, img3]):
        p = os.path.join(tmp, f"input_{i+1}.jpg")
        from PIL import Image
        Image.fromarray(img).save(p, quality=92)
        paths.append(p)

    try:
        result = reconstruct_3_images(
            paths, output_dir=output_dir,
            mesh_format=mesh_format,
            tsdf_voxel_length=float(voxel_length),
            tsdf_sdf_trunc=float(voxel_length) * 4,
        )
    except Exception as e:
        import traceback
        return None, None, f"❌ Reconstruction failed:\n```\n{traceback.format_exc()}\n```"

    status_lines = [
        f"✅ Reconstruction complete in {result['elapsed']:.1f}s",
        "",
        f"**Statistics:**",
        f"- Points in cloud: {result['n_points']:,}",
        f"- Estimated focals: {[round(f, 1) for f in result['focal_lengths']]}",
        f"- Confidence: min={result['confidence_stats']['min']:.3f}, "
        f"mean={result['confidence_stats']['mean']:.3f}, "
        f"p90={result['confidence_stats']['p90']:.3f}, "
        f"p99={result['confidence_stats']['p99']:.3f}",
    ]
    if result.get('mesh_stats'):
        ms = result['mesh_stats']
        status_lines += [
            f"- TSDF mesh: {ms['vertices']:,} V / {ms['triangles']:,} T",
            f"- Mesh extent: {[round(e, 2) for e in ms['extent']]}",
        ]
    status_lines += [
        "",
        f"**Outputs:**",
        f"- Combined GLB: `{result['glb_path']}`",
    ]
    if result.get('mesh_path'):
        status_lines.append(f"- Mesh-only GLB: `{result['mesh_path']}`")
    status_lines.append(f"- PLY: `{result['ply_path']}`")
    status_lines.append(f"- Output dir: `{result['output_dir']}`")

    return result['glb_path'], result.get('mesh_path') or result['glb_path'], "\n".join(status_lines)


def build_ui():
    # Allow the service to return files from ~/.hermes/three_photos_3d_outputs/
    output_dir_default = str(Path.home() / ".hermes" / "three_photos_3d_outputs")

    with gr.Blocks(title="3 Photos → 3D", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 📷 3 Photos → 3D\n"
            "Upload 3 photos of the same scene taken from slightly different angles. "
            "The service reconstructs a colored 3D point cloud using **MASt3R-SfM** "
            "(NaVer Labs, ECCV 2024) and exports it as a **GLB** file you can download.\n\n"
            "**Tips for good results:**\n"
            "- Keep the object static; only the camera moves\n"
            "- ~15-30° rotation between shots works well\n"
            "- Good lighting, minimal motion blur\n"
            "- Avoid transparent/reflective surfaces"
        )

        with gr.Row():
            img1 = gr.Image(label="Photo 1", type="numpy", height=300)
            img2 = gr.Image(label="Photo 2", type="numpy", height=300)
            img3 = gr.Image(label="Photo 3", type="numpy", height=300)

        with gr.Row():
            output_dir = gr.Textbox(
                label="Output directory",
                value=str(Path.home() / ".hermes" / "three_photos_3d_outputs"),
            )

        with gr.Row():
            mesh_format = gr.Radio(
                ["tsdf", "pointcloud", "both"],
                value="tsdf",
                label="Output format (TSDF recommended for cleanest mesh)",
            )
            voxel_length = gr.Slider(
                minimum=0.005, maximum=0.10, value=0.02, step=0.005,
                label="TSDF voxel size (smaller = more detail, slower; try 0.01–0.03)",
            )

        with gr.Row():
            run_btn = gr.Button("🚀 Reconstruct 3D", variant="primary")

        with gr.Row():
            glb_out = gr.File(label="📦 Combined GLB (point cloud + mesh + cameras)", interactive=False)
            mesh_out = gr.File(label="📐 Mesh-only GLB (TSDF watertight)", interactive=False)
            status = gr.Markdown(label="Status")

        run_btn.click(
            fn=reconstruct_gradio,
            inputs=[img1, img2, img3, output_dir, mesh_format, voxel_length],
            outputs=[glb_out, mesh_out, status],
        )

    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="create public Gradio link")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()

    demo = build_ui()
    allowed_paths = [str(Path.home() / ".hermes" / "three_photos_3d_outputs"), tempfile.gettempdir()]
    demo.launch(
        server_name=args.host, server_port=args.port, share=args.share,
        allowed_paths=allowed_paths,
    )