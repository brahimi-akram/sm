import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

import codec_suite as codec

from .io_utils import load_frame_set


def make_figure(frames_dir, bin_path, out_png):
    _, frames = load_frame_set(frames_dir)
    with open(bin_path, "rb") as handle:
        blob = handle.read()

    recon_frames, params, records = codec.decode(blob, output_shape=frames[0].shape[:2])

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    grid = GridSpec(4, 6, figure=fig)
    fig.suptitle("Simplified MPEG-4 Pipeline Visualization", fontsize=14)

    _add_original_strip(fig, grid, frames)
    ycbcr = _add_color_panels(fig, grid, frames[0])
    _add_transform_story(fig, grid, ycbcr, params.quality)
    _add_motion_and_reconstruction(fig, grid, frames, recon_frames, params, records)

    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"saved {out_png}")


def _pick_indices(count, limit):
    return np.linspace(0, count - 1, min(count, limit), dtype=int)


def _add_original_strip(fig, grid, frames):
    indices = _pick_indices(len(frames), 4)
    for panel, frame_index in enumerate(indices):
        axis = fig.add_subplot(grid[0, panel])
        axis.imshow(cv2.cvtColor(frames[frame_index], cv2.COLOR_BGR2RGB))
        axis.set_title(f"Original {frame_index}", fontsize=9)
        axis.axis("off")


def _add_color_panels(fig, grid, frame):
    ycbcr = codec.bgr_to_ycbcr(frame)
    labels = [("Y channel", "gray"), ("Cb channel", "coolwarm"), ("Cr channel", "coolwarm")]
    for idx, (title, cmap) in enumerate(labels):
        axis = fig.add_subplot(grid[1, idx])
        axis.imshow(ycbcr[..., idx], cmap=cmap)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    return ycbcr


def _add_transform_story(fig, grid, ycbcr, quality):
    q_luma, _ = codec.make_qtables(quality)
    y_plane = ycbcr[..., 0]
    start_row = (y_plane.shape[0] // 2) - 4
    start_col = (y_plane.shape[1] // 2) - 4
    block = y_plane[start_row:start_row + 8, start_col:start_col + 8].astype(np.float32)

    centered = block - 128.0
    dct_coeffs = cv2.dct(centered)
    quantized = np.round(dct_coeffs / q_luma).astype(np.int16)
    restored = cv2.idct(quantized.astype(np.float32) * q_luma) + 128.0

    panels = [
        ("8x8 block", block, "gray"),
        ("DCT magnitude", np.log1p(np.abs(dct_coeffs)), "viridis"),
        ("Quantized coeffs", quantized, "magma"),
        ("Reconstructed block", restored, "gray"),
        ("Quant matrix", q_luma, "cividis"),
    ]
    for idx, (title, values, cmap) in enumerate(panels):
        axis = fig.add_subplot(grid[2, idx])
        axis.imshow(values, cmap=cmap)
        axis.set_title(title, fontsize=9)
        axis.axis("off")


def _add_motion_and_reconstruction(fig, grid, frames, recon_frames, params, records):
    p_index = next((idx for idx, record in enumerate(records) if record["type"] == "P"), None)
    if p_index is None:
        return

    motion_axis = fig.add_subplot(grid[3, 0:2])
    motion_axis.imshow(cv2.cvtColor(frames[p_index], cv2.COLOR_BGR2RGB))
    vectors = records[p_index]["mv"]
    rows, cols, _ = vectors.shape
    ys = (np.arange(rows) + 0.5) * params.macroblock
    xs = (np.arange(cols) + 0.5) * params.macroblock
    grid_x, grid_y = np.meshgrid(xs, ys)
    motion_axis.quiver(
        grid_x,
        grid_y,
        vectors[..., 1],
        vectors[..., 0],
        color="#fde047",
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.003,
    )
    motion_axis.set_title(f"Motion vectors on P-frame {p_index}", fontsize=9)
    motion_axis.axis("off")

    residual_axis = fig.add_subplot(grid[3, 2:4])
    prev_gray = cv2.cvtColor(recon_frames[p_index - 1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    curr_gray = cv2.cvtColor(recon_frames[p_index], cv2.COLOR_BGR2GRAY).astype(np.int16)
    residual = curr_gray - prev_gray
    image = residual_axis.imshow(residual, cmap="seismic", vmin=-40, vmax=40)
    residual_axis.set_title("Residual map", fontsize=9)
    residual_axis.axis("off")
    fig.colorbar(image, ax=residual_axis, fraction=0.045)

    recon_indices = _pick_indices(len(recon_frames), 2)
    for column, frame_index in enumerate(recon_indices):
        axis = fig.add_subplot(grid[3, 4 + column])
        axis.imshow(cv2.cvtColor(recon_frames[frame_index], cv2.COLOR_BGR2RGB))
        axis.set_title(f"Reconstruction {frame_index}", fontsize=9)
        axis.axis("off")

