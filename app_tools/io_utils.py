import glob
import os
import sys

import cv2


def load_frame_set(folder):
    image_paths = sorted(
        glob.glob(os.path.join(folder, "*.png")) +
        glob.glob(os.path.join(folder, "*.jpg"))
    )
    if not image_paths:
        sys.exit(f"no image frames found in {folder}")

    frames = [cv2.imread(path) for path in image_paths]
    return image_paths, frames


def write_decoded_frames(out_dir, frames):
    os.makedirs(out_dir, exist_ok=True)
    for index, frame in enumerate(frames):
        filename = os.path.join(out_dir, f"rec_{index:04d}.png")
        cv2.imwrite(filename, frame)

