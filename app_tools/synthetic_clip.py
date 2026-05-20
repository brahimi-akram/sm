import os
import sys

import cv2
import numpy as np


def make_clip(out_dir, n=12, w=128, h=96, seed=7):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    background = _make_background(w, h)
    shapes = _spawn_shapes(rng, w, h)

    for frame_index in range(n):
        frame = background.copy()

        for shape in shapes:
            _bounce(shape["center"], shape["velocity"], shape["size"], w, h)
            cx, cy = shape["center"].astype(int)
            half_w, half_h = shape["size"]
            top_left = (cx - half_w, cy - half_h)
            bottom_right = (cx + half_w, cy + half_h)
            cv2.rectangle(frame, top_left, bottom_right, shape["color"], thickness=-1)
            cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), thickness=1)
            cv2.putText(
                frame,
                shape["label"],
                (cx - 6, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

        banner_text = f"Frame {frame_index:02d}"
        cv2.putText(
            frame,
            banner_text,
            (8, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(os.path.join(out_dir, f"f_{frame_index:04d}.png"), frame)

    print(f"wrote {n} frames to {out_dir}", file=sys.stderr)


def _make_background(width, height):
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    blue = 90 + 50 * np.sin(xs / 14.0)
    green = 120 + 40 * np.cos((xs + ys) / 21.0)
    red = 140 + 35 * np.sin(ys / 11.0)
    return np.clip(np.dstack([blue, green, red]), 0, 255).astype(np.uint8)


def _spawn_shapes(rng, width, height):
    shapes = []
    for idx in range(4):
        shapes.append({
            "center": np.array(
                [rng.integers(20, width - 20), rng.integers(20, height - 20)],
                dtype=np.float32,
            ),
            "velocity": rng.uniform(-3.0, 3.0, 2).astype(np.float32),
            "size": np.array(
                [rng.integers(18, 30), rng.integers(14, 24)],
                dtype=np.int32,
            ),
            "color": tuple(int(value) for value in rng.integers(40, 245, 3)),
            "label": chr(ord("A") + idx),
        })
    return shapes


def _bounce(position, velocity, size, width, height):
    position += velocity
    half_w, half_h = size[0], size[1]
    if position[0] < half_w or position[0] > width - half_w:
        velocity[0] *= -1
    if position[1] < half_h or position[1] > height - half_h:
        velocity[1] *= -1

