import cv2
import numpy as np


def bgr_to_ycbcr(frame_bgr):
    converted = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    return converted[..., [0, 2, 1]]


def ycbcr_to_bgr(frame_ycbcr):
    ycrcb = frame_ycbcr[..., [0, 2, 1]]
    ycrcb = np.clip(ycrcb, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def chroma_down(channel):
    height, width = channel.shape
    even_h = (height // 2) * 2
    even_w = (width // 2) * 2
    clipped = channel[:even_h, :even_w]
    return clipped.reshape(even_h // 2, 2, even_w // 2, 2).mean(axis=(1, 3))


def chroma_up(channel, target_shape):
    height, width = target_shape
    doubled = np.repeat(np.repeat(channel, 2, axis=0), 2, axis=1)
    return doubled[:height, :width]

