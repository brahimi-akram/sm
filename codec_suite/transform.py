import cv2
import numpy as np


_BASE_Q_Y = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

_BASE_Q_C = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float32)


def make_qtables(quality):
    quality = max(1, min(100, int(quality)))
    scale = (5000.0 / quality) if quality < 50 else (200.0 - 2.0 * quality)

    def _build(table):
        scaled = np.floor((table * scale + 50.0) / 100.0)
        return np.clip(scaled, 1, 255).astype(np.int32)

    return _build(_BASE_Q_Y), _build(_BASE_Q_C)


def dct_quant_plane(plane, q_table, block):
    centered = plane.astype(np.float32) - 128.0
    return _quantize_blocks(centered, q_table, block)


def dct_quant_residual(residual, q_table, block):
    return _quantize_blocks(residual.astype(np.float32), q_table, block)


def idct_dequant_plane(q_blocks, q_table, block, recentre=True):
    rows, cols = q_blocks.shape[:2]
    restored = np.empty((rows * block, cols * block), dtype=np.float32)

    for block_row in range(rows):
        for block_col in range(cols):
            coeffs = q_blocks[block_row, block_col].astype(np.float32) * q_table
            tile = cv2.idct(coeffs)
            row = block_row * block
            col = block_col * block
            restored[row:row + block, col:col + block] = tile

    if recentre:
        restored += 128.0
    return restored


def _iter_blocks(plane, block_size):
    height, width = plane.shape
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            yield row, col, plane[row:row + block_size, col:col + block_size]


def _quantize_blocks(plane, q_table, block_size):
    rows = plane.shape[0] // block_size
    cols = plane.shape[1] // block_size
    coeffs = np.empty((rows, cols, block_size, block_size), dtype=np.int16)

    for row, col, tile in _iter_blocks(plane, block_size):
        block_row = row // block_size
        block_col = col // block_size
        transformed = cv2.dct(tile.astype(np.float32))
        coeffs[block_row, block_col] = np.round(transformed / q_table).astype(np.int16)

    return coeffs

