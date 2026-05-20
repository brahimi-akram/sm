import numpy as np


def three_step_search(current, reference, mb, search):
    height, width = current.shape
    rows = height // mb
    cols = width // mb
    padded_reference = np.pad(reference, search, mode="edge")
    motion = np.zeros((rows, cols, 2), dtype=np.int16)

    for block_row in range(rows):
        for block_col in range(cols):
            top = block_row * mb
            left = block_col * mb
            current_block = current[top:top + mb, left:left + mb]

            best_y = 0
            best_x = 0
            best_cost = _sad(current_block, _reference_block(padded_reference, top, left, mb, search))
            step = max(1, search // 2)

            while step >= 1:
                center_y = best_y
                center_x = best_x
                for delta_y in (center_y - step, center_y, center_y + step):
                    for delta_x in (center_x - step, center_x, center_x + step):
                        if abs(delta_y) > search or abs(delta_x) > search:
                            continue
                        candidate = _reference_block(
                            padded_reference,
                            top + delta_y,
                            left + delta_x,
                            mb,
                            search,
                        )
                        cost = _sad(current_block, candidate)
                        if cost < best_cost:
                            best_cost = cost
                            best_y = delta_y
                            best_x = delta_x
                step //= 2

            motion[block_row, block_col] = (best_y, best_x)

    return motion


def motion_compensate(reference, vectors, mb):
    height, width = reference.shape
    pad = int(np.max(np.abs(vectors))) if vectors.size else 0
    padded_reference = np.pad(reference, pad, mode="edge")
    prediction = np.zeros((height, width), dtype=reference.dtype)

    for block_row in range(vectors.shape[0]):
        for block_col in range(vectors.shape[1]):
            delta_y, delta_x = vectors[block_row, block_col]
            top = block_row * mb
            left = block_col * mb
            prediction[top:top + mb, left:left + mb] = padded_reference[
                top + delta_y + pad:top + delta_y + pad + mb,
                left + delta_x + pad:left + delta_x + pad + mb,
            ]

    return prediction


def _sad(left, right):
    return int(np.abs(left.astype(np.int32) - right.astype(np.int32)).sum())


def _reference_block(padded_reference, top, left, size, border):
    return padded_reference[top + border:top + border + size, left + border:left + border + size]

