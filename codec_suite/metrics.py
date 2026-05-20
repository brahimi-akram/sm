import numpy as np


def psnr(reference, candidate):
    reference = reference.astype(np.float64)
    candidate = candidate.astype(np.float64)
    mse = float(np.mean((reference - candidate) ** 2))
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(255.0) - 10.0 * np.log10(mse)


def frame_breakdown(records):
    intra = sum(1 for record in records if record["type"] == "I")
    predicted = sum(1 for record in records if record["type"] == "P")
    return intra, predicted

