import numpy as np

from .bitstream import pack_bitstream, unpack_bitstream
from .colorspace import bgr_to_ycbcr, ycbcr_to_bgr, chroma_down, chroma_up
from .motion import three_step_search, motion_compensate
from .params import DEFAULT_PARAMS
from .transform import (
    make_qtables,
    dct_quant_plane,
    dct_quant_residual,
    idct_dequant_plane,
)


def encode(frames_bgr, params=DEFAULT_PARAMS):
    q_luma, q_chroma = make_qtables(params.quality)
    records = []
    previous_reconstruction = None
    luma_shape = None
    chroma_shape = None

    for frame_index, frame_bgr in enumerate(frames_bgr):
        planes = _prepare_planes(frame_bgr, params)
        if luma_shape is None:
            luma_shape = planes[0].shape
            chroma_shape = planes[1].shape

        is_intra = previous_reconstruction is None or (frame_index % params.gop) == 0
        if is_intra:
            record, previous_reconstruction = _encode_intra_frame(planes, q_luma, q_chroma, params)
        else:
            record, previous_reconstruction = _encode_predicted_frame(
                planes,
                previous_reconstruction,
                q_luma,
                q_chroma,
                params,
            )
        records.append(record)

    return pack_bitstream(params, luma_shape, chroma_shape, records)


def decode(blob, output_shape=None):
    params, _luma_shape, _chroma_shape, records = unpack_bitstream(blob)
    q_luma, q_chroma = make_qtables(params.quality)

    frames = []
    previous_reconstruction = None

    for record in records:
        previous_reconstruction = _decode_record(
            record,
            previous_reconstruction,
            q_luma,
            q_chroma,
            params,
        )
        frame_bgr = _merge_planes_to_bgr(
            previous_reconstruction[0],
            previous_reconstruction[1],
            previous_reconstruction[2],
            params.subsample,
            output_shape=output_shape,
        )
        frames.append(frame_bgr)

    return frames, params, records


def _prepare_planes(frame_bgr, params):
    frame_ycbcr = bgr_to_ycbcr(frame_bgr)
    luma = frame_ycbcr[..., 0]
    chroma_b = frame_ycbcr[..., 1]
    chroma_r = frame_ycbcr[..., 2]

    if params.subsample:
        chroma_b = chroma_down(chroma_b)
        chroma_r = chroma_down(chroma_r)

    return (
        _pad_plane(luma, params.macroblock),
        _pad_plane(chroma_b, params.block),
        _pad_plane(chroma_r, params.block),
    )


def _encode_intra_frame(planes, q_luma, q_chroma, params):
    luma, chroma_b, chroma_r = planes
    encoded = {
        "type": "I",
        "y": dct_quant_plane(luma, q_luma, params.block),
        "cb": dct_quant_plane(chroma_b, q_chroma, params.block),
        "cr": dct_quant_plane(chroma_r, q_chroma, params.block),
    }
    reconstructed = (
        np.clip(idct_dequant_plane(encoded["y"], q_luma, params.block), 0, 255),
        np.clip(idct_dequant_plane(encoded["cb"], q_chroma, params.block), 0, 255),
        np.clip(idct_dequant_plane(encoded["cr"], q_chroma, params.block), 0, 255),
    )
    return encoded, reconstructed


def _encode_predicted_frame(planes, reference_planes, q_luma, q_chroma, params):
    luma, chroma_b, chroma_r = planes
    ref_luma, ref_cb, ref_cr = reference_planes

    vectors = three_step_search(
        luma.astype(np.uint8),
        ref_luma.astype(np.uint8),
        params.macroblock,
        params.search,
    )

    predicted_luma = motion_compensate(ref_luma, vectors, params.macroblock)
    residual_luma = luma.astype(np.float32) - predicted_luma.astype(np.float32)
    coded_luma = dct_quant_residual(residual_luma, q_luma, params.block)
    recon_luma = np.clip(
        predicted_luma + idct_dequant_plane(coded_luma, q_luma, params.block, recentre=False),
        0,
        255,
    )

    if params.subsample:
        chroma_vectors = (vectors // 2).astype(np.int16)
        chroma_mb = params.macroblock // 2
    else:
        chroma_vectors = vectors
        chroma_mb = params.macroblock

    predicted_cb = motion_compensate(ref_cb, chroma_vectors, chroma_mb)
    predicted_cr = motion_compensate(ref_cr, chroma_vectors, chroma_mb)

    residual_cb = chroma_b.astype(np.float32) - predicted_cb.astype(np.float32)
    residual_cr = chroma_r.astype(np.float32) - predicted_cr.astype(np.float32)
    coded_cb = dct_quant_residual(residual_cb, q_chroma, params.block)
    coded_cr = dct_quant_residual(residual_cr, q_chroma, params.block)

    recon_cb = np.clip(
        predicted_cb + idct_dequant_plane(coded_cb, q_chroma, params.block, recentre=False),
        0,
        255,
    )
    recon_cr = np.clip(
        predicted_cr + idct_dequant_plane(coded_cr, q_chroma, params.block, recentre=False),
        0,
        255,
    )

    encoded = {
        "type": "P",
        "mv": vectors,
        "y": coded_luma,
        "cb": coded_cb,
        "cr": coded_cr,
    }
    reconstructed = (recon_luma, recon_cb, recon_cr)
    return encoded, reconstructed


def _decode_record(record, previous_reconstruction, q_luma, q_chroma, params):
    if record["type"] == "I":
        return (
            np.clip(idct_dequant_plane(record["y"], q_luma, params.block), 0, 255),
            np.clip(idct_dequant_plane(record["cb"], q_chroma, params.block), 0, 255),
            np.clip(idct_dequant_plane(record["cr"], q_chroma, params.block), 0, 255),
        )

    if previous_reconstruction is None:
        raise RuntimeError("Encountered P-frame before any I-frame")

    ref_luma, ref_cb, ref_cr = previous_reconstruction
    vectors = record["mv"]
    predicted_luma = motion_compensate(ref_luma, vectors, params.macroblock)
    recon_luma = np.clip(
        predicted_luma + idct_dequant_plane(record["y"], q_luma, params.block, recentre=False),
        0,
        255,
    )

    if params.subsample:
        chroma_vectors = (vectors // 2).astype(np.int16)
        chroma_mb = params.macroblock // 2
    else:
        chroma_vectors = vectors
        chroma_mb = params.macroblock

    predicted_cb = motion_compensate(ref_cb, chroma_vectors, chroma_mb)
    predicted_cr = motion_compensate(ref_cr, chroma_vectors, chroma_mb)
    recon_cb = np.clip(
        predicted_cb + idct_dequant_plane(record["cb"], q_chroma, params.block, recentre=False),
        0,
        255,
    )
    recon_cr = np.clip(
        predicted_cr + idct_dequant_plane(record["cr"], q_chroma, params.block, recentre=False),
        0,
        255,
    )
    return recon_luma, recon_cb, recon_cr


def _merge_planes_to_bgr(luma, chroma_b, chroma_r, subsample, output_shape=None):
    if subsample:
        chroma_b = chroma_up(chroma_b, luma.shape)
        chroma_r = chroma_up(chroma_r, luma.shape)

    frame = ycbcr_to_bgr(np.stack([luma, chroma_b, chroma_r], axis=-1))
    if output_shape is None:
        return frame

    height, width = output_shape
    return frame[:height, :width]


def _pad_plane(plane, multiple):
    height, width = plane.shape
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    return np.pad(plane, ((0, pad_h), (0, pad_w)), mode="edge")

