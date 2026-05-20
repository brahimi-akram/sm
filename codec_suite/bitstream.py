import bz2
import struct

import numpy as np

from .params import Params


_STREAM_MAGIC = b"EVC2"
_DTYPE_TO_TAG = {np.int8: 0, np.int16: 1, np.int32: 2}
_TAG_TO_DTYPE = {tag: np.dtype(dtype) for dtype, tag in _DTYPE_TO_TAG.items()}


def pack_bitstream(params, luma_shape, chroma_shape, records):
    parts = [_STREAM_MAGIC, b"\x02"]
    parts.append(struct.pack(
        "<H HH HH B B B B B",
        len(records),
        luma_shape[0], luma_shape[1],
        chroma_shape[0], chroma_shape[1],
        params.gop, params.quality, params.macroblock,
        params.search, 1 if params.subsample else 0,
    ))

    for record in records:
        frame_type = record["type"]
        parts.append(frame_type.encode("ascii"))
        if frame_type == "P":
            parts.append(_pack_array(record["mv"]))
        parts.append(_pack_array(record["y"]))
        parts.append(_pack_array(record["cb"]))
        parts.append(_pack_array(record["cr"]))

    return bz2.compress(b"".join(parts), compresslevel=9)


def unpack_bitstream(blob):
    raw = bz2.decompress(blob)
    if raw[:4] != _STREAM_MAGIC:
        raise ValueError("Unsupported bitstream magic")
    version = raw[4]
    if version != 2:
        raise ValueError(f"Unsupported bitstream version: {version}")

    offset = 5
    values = struct.unpack_from("<H HH HH B B B B B", raw, offset)
    offset += struct.calcsize("<H HH HH B B B B B")
    n_frames, ly, lx, cy, cx, gop, quality, macroblock, search, subsample = values

    params = Params(
        gop=gop,
        quality=quality,
        block=8,
        macroblock=macroblock,
        search=search,
        subsample=bool(subsample),
    )

    records = []
    for _ in range(n_frames):
        tag = chr(raw[offset])
        offset += 1
        record = {"type": tag}
        if tag == "P":
            record["mv"], offset = _unpack_array(raw, offset)
        record["y"], offset = _unpack_array(raw, offset)
        record["cb"], offset = _unpack_array(raw, offset)
        record["cr"], offset = _unpack_array(raw, offset)
        records.append(record)

    return params, (ly, lx), (cy, cx), records


def _pack_array(array):
    shape = array.shape
    header = struct.pack("<B", len(shape)) + struct.pack(f"<{len(shape)}I", *shape)
    tag = _DTYPE_TO_TAG[array.dtype.type]
    return header + struct.pack("<B", tag) + array.tobytes()


def _unpack_array(buffer, offset):
    ndim = buffer[offset]
    offset += 1
    shape = struct.unpack_from(f"<{ndim}I", buffer, offset)
    offset += 4 * ndim
    dtype_tag = buffer[offset]
    offset += 1
    dtype = _TAG_TO_DTYPE[dtype_tag]
    count = int(np.prod(shape)) if shape else 0
    array = np.frombuffer(buffer, dtype=dtype, count=count, offset=offset).reshape(shape)
    offset += count * dtype.itemsize
    return array.copy(), offset

