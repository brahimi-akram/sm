import argparse

import numpy as np

import codec_suite as codec

from .experiments import run_gop_sweep, run_quality_sweep, save_experiment_plot
from .io_utils import load_frame_set, write_decoded_frames
from .visualization import make_figure


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


def build_parser():
    parser = argparse.ArgumentParser(description="Simplified MPEG-4-like codec demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    encode_parser = subparsers.add_parser("encode", help="compress a folder of frames")
    encode_parser.add_argument("frames")
    encode_parser.add_argument("-o", "--out", default="video.bin")
    encode_parser.add_argument("--gop", type=int, default=8)
    encode_parser.add_argument("--q", type=int, default=50)
    encode_parser.add_argument("--search", type=int, default=8)
    encode_parser.add_argument("--no-chroma-subsample", action="store_true")
    encode_parser.set_defaults(func=command_encode)

    decode_parser = subparsers.add_parser("decode", help="reconstruct frames from a stream")
    decode_parser.add_argument("bin_path")
    decode_parser.add_argument("-o", "--out", default="decoded")
    decode_parser.add_argument("--ref", default=None)
    decode_parser.set_defaults(func=command_decode)

    viz_parser = subparsers.add_parser("viz", help="render the pipeline visualization")
    viz_parser.add_argument("frames")
    viz_parser.add_argument("bin_path")
    viz_parser.add_argument("-o", "--out", default="pipeline.png")
    viz_parser.set_defaults(func=command_visualize)

    sweep_parser = subparsers.add_parser("sweep", help="plot quality and GOP experiments")
    sweep_parser.add_argument("frames")
    sweep_parser.add_argument("-o", "--out", default="experiments.png")
    sweep_parser.add_argument("--gop", type=int, default=8)
    sweep_parser.add_argument("--q", type=int, default=50)
    sweep_parser.set_defaults(func=command_sweep)

    return parser


def command_encode(args):
    _, frames = load_frame_set(args.frames)
    params = codec.Params(
        gop=args.gop,
        quality=args.q,
        block=8,
        macroblock=16,
        search=args.search,
        subsample=not args.no_chroma_subsample,
    )
    blob = codec.encode(frames, params)
    raw_bytes = sum(frame.nbytes for frame in frames)

    with open(args.out, "wb") as handle:
        handle.write(blob)

    print(f"frame count      : {len(frames)}")
    print(f"raw size         : {raw_bytes:,} bytes")
    print(f"compressed size  : {len(blob):,} bytes")
    print(f"compression ratio: {raw_bytes / len(blob):.2f}x")
    print(f"saved stream     : {args.out}")


def command_decode(args):
    with open(args.bin_path, "rb") as handle:
        blob = handle.read()

    original_shape = None
    reference_frames = None
    if args.ref:
        _, reference_frames = load_frame_set(args.ref)
        original_shape = reference_frames[0].shape[:2]

    recon_frames, params, records = codec.decode(blob, output_shape=original_shape)
    write_decoded_frames(args.out, recon_frames)

    intra_count, predicted_count = codec.frame_breakdown(records)
    print(f"decoded frames   : {len(recon_frames)}")
    print(f"output directory : {args.out}")
    print(f"I / P breakdown  : {intra_count} / {predicted_count}")
    print(f"GOP / quality    : {params.gop} / {params.quality}")

    if reference_frames is not None:
        psnr_values = [codec.psnr(ref, rec) for ref, rec in zip(reference_frames, recon_frames)]
        print(f"mean PSNR        : {np.mean(psnr_values):.2f} dB")
        for index, value in enumerate(psnr_values):
            print(f"frame {index:02d} PSNR : {value:.2f} dB")


def command_visualize(args):
    make_figure(args.frames, args.bin_path, args.out)


def command_sweep(args):
    _, frames = load_frame_set(args.frames)
    qualities, quality_ratios = run_quality_sweep(frames, args.gop)
    gops, gop_ratios = run_gop_sweep(frames, args.q)
    save_experiment_plot(qualities, quality_ratios, gops, gop_ratios, args.gop, args.q, args.out)
    print(f"saved experiment figure to {args.out}")

