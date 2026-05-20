"""Thin sample-generation wrapper."""

import argparse

from app_tools.synthetic_clip import make_clip


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--out", default="sample_frames")
    parser.add_argument("-n", "--num", type=int, default=12)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=96)
    args = parser.parse_args()
    make_clip(args.out, args.num, args.width, args.height)
