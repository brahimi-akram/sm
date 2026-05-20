"""Thin visualization wrapper."""

import argparse

from app_tools.visualization import make_figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frames")
    parser.add_argument("bin_path")
    parser.add_argument("-o", "--out", default="pipeline.png")
    arguments = parser.parse_args()
    make_figure(arguments.frames, arguments.bin_path, arguments.out)

