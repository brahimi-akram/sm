import matplotlib.pyplot as plt

import codec_suite as codec


def run_quality_sweep(frames, gop):
    raw_bytes = sum(frame.nbytes for frame in frames)
    qualities = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    ratios = []

    print("running quality sweep")
    for quality in qualities:
        params = codec.Params(gop=gop, quality=quality, block=8, macroblock=16, search=8, subsample=True)
        blob = codec.encode(frames, params)
        ratio = raw_bytes / len(blob)
        ratios.append(ratio)
        print(f"Q={quality:>3} -> ratio {ratio:.2f}x")

    return qualities, ratios


def run_gop_sweep(frames, quality):
    raw_bytes = sum(frame.nbytes for frame in frames)
    gops = [1, 2, 4, 8, 16]
    ratios = []

    print("running GOP sweep")
    for gop in gops:
        params = codec.Params(gop=gop, quality=quality, block=8, macroblock=16, search=8, subsample=True)
        blob = codec.encode(frames, params)
        ratio = raw_bytes / len(blob)
        ratios.append(ratio)
        print(f"GOP={gop:>3} -> ratio {ratio:.2f}x")

    return gops, ratios


def save_experiment_plot(qualities, quality_ratios, gops, gop_ratios, gop, quality, out_path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), constrained_layout=True)

    axes[0].plot(qualities, quality_ratios, marker="o", linewidth=2, color="#1d4ed8")
    axes[0].set_title(f"Compression Ratio vs Quality Factor (GOP={gop})")
    axes[0].set_xlabel("Quality factor")
    axes[0].set_ylabel("Compression ratio (x)")
    axes[0].grid(alpha=0.25)

    axes[1].plot(gops, gop_ratios, marker="s", linewidth=2, color="#b45309")
    axes[1].set_title(f"Compression Ratio vs GOP Size (Q={quality})")
    axes[1].set_xlabel("GOP size")
    axes[1].set_ylabel("Compression ratio (x)")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Assignment Experiments", fontsize=14)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")

