import sys, os, glob, argparse, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget_io import read_gadget_full

TITLE_FS = 22
LABEL_FS = 17


def parse_beta(folder):
    m = re.search(r"beta([\d.]+)", os.path.basename(os.path.normpath(folder)))
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--axis-lim", type=float, default=None)
    ap.add_argument("--bins", type=int, default=250)
    ap.add_argument("--n-frames", type=int, default=5)
    ap.add_argument("--indices", type=int, nargs="+", default=None,
                     help="Explicit snapshot indices to use instead of automatic selection.")
    args = ap.parse_args()

    snap_dir = os.path.join(args.folder, "output")
    all_snaps = sorted(glob.glob(os.path.join(snap_dir, "snapshot_*")))
    n_snap = len(all_snaps)

    if args.indices is not None:
        indices = args.indices
    else:
        # biased toward early times (squared spacing), since that's where
        # the collapse/violent-phase structure actually happens
        frac = np.linspace(0, 1, args.n_frames) ** 2
        indices = sorted(set((frac * (n_snap - 1)).round().astype(int).tolist()))

    snapshots = [all_snaps[i] for i in indices]

    if args.axis_lim is None:
        first = read_gadget_full(snapshots[0])
        pos0 = first["pos"]
        r = np.linalg.norm(pos0 - pos0.mean(axis=0), axis=1)
        args.axis_lim = float(np.percentile(r, 90)) * 1.5

    n = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.8))
    if n == 1:
        axes = [axes]

    cmap = plt.cm.inferno.copy()
    cmap.set_under("black")
    cmap.set_bad("black")

    for ax, i, snap_path in zip(axes, indices, snapshots):
        snap = read_gadget_full(snap_path)
        pos = snap["pos"]
        t = snap.get("time", np.nan)
        H, xedges, yedges = np.histogram2d(
            pos[:, 0], pos[:, 1], bins=args.bins,
            range=[[-args.axis_lim, args.axis_lim], [-args.axis_lim, args.axis_lim]])
        ax.pcolormesh(xedges, yedges, H.T, norm=LogNorm(vmin=1, vmax=max(H.max(), 2)), cmap=cmap)
        ax.set_xlim(-args.axis_lim, args.axis_lim)
        ax.set_ylim(-args.axis_lim, args.axis_lim)
        ax.set_aspect("equal")
        ax.set_title(f"t = {t:.3g}", fontsize=LABEL_FS)
        ax.set_xticks([])
        ax.set_yticks([])

    tag = os.path.basename(os.path.normpath(args.folder))
    beta = parse_beta(args.folder)
    title = f"Collapse density evolution, " + (r"$\beta$" + f" = {beta}" if beta else tag)
    fig.suptitle(title, fontsize=TITLE_FS, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = os.path.join(args.folder, tag + "_frame_strip.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
