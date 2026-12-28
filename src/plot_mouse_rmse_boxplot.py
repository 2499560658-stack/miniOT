"""Compare cell-type proportion RMSE across methods on the locked spatial holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from plot_mouse_paper import align, indexed, plt, proportions, spatial_holdout


RUNS = ("miniOT-gene+iso", "miniOT-gene", "DestVI", "Tangram", "novoSpaRc")
COLORS = ("#246b9b", "#80a9c4", "#8c79a6", "#3c886e", "#d58539")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "calibrated", "destvi", "tangram", "novosparc", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()

    spots = indexed(args.grid / "model/spots.tsv", "spot_id")
    truth = align(indexed(args.grid / "score/spot_truth.tsv", "spot_id"), spots.index, args.grid)
    held = spatial_holdout(spots)
    if int(held.sum()) != 554:
        raise ValueError("Expected the locked set of 554 held-out spots")
    lock = json.loads((args.calibrated / "theta_lock.json").read_text(encoding="utf-8"))
    baseline = indexed(args.calibrated / "holdout_metrics.tsv", "method").loc[list(RUNS[:2])]
    if lock["theta"] != .25 or not baseline.theta.eq(.25).all():
        raise ValueError("Expected both miniOT variants at theta = 0.25")

    truth_held = truth.to_numpy(dtype=float)[held]
    folders = (args.calibrated / "isoform", args.calibrated / "gene",
               args.destvi, args.tangram, args.novosparc)
    errors = []
    for method, folder in zip(RUNS, folders):
        pred = proportions(folder / "proportions.tsv", truth)[held]
        rmse = np.sqrt(np.mean((pred - truth_held) ** 2, axis=1))
        if method in RUNS[:2]:
            np.testing.assert_allclose(rmse.mean(), baseline.loc[method, "mean_rmse"], atol=1e-9, rtol=0)
        errors.append(rmse)

    args.out.mkdir(parents=True, exist_ok=False)
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(7.1, 4.45), constrained_layout=True)
    boxes = ax.boxplot(errors, whis=(5, 95), showmeans=True, patch_artist=True, widths=.56,
                       flierprops={"marker": ".", "markersize": 3, "alpha": .4, "color": "#36454f"},
                       medianprops={"color": "#263238", "linewidth": 1.35},
                       meanprops={"marker": "^", "markerfacecolor": "#236744",
                                  "markeredgecolor": "#236744", "markersize": 4.5})
    for box, color in zip(boxes["boxes"], COLORS):
        box.set(facecolor=color, edgecolor="#36454f", alpha=.82)
    positions = np.arange(1, len(RUNS) + 1)
    ax.set(xticks=positions, xticklabels=RUNS, ylabel="Cell-type proportion RMSE per spot")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e6", linewidth=.55)
    fig.suptitle("Cell-type proportion error in mouse brain data", fontsize=12)
    ax.legend(handles=[
        Line2D([], [], color="#263238", linewidth=1.35, label="Median"),
        Line2D([], [], marker="^", color="#236744", linestyle="none", markersize=4.5, label="Mean"),
    ], loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False, fontsize=8.5)
    fig.supxlabel("554 held-out spots · miniOT θ = 0.25 · whiskers at the 5th and 95th percentiles",
                  fontsize=8, color="#526572")
    for suffix in ("png", "svg"):
        fig.savefig(args.out / f"mouse_brain_cell_type_rmse_boxplot.{suffix}", dpi=300)
    plt.close(fig)
    print(f"MOUSE_RMSE_BOXPLOT_DONE {args.out}", flush=True)


if __name__ == "__main__":
    main()
