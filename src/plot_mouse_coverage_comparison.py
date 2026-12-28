"""Score spatial coverage on the frozen mouse brain holdout and save figures."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_mouse_paper import align, indexed, plt, read_coupling, spatial_holdout
from score_candidate_coverage import RULES, coverage_by_cell


METHODS = ("miniOT-gene+iso", "miniOT-gene", "novoSpaRc", "Random Sinkhorn")
COLORS = ("#246b9b", "#80a9c4", "#d58539", "#3c886e")


def save(fig, out, name):
    for extension in ("png", "svg"):
        fig.savefig(out / f"{name}.{extension}", dpi=300)
    plt.close(fig)


def draw(coverage, theta, out):
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(6.65, 4.25), constrained_layout=True)
    x = np.arange(len(RULES))
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        ax.bar(x + .19 * (i - 1.5), coverage.loc[method, list(RULES)], width=.17,
               label=method, color=color)
    ax.set(xticks=x, xticklabels=RULES, ylim=(0, 100), ylabel="Coverage (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Spatial recovery in mouse brain data", fontsize=11)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce2e6", linewidth=.55)
    fig.supxlabel(f"7,963 held-out cells · miniOT θ = {theta:g} · Random Sinkhorn mean of 3 seeds",
                  fontsize=8, color="#526572")
    save(fig, out, "mouse_brain_calibrated_coverage_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "calibrated", "random", "novosparc", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--figure-only", action="store_true", help="Export the plot without TSV tables")
    args = parser.parse_args()
    cells = indexed(args.grid / "model/cells.tsv", "cell_id")
    spots = indexed(args.grid / "model/spots.tsv", "spot_id")
    truth = align(indexed(args.grid / "score/cell_truth.tsv", "cell_id"), cells.index, args.grid)
    origins = spots.index.get_indexer(truth.spot_id)
    if (origins < 0).any():
        raise ValueError("Unknown spot in cell truth")
    heldout = spatial_holdout(spots)
    selected = heldout[origins]
    if (int(selected.sum()), int(heldout.sum())) != (7963, 554):
        raise ValueError("Holdout differs from the locked evaluation")
    baseline = indexed(args.calibrated / "holdout_metrics.tsv", "method").loc[list(METHODS[:2])]
    lock = json.loads((args.calibrated / "theta_lock.json").read_text(encoding="utf-8"))
    theta = lock["theta"]
    if theta != .25 or not baseline.theta.eq(theta).all():
        raise ValueError("Expected both miniOT methods at the locked theta")

    runs = ((METHODS[0], args.calibrated / "isoform"), (METHODS[1], args.calibrated / "gene"),
            (METHODS[2], args.novosparc), *((METHODS[3], args.random / f"seed_{seed}") for seed in range(3)))
    records = []
    for method, folder in runs:
        weights = read_coupling(folder, cells.index, spots.index)
        if weights is None:
            raise FileNotFoundError(f"Missing coupling in {folder}")
        hits, candidates = coverage_by_cell(weights[selected], origins[selected])
        coverage = 100 * hits.mean(axis=0)
        if method in METHODS[:2]:
            np.testing.assert_allclose(coverage, baseline.loc[method, list(RULES)].to_numpy(dtype=float),
                                       atol=1e-9, rtol=0)
        records.append({"method": method, "run": str(folder),
                        **dict(zip(RULES, coverage)),
                        **{f"{rule}_candidates": val for rule, val in zip(RULES, candidates.mean(axis=0))}})

    per_run = pd.DataFrame(records)
    coverage = per_run.groupby("method", sort=False).mean(numeric_only=True)
    args.out.mkdir(parents=True, exist_ok=False)
    if not args.figure_only:
        coverage.to_csv(args.out / "coverage_comparison.tsv", sep="\t", float_format="%.9f")
        per_run.to_csv(args.out / "coverage_per_run.tsv", sep="\t", index=False, float_format="%.9f")
    draw(coverage, theta, args.out)
    if not args.figure_only:
        print(coverage[list(RULES)].to_string(float_format=lambda val: f"{val:.3f}"), flush=True)
    print(f"MOUSE_COVERAGE_DONE {args.out}", flush=True)


if __name__ == "__main__":
    main()
