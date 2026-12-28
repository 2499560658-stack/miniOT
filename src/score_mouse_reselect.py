"""Report a fresh miniOT trajectory on tuning blocks without selecting parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_mouse_paper import align, indexed, plt, save, score, score_row, spatial_holdout


CHECKPOINTS = [3, 10, 25, 50, 75, 100]


def plot_checks(metrics, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharex=True, constrained_layout=True)
    for method, label, color in (("gene", "miniOT-gene", "#22688e"), ("isoform", "miniOT-gene+iso", "#ce702b")):
        rows = metrics[metrics.method.eq(method)].sort_values("updates")
        axes[0].plot(rows.updates, rows.IQR, "o-", color=color, label=label, clip_on=False)
        axes[1].plot(rows.updates, rows.mean_rmse, "o-", color=color, label=label, clip_on=False)
    axes[0].set(title="Spatial recovery", ylabel="IQR coverage (%)")
    axes[1].set(title="Cell-type proportions", ylabel="Mean per-spot RMSE")
    for ax in axes:
        ax.set(xlabel="Training updates", xlim=(0, 100), xticks=[0, *CHECKPOINTS])
        ax.grid(axis="y", alpha=.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Mouse brain data")
    save(fig, out, "training_checkpoints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--gamma", type=int, choices=(100, 200, 400), default=200)
    args = parser.parse_args()
    protocol = json.loads((args.job / "protocol.json").read_text(encoding="utf-8"))
    expected = {"updates": 100, "checkpoints": CHECKPOINTS, "edge_support_umis": 0,
                "neighbors": 8, "shrinkage_umis": 5, "gamma": args.gamma, "learning_rate": .003}
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("Run settings differ from the restart protocol")

    cells = indexed(args.grid / "model/cells.tsv", "cell_id")
    spots = indexed(args.grid / "model/spots.tsv", "spot_id")
    true_cells = align(indexed(args.grid / "score/cell_truth.tsv", "cell_id"), cells.index, args.grid)
    true_props = align(indexed(args.grid / "score/spot_truth.tsv", "spot_id"), spots.index, args.grid)
    origins = spots.index.get_indexer(true_cells.spot_id)
    if np.any(origins < 0):
        raise ValueError("Unknown true spot ID in the frozen grid")
    heldout = spatial_holdout(spots)
    if not heldout.any() or not (~heldout[origins]).any() or not (~heldout).any():
        raise ValueError("Expected both tuning and held-out spatial blocks")
    out = args.job / "tuning"
    out.mkdir(exist_ok=False)
    pd.Series(np.where(heldout, "holdout", "tuning"), index=spots.index, name="split").to_csv(out / "spot_split.tsv", sep="\t")
    rows = []
    for step in protocol["checkpoints"]:
        for method in ("gene", "isoform"):
            folder = args.job / method
            if step != protocol["updates"]:
                folder /= f"step_{step:03d}"
            prediction = score(folder, cells, spots, origins, true_props)
            rows.append({"graph_strength": protocol["graph_strength"], "gamma": protocol["gamma"],
                         **score_row(prediction, method, step, ~heldout[origins], ~heldout)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "checkpoints.tsv", sep="\t", index=False, float_format="%.9f")
    plot_checks(metrics, out)
    print(metrics[["method", "updates", "q95", "q95_candidates", "IQR", "IQR_candidates", "top1_pct", "mean_rmse"]]
          .to_string(index=False, float_format=lambda n: f"{n:.6f}"), flush=True)
    print(f"RESET_TUNING_DONE {out}", flush=True)


if __name__ == "__main__":
    main()
