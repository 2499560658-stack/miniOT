"""Draw coverage, cell-type recovery, RMSE and checkpoint figures from saved predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from score_candidate_coverage import RULES, coverage_by_cell
from score_mouse_benchmark import align, indexed, proportions, read_coupling


METHODS = {"gene": "miniOT-gene", "isoform": "miniOT-isoform"}
COLORS = {"gene": "#22688e", "isoform": "#ce702b"}


def spatial_holdout(spots):
    # Four adjacent 200-coordinate grid spots along each axis form a block.
    blocks = np.floor(spots[["center_x", "center_y"]].to_numpy() / 800).astype(int)
    held = [int(hashlib.sha256(f"mouse-s1-v1:{x}:{y}".encode()).hexdigest(), 16) % 5 == 0 for x, y in blocks]
    return np.asarray(held)


def save(fig, out, name):
    for extension in ("png", "svg"):
        fig.savefig(out / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def score(folder, cells, spots, origins, truth):
    weights = read_coupling(folder, cells.index, spots.index)
    if weights is None:
        raise FileNotFoundError(f"Missing coupling in {folder}")
    hits, sizes, top1 = coverage_by_cell(weights, origins, include_top1=True)
    estimates = proportions(folder / "proportions.tsv", truth)
    rmse = np.sqrt(np.mean((estimates - truth.to_numpy()) ** 2, axis=1))
    return hits, sizes, rmse, top1


def score_row(result, method, step, cell_mask, spot_mask):
    hits, sizes, rmse, top1 = result
    return {"method": method, "updates": step, "cells": int(cell_mask.sum()), "spots": int(spot_mask.sum()),
            **{rule: 100 * hits[cell_mask, i].mean() for i, rule in enumerate(RULES)},
            **{f"{rule}_candidates": sizes[cell_mask, i].mean() for i, rule in enumerate(RULES)},
            "mean_rmse": rmse[spot_mask].mean(), "top1_pct": 100 * top1[cell_mask].mean()}


def trajectory_figure(out, trajectory, selected):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), constrained_layout=True)
    for row, (method, label) in enumerate(METHODS.items()):
        data = trajectory[trajectory.method == method].sort_values("updates")
        for rule in RULES:
            axes[row, 0].plot(data.updates, data[rule], marker="o", label=rule)
        axes[row, 1].plot(data.updates, data.mean_rmse, marker="o", color=COLORS[method])
        axes[row, 0].set(ylabel="Coverage (%)", title=f"{label} · spatial recovery")
        axes[row, 1].set(ylabel="Mean per-spot RMSE", title=f"{label} · cell composition")
        for ax in axes[row]:
            ax.set(xlabel="Training updates", xticks=data.updates)
            ax.axvline(selected, color="0.5", ls="--", lw=.8)
    axes[0, 0].legend(frameon=False, ncol=2)
    fig.suptitle("Mouse brain Sample 1 | tuning blocks")
    save(fig, out, "training_checkpoints")


def result_figures(out, results, cells, spots, origins, spot_mask, scope):
    cell_mask = spot_mask[origins]
    labels = cells.cell_type.to_numpy()
    groups = [(name, cell_mask & (labels == name)) for name in sorted(set(labels[cell_mask]))]
    summary = pd.DataFrame([score_row(result, m, None, cell_mask, spot_mask) for m, result in results.items()])
    summary.to_csv(out / "figure_metrics.tsv", sep="\t", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    x = np.arange(len(RULES))
    for i, (method, label) in enumerate(METHODS.items()):
        values = summary.loc[summary.method == method, list(RULES)].iloc[0]
        bars = ax.bar(x + (i - .5)*.34, values, width=.32, color=COLORS[method], label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=RULES, ylabel="Coverage (%)", ylim=(0, 105), title=scope)
    ax.legend(frameon=False)
    save(fig, out, "coverage_by_rule")

    rmse = pd.DataFrame({METHODS[m]: result[2][spot_mask] for m, result in results.items()}, index=spots.index[spot_mask])
    rmse.to_csv(out / "spot_rmse.tsv", sep="\t")
    fig, ax = plt.subplots(figsize=(6, 4.1), constrained_layout=True)
    ax.boxplot([rmse[name] for name in METHODS.values()], whis=(5, 95), showmeans=True,
               meanprops={"marker": "^", "markerfacecolor": "#208343", "markeredgecolor": "#208343"},
               medianprops={"color": "#d87520"}, flierprops={"markersize": 2, "alpha": .55})
    ax.set(xticks=[1, 2], xticklabels=list(METHODS.values()), ylabel="Cell-type proportion RMSE per spot", title=scope)
    save(fig, out, "rmse_boxplot")

    by_type = pd.DataFrame([{"cell_type": name, "cells": int(mask.sum()),
                              **{m: 100 * result[0][mask, RULES.index("IQR")].mean() for m, result in results.items()}}
                             for name, mask in groups]).sort_values("gene")
    by_type.to_csv(out / "coverage_by_cell_type.tsv", sep="\t", index=False)
    fig, ax = plt.subplots(figsize=(7.8, max(4.3, len(by_type)*.44)), constrained_layout=True)
    y = np.arange(len(by_type))
    for i, (method, label) in enumerate(METHODS.items()):
        ax.barh(y+(i-.5)*.35, by_type[method], height=.32, label=label, color=COLORS[method])
    ax.set(yticks=y, yticklabels=[f"{ct} (n={n:,})" for ct, n in zip(by_type.cell_type, by_type.cells)],
           xlim=(0, 100), xlabel="IQR coverage (%)", title=scope)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
    save(fig, out, "cell_type_recovery")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "job", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--tuning-only", action="store_true")
    parser.add_argument("--holdout-updates", type=int,
                        help="Score a fixed saved checkpoint on the established holdout blocks")
    args = parser.parse_args()
    if args.tuning_only and not args.trajectory:
        parser.error("--tuning-only requires --trajectory")
    if args.holdout_updates is not None and args.trajectory:
        parser.error("--holdout-updates and --trajectory are mutually exclusive")
    cells = indexed(args.grid / "model/cells.tsv", "cell_id")
    spots = indexed(args.grid / "model/spots.tsv", "spot_id")
    ct = align(indexed(args.grid / "score/cell_truth.tsv", "cell_id"), cells.index, args.grid)
    origins = spots.index.get_indexer(ct.spot_id)
    if np.any(origins < 0):
        raise ValueError("Unknown spot IDs in cell truth")
    truth = align(indexed(args.grid / "score/spot_truth.tsv", "spot_id"), spots.index, args.grid)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.trajectory:
        protocol = json.loads((args.job / "protocol.json").read_text(encoding="utf-8"))
        steps = protocol["checkpoints"]
        if len(steps) < 2:
            raise ValueError("Parameter selection requires multiple saved checkpoints")
        held = spatial_holdout(spots)
        if not held.any() or held.all() or not held[origins].any() or held[origins].all():
            raise ValueError("Spatial split needs cells and spots in both subsets")
        pd.Series(np.where(held, "holdout", "tuning"), index=spots.index, name="split").to_csv(args.out / "spot_split.tsv", sep="\t")
        trial, cache = [], {}
        for step in steps:
            current = {}
            for method in METHODS:
                folder = args.job / method
                if step != protocol["updates"]:
                    folder = folder / f"step_{step:03d}"
                result = score(folder, cells, spots, origins, truth)
                trial.append(score_row(result, method, step, ~held[origins], ~held))
                current[method] = result
            if not args.tuning_only:
                cache[step] = current
        trajectory = pd.DataFrame(trial)
        trajectory.to_csv(args.out / "training_checkpoints.tsv", sep="\t", index=False)
        gene = trajectory[trajectory.method == "gene"].set_index("updates")
        iso = trajectory[trajectory.method == "isoform"].set_index("updates")
        both = (iso.IQR > gene.IQR) & (iso.mean_rmse < gene.mean_rmse)
        ranked = gene.loc[both] if both.any() else gene
        selected = int(ranked.reset_index().sort_values(["IQR", "mean_rmse", "updates"], ascending=[False, True, True]).iloc[0].updates)
        decision = {"shared_updates": selected, "both_metrics_improved_on_tuning": bool(both.loc[selected]),
                    "tuning_only": args.tuning_only,
                    "rule": "Prefer joint IQR/RMSE improvement, then highest gene IQR, lowest gene RMSE, earliest update"}
        (args.out / "selected_checkpoint.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
        trajectory_figure(args.out, trajectory, selected)
        if not args.tuning_only:
            result_figures(args.out, cache[selected], cells, spots, origins, held,
                           f"Mouse brain Sample 1 | held-out blocks, {selected} updates")
    elif args.holdout_updates is not None:
        protocol = json.loads((args.job / "protocol.json").read_text(encoding="utf-8"))
        final_update = protocol["updates"]
        if args.holdout_updates not in protocol.get("checkpoints", [final_update]):
            raise ValueError("Requested update is not a saved checkpoint")
        held = spatial_holdout(spots)
        if not held.any() or not held[origins].any():
            raise ValueError("Holdout contains no cells or spots")
        results = {}
        for method in METHODS:
            folder = args.job / method
            if args.holdout_updates != final_update:
                folder /= f"step_{args.holdout_updates:03d}"
            results[method] = score(folder, cells, spots, origins, truth)
        result_figures(args.out, results, cells, spots, origins, held,
                       f"Mouse brain Sample 1 | held-out blocks, {args.holdout_updates} updates")
        fields = ["method", "cells", "spots", "IQR", "IQR_candidates", "q95", "q95_candidates", "mean_rmse", "top1_pct"]
        summary = pd.read_csv(args.out / "figure_metrics.tsv", sep="\t")
        summary["updates"] = args.holdout_updates
        summary.to_csv(args.out / "figure_metrics.tsv", sep="\t", index=False)
        print(summary[fields].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    else:
        results = {m: score(args.job / m, cells, spots, origins, truth) for m in METHODS}
        result_figures(args.out, results, cells, spots, origins, np.ones(len(spots), dtype=bool), "Mouse brain Sample 1 | pilot")
    print(f"PAPER_FIGURES_DONE {args.out}")


if __name__ == "__main__":
    main()
