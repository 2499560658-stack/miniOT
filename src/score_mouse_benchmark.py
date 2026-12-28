"""Score Sample 1 predictions against the frozen cell and spot tables.

Each run directory supplies either coupling.npy (dense) or coupling.npz (SciPy
sparse), with cells.tsv and spots.tsv in matrix order, or proportions.tsv.
proportions.tsv uses the same column names as score/spot_truth.tsv. If both
outputs are supplied, the explicit proportions are used for composition RMSE.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz


TOP_K = (1, 5, 10)
TIE_SEED = 271828


def indexed(path, key):
    return pd.read_csv(path, sep="\t", dtype={key: str}).set_index(key, verify_integrity=True)


def align(frame, index, path):
    if set(frame.index) != set(index):
        raise ValueError(f"{path}: IDs differ from benchmark")
    return frame.reindex(index)


def proportions(path, truth):
    values = align(indexed(path, "spot_id"), truth.index, path)
    if set(values.columns) != set(truth.columns):
        raise ValueError(f"{path}: unexpected or missing cell-type columns")
    values = values[truth.columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, atol=1e-6):
        raise ValueError(f"{path}: each row must contain finite, nonnegative proportions that sum to one")
    return values


def read_coupling(run, cells, spots):
    candidates = [run / name for name in ("coupling.npy", "coupling.npz") if (run / name).is_file()]
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError(f"{run}: provide one coupling file")
    for name, key, expected in (("cells.tsv", "cell_id", cells), ("spots.tsv", "spot_id", spots)):
        if not indexed(run / name, key).index.equals(expected):
            raise ValueError(f"{run / name}: coupling axis differs from frozen ID order")
    path = candidates[0]
    weights = np.load(path, mmap_mode="r", allow_pickle=False) if path.suffix == ".npy" else load_npz(path).tocsr()
    if weights.shape != (len(cells), len(spots)):
        raise ValueError(f"{path}: expected cell × spot coupling")
    return weights


def score_mapping(weights, true_spots, type_idx, n_types):
    n_cells, n_spots = weights.shape
    tie_order = np.random.default_rng(TIE_SEED).permutation(n_spots)
    tie_rank = np.argsort(tie_order)
    ranks = np.full(n_cells, n_spots + 1)
    predicted = np.full(n_cells, -1)
    candidate_hit = np.zeros(n_cells, dtype=bool)
    candidate_size = np.zeros(n_cells, dtype=np.int64)
    soft_counts = np.zeros((n_types, n_spots))
    for start in range(0, n_cells, 256):
        end = min(start + 256, n_cells)
        rows = weights[start:end]
        rows = rows if isinstance(rows, np.ndarray) else rows.toarray()
        if not np.isfinite(rows).all() or np.any(rows < 0):
            raise ValueError("Coupling contains nonfinite or negative weights")
        nonempty = rows.sum(axis=1) > 0
        origin = true_spots[start:end]
        observed = rows[np.arange(end - start), origin]
        rank = 1 + (rows > observed[:, None]).sum(axis=1)
        rank += ((rows == observed[:, None]) & (tie_rank < tie_rank[origin, None])).sum(axis=1)
        ranks[start:end] = np.where(observed > 0, rank, n_spots + 1)
        predicted[start:end] = np.where(nonempty, tie_order[rows[:, tie_order].argmax(axis=1)], -1)
        threshold = np.quantile(rows, .95, axis=1)
        candidate_hit[start:end] = observed > threshold
        candidate_size[start:end] = (rows > threshold[:, None]).sum(axis=1)
        np.add.at(soft_counts, type_idx[start:end], rows)
    return ranks, predicted, candidate_hit, candidate_size, soft_counts.T


def spatial_figure(output, spots, truth, maps, type_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = {"Reference": truth, **{f"{name} · Top-1": counts for name, counts in maps.items()}}
    colors = plt.get_cmap("tab10").colors
    columns = min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 4.4 * rows + 0.5), squeeze=False,
                             sharex=True, sharey=True)
    for ax in axes.flat:
        ax.set_axis_off()
    axes[0, 0].invert_yaxis()
    for ax, (title, data) in zip(axes.flat, panels.items()):
        shade = [colors[i] if total else "#dbdbdb" for total, i in zip(data.sum(axis=1), data.argmax(axis=1))]
        ax.scatter(spots["center_x"], spots["center_y"], c=shade, marker="s", s=6, linewidths=0)
        ax.set_title(title)
        ax.set_aspect("equal")
    legend = [Line2D([], [], marker="s", color=color, linestyle="none", label=label)
              for color, label in zip(colors, type_names)]
    legend.append(Line2D([], [], marker="s", color="#dbdbdb", linestyle="none", label="No cells assigned"))
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(output / "spatial_recovery.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def score_figures(out, report, rmse, spots, pair):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    hit_columns = [f"top{k}" for k in TOP_K]
    hits = report.reindex(columns=hit_columns).dropna(how="all")
    if not hits.empty:
        ax = (100 * hits.T).plot.bar(rot=0, figsize=(7, 4))
        ax.set(ylabel="Cells recovered (%)", ylim=(0, 100), xticklabels=[f"Top-{k}" for k in TOP_K])
        ax.figure.savefig(out / "topk.png", dpi=220, bbox_inches="tight")
        plt.close(ax.figure)
    if not rmse.empty:
        ax = rmse.boxplot(rot=20, figsize=(max(6, len(rmse.columns) * 1.25), 4))
        ax.set_ylabel("Cell-type proportion RMSE per spot")
        ax.figure.savefig(out / "rmse.png", dpi=220, bbox_inches="tight")
        plt.close(ax.figure)
    if pair:
        base, enhanced = pair
        delta = (rmse[enhanced] - rmse[base]).rename("delta_rmse")
        delta.to_csv(out / "paired_rmse.tsv", sep="\t")
        limit = max(float(delta.abs().max()), 1e-6)
        fig, ax = plt.subplots(figsize=(5.7, 5))
        points = ax.scatter(spots["center_x"], spots["center_y"], c=delta, marker="s", s=8, linewidths=0,
                            cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_axis_off()
        fig.colorbar(points, ax=ax, label=f"RMSE: {enhanced} − {base}")
        fig.savefig(out / "paired_rmse_map.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=FOLDER")
    parser.add_argument("--pair", nargs=2, metavar=("BASE", "ENHANCED"))
    args = parser.parse_args()
    pairs = [arg.partition("=") for arg in args.run]
    if any(not name or not folder or name == "Reference" for name, _, folder in pairs):
        parser.error("--run requires a nonempty method name and folder")
    runs = {name: Path(folder) for name, _, folder in pairs}
    if len(runs) != len(pairs) or (args.pair and (len(set(args.pair)) != 2 or not set(args.pair) <= runs.keys())):
        parser.error("Run names must be unique and the pair must name two supplied runs")

    model, score = args.grid / "model", args.grid / "score"
    cells = indexed(model / "cells.tsv", "cell_id")
    spots = indexed(model / "spots.tsv", "spot_id")
    cell_truth = align(indexed(score / "cell_truth.tsv", "cell_id"), cells.index, score)
    spot_truth = align(indexed(score / "spot_truth.tsv", "spot_id"), spots.index, score)
    truth = proportions(score / "spot_truth.tsv", spot_truth)
    true_spots = spots.index.get_indexer(cell_truth["spot_id"])
    type_idx = spot_truth.columns.get_indexer(cells["cell_type"])
    if (true_spots < 0).any() or (type_idx < 0).any():
        raise ValueError("Unknown spot or cell type in benchmark reference")

    reports, hard_maps = {}, {}
    rmse = pd.DataFrame(index=spots.index)
    for name, folder in runs.items():
        metrics = reports[name] = {}
        weights = read_coupling(folder, cells.index, spots.index)
        estimates = None
        if weights is not None:
            ranks, pred, q95, q95_size, soft_counts = score_mapping(weights, true_spots, type_idx, len(spot_truth.columns))
            metrics.update({f"top{k}": np.mean(ranks <= k) for k in TOP_K})
            metrics.update(scored_cells=len(cells), unmapped_cells=int((pred < 0).sum()),
                           q95_coverage=np.mean(q95), q95_mean_size=np.mean(q95_size))
            hard = np.zeros_like(soft_counts)
            assigned = pred >= 0
            np.add.at(hard, (pred[assigned], type_idx[assigned]), 1)
            hard_maps[name] = hard
            mass = soft_counts.sum(axis=1, keepdims=True)
            if np.all(mass > 0):
                estimates = soft_counts / mass
                metrics["composition_source"] = "coupling"
        prop_path = folder / "proportions.tsv"
        if prop_path.is_file():
            estimates = proportions(prop_path, spot_truth)
            metrics["composition_source"] = "explicit"
        if weights is None and estimates is None:
            raise ValueError(f"{folder}: no predictions found")
        if estimates is not None:
            rmse[name] = np.sqrt(np.mean((estimates - truth) ** 2, axis=1))
            metrics.update(scored_spots=len(spots), mean_rmse=rmse[name].mean(), median_rmse=rmse[name].median())
        elif weights is not None:
            metrics["composition_source"] = "undefined at one or more zero-mass spots"

    if args.pair and not set(args.pair) <= set(rmse.columns):
        parser.error("Paired RMSE requires complete composition predictions for both runs")
    args.out.mkdir(parents=True, exist_ok=False)
    report = pd.DataFrame.from_dict(reports, orient="index").rename_axis("method")
    report.to_csv(args.out / "metrics.tsv", sep="\t")
    if not rmse.empty:
        rmse.to_csv(args.out / "spot_rmse.tsv", sep="\t")
    if hard_maps:
        spatial_figure(args.out, spots, truth, hard_maps, spot_truth.columns)
    score_figures(args.out, report, rmse, spots, args.pair)
    print(report.to_string())


if __name__ == "__main__":
    main()
