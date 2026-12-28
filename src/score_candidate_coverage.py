"""Re-score saved cell × spot couplings with the four Figure 1 thresholds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score_mouse_benchmark import TIE_SEED, align, indexed, read_coupling


RULES = ("q99", "q95", "q90", "IQR")


def coverage_by_cell(weights, origins, *, include_top1=False):
    hits = np.zeros((len(origins), len(RULES)), dtype=bool)
    sizes = np.zeros(hits.shape, dtype=np.int32)
    if include_top1:
        top1 = np.zeros(len(origins), dtype=bool)
        tie_order = np.random.default_rng(TIE_SEED).permutation(weights.shape[1])
    for start in range(0, len(origins), 256):
        end = min(start + 256, len(origins))
        rows = weights[start:end]
        if not isinstance(rows, np.ndarray):
            rows = rows.toarray()
        if not np.isfinite(rows).all() or np.any(rows < 0):
            raise ValueError("Coupling has nonfinite or negative weights")
        q25, q75, q90, q95, q99 = np.quantile(rows, [.25, .75, .90, .95, .99], axis=1)
        observed = rows[np.arange(end - start), origins[start:end]]
        if include_top1:
            winner = tie_order[rows[:, tie_order].argmax(axis=1)]
            top1[start:end] = (winner == origins[start:end]) & (observed > 0)
        for i, threshold in enumerate((q99, q95, q90, q75 + 1.5 * (q75 - q25))):
            hits[start:end, i] = observed > threshold
            sizes[start:end, i] = np.count_nonzero(rows > threshold[:, None], axis=1)
    return (hits, sizes, top1) if include_top1 else (hits, sizes)


def coverage(weights, origins):
    hits, sizes = coverage_by_cell(weights, origins)
    return hits.sum(axis=0), sizes.sum(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cells = indexed(args.grid / "model/cells.tsv", "cell_id").index
    spots = indexed(args.grid / "model/spots.tsv", "spot_id").index
    truth_path = args.grid / "score/cell_truth.tsv"
    truth = align(indexed(truth_path, "cell_id"), cells, truth_path)
    origins = spots.get_indexer(truth["spot_id"])
    if not len(cells) or np.any(origins < 0):
        raise ValueError("Missing cells or unknown reference spot IDs")

    records = []
    for folder, name in (("gene", "miniOT-gene"), ("isoform", "miniOT-isoform")):
        weights = read_coupling(args.job / folder, cells, spots)
        if weights is None:
            raise FileNotFoundError(f"{args.job / folder}: coupling not found")
        hits, sizes = coverage(weights, origins)
        for rule, hit, size in zip(RULES, hits, sizes):
            records.append({"method": name, "rule": rule, "cells": len(cells), "hits": hit,
                            "coverage_pct": 100 * hit / len(cells), "mean_candidate_spots": size / len(cells)})

    data = pd.DataFrame(records)
    previous = args.job / "evaluation/metrics.tsv"
    if previous.is_file():
        old = pd.read_csv(previous, sep="\t", index_col="method")
        q95 = data[data["rule"] == "q95"].set_index("method")
        np.testing.assert_allclose(q95["coverage_pct"] / 100, old.loc[q95.index, "q95_coverage"], atol=1e-9)
        np.testing.assert_allclose(q95["mean_candidate_spots"], old.loc[q95.index, "q95_mean_size"], atol=1e-9)
    args.out.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out / "coverage.tsv", sep="\t", index=False, float_format="%.6f")
    print(data.to_string(index=False, float_format=lambda value: f"{value:.3f}"), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart = data.pivot(index="rule", columns="method", values="coverage_pct").reindex(RULES)
    ax = chart.plot.bar(rot=0, color=["#2673a6", "#d67b35"], figsize=(6.6, 4.2), width=.7)
    ax.set(xlabel="Candidate threshold", ylabel="Coverage (%)", ylim=(0, 100), title="Mouse brain Sample 1")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    ax.figure.tight_layout()
    for suffix in ("png", "svg"):
        ax.figure.savefig(args.out / f"coverage.{suffix}", dpi=220)
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
