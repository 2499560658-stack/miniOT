"""Compare original isoform graph neighborhoods on the frozen tuning blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_mouse_paper import align, coverage_by_cell, indexed, proportions, read_coupling, spatial_holdout
from score_mouse_isoform_graph_rmse import METRICS, check_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "job", "reference"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    model = args.grid / "model"
    cells = indexed(model / "cells.tsv", "cell_id")
    spots = indexed(model / "spots.tsv", "spot_id")
    cell_truth = align(indexed(args.grid / "score/cell_truth.tsv", "cell_id"), cells.index, args.grid)
    truth = align(indexed(args.grid / "score/spot_truth.tsv", "spot_id"), spots.index, args.grid)
    origins = spots.index.get_indexer(cell_truth.spot_id)
    if (origins < 0).any():
        raise ValueError("Unknown true spot")
    heldout = spatial_holdout(spots)
    tuning_spots = ~heldout
    tuning_cells = tuning_spots[origins]
    sizes = int(tuning_cells.sum()), int(tuning_spots.sum())
    if sizes != (24326, 1940):
        raise ValueError(f"Unexpected mouse tuning cohort: {sizes}")
    prior_split = indexed(args.reference / "tuning/spot_split.tsv", "spot_id")
    split = pd.Series(np.where(heldout, "holdout", "tuning"), index=spots.index, name="split")
    if not prior_split["split"].equals(split):
        raise ValueError("Reference run used a different tuning split")
    tuning_truth = truth.to_numpy(dtype=float)[tuning_spots]
    records = []
    for k in (4, 8, 12):
        root = args.reference if k == 8 else args.job / f"neighbors_{k}"
        checkpoint = check_protocol(root, .05, model, new_run=(k != 8), neighbors=k)
        graph = json.loads((root / "protocol.json").read_text(encoding="utf-8"))["graph"]
        weights = read_coupling(checkpoint, cells.index, spots.index)
        if weights is None:
            raise FileNotFoundError(f"Missing coupling in {checkpoint}")
        hits, candidates, top1 = coverage_by_cell(weights[tuning_cells], origins[tuning_cells], include_top1=True)
        pred = proportions(checkpoint / "proportions.tsv", truth)[tuning_spots]
        rmse = np.sqrt(np.mean((pred - tuning_truth) ** 2, axis=1))
        records.append({
            "neighbors": k, "cells": sizes[0], "spots": sizes[1],
            "mean_rmse": float(rmse.mean()), "q95": float(100 * hits[:, 1].mean()),
            "q95_candidates": float(candidates[:, 1].mean()), "IQR": float(100 * hits[:, 3].mean()),
            "IQR_candidates": float(candidates[:, 3].mean()), "top1_pct": float(100 * top1.mean()),
            "undirected_edges": graph["undirected_edges"], "isolated_spots": graph["isolated_spots"],
        })

    results = pd.DataFrame(records)
    if not np.isfinite(results[METRICS].to_numpy()).all():
        raise ValueError("Nonfinite tuning metrics")
    baseline = results.loc[results.neighbors.eq(8)].iloc[0]
    for metric in ("mean_rmse", "q95", "IQR"):
        results[f"delta_{metric}_vs_k8"] = results[metric] - baseline[metric]
    results.to_csv(args.job / "neighbor_sensitivity.tsv", sep="\t", index=False, float_format="%.9f")
    print(results[["neighbors", *METRICS, "delta_mean_rmse_vs_k8"]].to_string(
        index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"ISOFORM_NEIGHBOR_SENSITIVITY_DONE {args.job}", flush=True)


if __name__ == "__main__":
    main()
