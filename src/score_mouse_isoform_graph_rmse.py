"""Rank three original-graph strengths by enhanced-model RMSE on tuning blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_mouse_paper import align, coverage_by_cell, indexed, proportions, read_coupling, spatial_holdout


STEP = 3
METRICS = ["mean_rmse", "q95", "q95_candidates", "IQR", "IQR_candidates", "top1_pct"]


def check_protocol(root, strength, model, new_run, *, neighbors=8):
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    fixed = {"gamma": 400, "learning_rate": .003, "weight_decay": .01, "graph_strength": strength,
             "neighbors": neighbors, "shrinkage_umis": 5, "edge_support_umis": 0, "inner_tolerance": 1e-6,
             "marginals": "uniform cell and spot mass", "prepare_only": False}
    if new_run:
        fixed.update(updates=STEP, variants=["isoform"])
    if (any(protocol.get(key) != value for key, value in fixed.items()) or STEP not in protocol["checkpoints"]
            or Path(protocol["model_path"]).resolve() != model.resolve()):
        raise ValueError(f"Unexpected fit protocol in {root}")
    return root / "isoform" if protocol["updates"] == STEP else root / "isoform" / f"step_{STEP:03d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "job", "reference"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    model = args.grid / "model"
    cells = indexed(model / "cells.tsv", "cell_id")
    spots = indexed(model / "spots.tsv", "spot_id")
    ct = align(indexed(args.grid / "score/cell_truth.tsv", "cell_id"), cells.index, args.grid)
    truth = align(indexed(args.grid / "score/spot_truth.tsv", "spot_id"), spots.index, args.grid)
    origins = spots.index.get_indexer(ct.spot_id)
    if (origins < 0).any():
        raise ValueError("Unknown true spot")
    heldout = spatial_holdout(spots)
    tuning_spots = ~heldout
    tuning_cells = tuning_spots[origins]
    sizes = int(tuning_cells.sum()), int(tuning_spots.sum())
    if sizes != (24326, 1940):
        raise ValueError(f"Unexpected mouse tuning cohort: {sizes}")

    ref = args.reference / "tuning"
    prior_split = indexed(ref / "spot_split.tsv", "spot_id")
    split = pd.Series(np.where(heldout, "holdout", "tuning"), index=spots.index, name="split")
    if not prior_split["split"].equals(split):
        raise ValueError("Reference run used a different tuning split")
    reference_scores = pd.read_csv(ref / "checkpoints.tsv", sep="\t", usecols=["method", "updates", "cells", "spots", *METRICS])
    reference = reference_scores.loc[reference_scores.method.eq("isoform") & reference_scores.updates.eq(STEP)]
    if len(reference) != 1 or tuple(reference[["cells", "spots"]].iloc[0]) != sizes:
        raise ValueError("Missing compatible 0.05 enhanced-model scores")

    ref_path = check_protocol(args.reference, .05, model, new_run=False)
    records = [{"graph_strength": .05, "checkpoint": str(ref_path), **reference[METRICS].iloc[0].to_dict()}]
    for strength, suffix in ((.01, "0.01"), (.025, "0.025")):
        folder = check_protocol(args.job / f"graph_{suffix}", strength, model, new_run=True)
        weights = read_coupling(folder, cells.index, spots.index)
        if weights is None:
            raise FileNotFoundError(f"Missing coupling in {folder}")
        hits, candidates, top1 = coverage_by_cell(weights[tuning_cells], origins[tuning_cells], include_top1=True)
        pred = proportions(folder / "proportions.tsv", truth)[tuning_spots]
        reference_props = truth.to_numpy(dtype=float)[tuning_spots]
        rmse = np.sqrt(np.mean((pred - reference_props) ** 2, axis=1))
        records.append({"graph_strength": strength, "checkpoint": str(folder), "mean_rmse": float(rmse.mean()),
                        "q95": float(100 * hits[:, 1].mean()), "q95_candidates": float(candidates[:, 1].mean()),
                        "IQR": float(100 * hits[:, 3].mean()), "IQR_candidates": float(candidates[:, 3].mean()),
                        "top1_pct": float(100 * top1.mean())})

    results = pd.DataFrame(records)
    if not np.isfinite(results[METRICS].to_numpy()).all():
        raise ValueError("Nonfinite tuning metrics")
    # Match the precision of the saved 0.05 tuning table before applying tie-breaks.
    results[METRICS] = results[METRICS].round(9)
    use_q95 = results.q95_candidates.nunique() == 1
    order = ["mean_rmse", *(["q95"] if use_q95 else []), "top1_pct", "graph_strength"]
    results = results.sort_values(order, ascending=[column in {"mean_rmse", "graph_strength"} for column in order])
    results.to_csv(args.job / "graph_strength_tuning_scores.tsv", sep="\t", index=False, float_format="%.9f")
    winner = results.iloc[0].to_dict()
    decision = {"scope": "enhanced only, tuning blocks", "gamma": 400, "updates": STEP, "tuning_cells": sizes[0],
                "tuning_spots": sizes[1], "ranking": order, "candidate": winner,
                "recheck_shared_settings": winner["graph_strength"] != .05}
    (args.job / "graph_candidate.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(results[["graph_strength", *METRICS]].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"ISOFORM_GRAPH_TUNING_DONE {args.job}", flush=True)


if __name__ == "__main__":
    main()
