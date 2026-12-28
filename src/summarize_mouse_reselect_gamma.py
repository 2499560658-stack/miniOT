"""Combine the fixed-graph paired tuning results for gamma 100, 200, and 400."""

import argparse
import json
from pathlib import Path

import pandas as pd


CHECKPOINTS = [3, 10, 25, 50, 75, 100]
METRICS = ["q95", "q95_candidates", "IQR", "IQR_candidates", "top1_pct", "mean_rmse"]


def collect(runs):
    records = []
    reference_split = None
    for gamma, run in runs.items():
        protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
        expected = {"gamma": gamma, "checkpoints": CHECKPOINTS, "updates": 100, "graph_strength": .05,
                    "neighbors": 8, "shrinkage_umis": 5, "edge_support_umis": 0, "learning_rate": .003}
        if any(protocol.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected comparison settings in {run}")
        split = pd.read_csv(run / "tuning/spot_split.tsv", sep="\t", dtype=str).set_index("spot_id", verify_integrity=True)
        if reference_split is not None and not split.equals(reference_split):
            raise ValueError(f"Different tuning blocks in {run}")
        reference_split = split
        scores = pd.read_csv(run / "tuning/checkpoints.tsv", sep="\t").set_index(["method", "updates"], verify_integrity=True)
        for step in CHECKPOINTS:
            gene, iso = scores.loc[("gene", step)], scores.loc[("isoform", step)]
            if any(gene[key] != iso[key] for key in ("cells", "spots")):
                raise ValueError(f"Different scoring counts between methods: {run}, step {step}")
            row = {"gamma": gamma, "updates": step, "cells": int(gene.cells), "spots": int(gene.spots)}
            for key in METRICS:
                row[f"gene_{key}"] = gene[key]
                row[f"isoform_{key}"] = iso[key]
                row[f"delta_{key}"] = iso[key] - gene[key]
            row["same_mean_q95_candidates"] = row["delta_q95_candidates"] == 0
            row["joint_improvement"] = (row["delta_q95"] > 0 and row["delta_IQR"] > 0 and row["delta_mean_rmse"] < 0)
            records.append(row)
    report = pd.DataFrame(records)
    if len(report[["cells", "spots"]].drop_duplicates()) != 1:
        raise ValueError("The scoring cohort sizes differ across checkpoints or gamma values")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for number in (100, 200, 400):
        parser.add_argument(f"--gamma{number}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = collect({100: args.gamma100, 200: args.gamma200, 400: args.gamma400})
    report.to_csv(args.out, sep="\t", index=False, float_format="%.9f", mode="x")
    display = ["gamma", "updates", "delta_q95", "delta_IQR", "delta_mean_rmse", "delta_top1_pct", "joint_improvement"]
    print(report[display].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"GAMMA_COMPARISON_DONE {args.out}")


if __name__ == "__main__":
    main()
