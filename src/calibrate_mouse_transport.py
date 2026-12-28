"""Tune post-fit mouse transport calibration and score the locked holdout."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from plot_mouse_paper import spatial_holdout
from score_candidate_coverage import RULES, coverage_by_cell
from score_mouse_benchmark import align, indexed, proportions, read_coupling


THETAS = (0.0, 0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0)
METHODS = {"gene": "miniOT-gene", "isoform": "miniOT-gene+iso"}


def calibrate(weights, codes, target, max_iterations=1000):
    """Balance the estimated composition, then scale each cell-type block."""
    spot_mass = weights.sum(axis=0)
    cell_mass = weights.sum(axis=1)
    type_mass = np.bincount(codes, weights=cell_mass, minlength=target.shape[1])
    if any(not np.isfinite(mass).all() or (mass <= 0).any()
           for mass in (spot_mass, cell_mass, type_mass)):
        raise ValueError("All spot, cell and cell-type masses must be positive and finite")
    # Match the calibration used in the earlier simulation.
    desired = (1 - 1e-6) * spot_mass[:, None] * target
    desired += 1e-6 * np.outer(spot_mass, type_mass) / spot_mass.sum()
    for _ in range(1000):
        desired *= type_mass / desired.sum(axis=0)
        desired *= (spot_mass / desired.sum(axis=1))[:, None]
        if np.max(np.abs(desired.sum(axis=0) - type_mass)) < 1e-12:
            break
    else:
        raise RuntimeError("Could not balance the estimated spot-by-type composition")

    adjusted = np.empty(weights.shape, dtype=np.float64)
    for code in range(target.shape[1]):
        indices = np.flatnonzero(codes == code)
        block = np.ascontiguousarray(weights[indices])
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("Invalid transport weights")
        scale = np.ones(len(indices))
        for iteration in range(1, max_iterations + 1):
            column_sum = block.T @ scale
            if (column_sum <= 0).any():
                raise ValueError(f"Cell type {code} has no transport support at an expected spot")
            column_scale = desired[:, code] / column_sum
            scale = cell_mass[indices] / (block @ column_scale)
            if iteration % 10 == 0:
                error = np.max(np.abs(column_scale * (block.T @ scale) - desired[:, code]))
                if error <= 1e-10:
                    break
                if iteration % 1000 == 0:
                    print(f"CALIBRATION_TYPE_PROGRESS {code} {iteration} {error:.6e}", flush=True)
        else:
            raise RuntimeError(f"Cell type {code} did not converge after {iteration} iterations; error={error:.6e}")
        block *= scale[:, None]
        block *= column_scale
        adjusted[indices] = block
        print(f"CALIBRATION_TYPE_DONE {code} {iteration}", flush=True)
    np.testing.assert_allclose(adjusted.sum(axis=0), spot_mass, atol=1e-9, rtol=0)
    np.testing.assert_allclose(adjusted.sum(axis=1), cell_mass, atol=1e-12, rtol=0)
    return adjusted


def score(weights, adjusted, theta, onehot, origins, truth, spot_mask, output=None):
    cell_mask = spot_mask[origins]
    shape = truth.shape
    masses = np.zeros(shape)
    hits = np.zeros(len(RULES), dtype=np.int64)
    sizes = np.zeros_like(hits)
    top1 = 0
    for start in range(0, len(weights), 256):
        stop = min(start + 256, len(weights))
        rows = slice(start, stop)
        if theta == 0:
            block = weights[rows]
        elif theta == 1:
            block = adjusted[rows]
        else:
            block = (1 - theta) * weights[rows] + theta * adjusted[rows]
        masses += block.T @ onehot[rows]
        selected = cell_mask[rows]
        if selected.any():
            found, candidates, first = coverage_by_cell(
                block[selected], origins[rows][selected], include_top1=True)
            hits += found.sum(axis=0)
            sizes += candidates.sum(axis=0)
            top1 += int(first.sum())
        if output is not None:
            output[rows] = block
    if (masses.sum(axis=1) <= 0).any():
        raise ValueError("A spot has no predicted mass")
    prediction = masses / masses.sum(axis=1, keepdims=True)
    errors = np.sqrt(np.mean((prediction[spot_mask] - truth[spot_mask]) ** 2, axis=1))
    n = int(cell_mask.sum())
    metrics = {
        "theta": theta, "cells": n, "spots": int(spot_mask.sum()), "mean_rmse": float(errors.mean()),
        "top1_pct": 100 * top1 / n,
        **{rule: 100 * int(hits[i]) / n for i, rule in enumerate(RULES)},
        **{f"{rule}_candidates": int(sizes[i]) / n for i, rule in enumerate(RULES)},
    }
    return metrics, prediction, errors


def load_run(job, method, cells, spots, truth):
    run = job / method
    checkpoint = run / "step_003" if (run / "step_003").exists() else run
    weights = read_coupling(checkpoint, cells.index, spots.index)
    if weights is None:
        raise FileNotFoundError(f"Missing coupling in {checkpoint}")
    return weights, checkpoint, proportions(run / "target.tsv", truth)


def resume_isoform(previous, source, out, cells, spots, truth, onehot, origins, heldout):
    lock = json.loads((previous / "theta_lock.json").read_text(encoding="utf-8"))
    tuning = pd.read_csv(previous / "theta_tuning.tsv", sep="\t")
    if (Path(lock["source_job"]).resolve() != source.resolve()
            or lock["selected_on"] != METHODS["isoform"]
            or tuple(tuning.theta) != THETAS or not np.isfinite(tuning.mean_rmse).all()
            or lock["theta"] != tuning.sort_values(["mean_rmse", "theta"]).iloc[0].theta):
        raise ValueError("Prior results do not match the locked tuning protocol")
    dest = previous / "isoform"
    weights = read_coupling(dest, cells.index, spots.index)
    if weights is None:
        raise FileNotFoundError(f"Missing calibrated coupling in {dest}")
    metrics, pred, errors = score(weights, None, 0, onehot, origins, truth.to_numpy(dtype=float), heldout)
    np.testing.assert_allclose(pred, proportions(dest / "proportions.tsv", truth), atol=1e-10, rtol=0)
    metrics["theta"] = lock["theta"]
    shutil.copytree(dest, out / "isoform")
    for filename in ("theta_lock.json", "theta_tuning.tsv"):
        shutil.copyfile(previous / filename, out / filename)
    print(f"ISOFORM_REUSED {dest}", flush=True)
    return lock["theta"], metrics, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "job", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Reuse tuning and completed isoform output from a prior run")
    args = parser.parse_args()
    cells = indexed(args.grid / "model/cells.tsv", "cell_id")
    spots = indexed(args.grid / "model/spots.tsv", "spot_id")
    cell_truth = align(indexed(args.grid / "score/cell_truth.tsv", "cell_id"), cells.index, args.grid)
    truth = align(indexed(args.grid / "score/spot_truth.tsv", "spot_id"), spots.index, args.grid)
    origins = spots.index.get_indexer(cell_truth.spot_id)
    codes = truth.columns.get_indexer(cells.cell_type)
    if (origins < 0).any() or (codes < 0).any():
        raise ValueError("Unknown truth spot or cell type")
    heldout = spatial_holdout(spots)
    prior_split = indexed(args.job / "tuning/spot_split.tsv", "spot_id")
    split = pd.Series(np.where(heldout, "holdout", "tuning"), index=spots.index, name="split")
    if not prior_split["split"].equals(split) or (int(heldout[origins].sum()), int(heldout.sum())) != (7963, 554):
        raise ValueError("Reference run used a different tuning split")
    onehot = (codes[:, None] == np.arange(len(truth.columns))).astype(float)
    truth_values = truth.to_numpy(dtype=float)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.resume is not None:
        theta, metrics, errors = resume_isoform(
            args.resume, args.job, args.out, cells, spots, truth, onehot, origins, heldout)
        holdout_rows = [{"method": METHODS["isoform"], **metrics}]
        rmse = pd.DataFrame({METHODS["isoform"]: errors}, index=spots.index[heldout])
        finish_gene(args, theta, cells, spots, truth, codes, onehot, origins, heldout, holdout_rows, rmse)
        return

    weights, checkpoint, target = load_run(args.job, "isoform", cells, spots, truth)
    adjusted = calibrate(weights, codes, target, max_iterations=20000)
    rows = []
    for theta in THETAS:
        metrics, pred, _ = score(weights, adjusted, theta, onehot, origins, truth_values, ~heldout)
        if theta == 0:
            np.testing.assert_allclose(pred, proportions(checkpoint / "proportions.tsv", truth), atol=1e-10, rtol=0)
        rows.append(metrics)
        print(f"THETA_TUNED {json.dumps(metrics)}", flush=True)
    pd.DataFrame(rows).to_csv(args.out / "theta_tuning.tsv", sep="\t", index=False, float_format="%.12f")
    best = min(rows, key=lambda row: (row["mean_rmse"], row["theta"]))
    theta = best["theta"]
    lock = {"selected_on": METHODS["isoform"], "criterion": "minimum tuning mean per-spot RMSE",
            "tie_break": "smaller theta", "source_job": str(args.job), **best}
    (args.out / "theta_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"THETA_LOCKED {theta:.2f}", flush=True)

    metrics, errors = save_holdout(args, "isoform", weights, adjusted, theta, onehot, origins, spots, truth, heldout)
    del adjusted, weights
    holdout_rows = [{"method": METHODS["isoform"], **metrics}]
    rmse = pd.DataFrame({METHODS["isoform"]: errors}, index=spots.index[heldout])
    finish_gene(args, theta, cells, spots, truth, codes, onehot, origins, heldout, holdout_rows, rmse)


def save_holdout(args, method, weights, adjusted, theta, onehot, origins, spots, truth, heldout):
    dest = args.out / method
    dest.mkdir()
    output = np.lib.format.open_memmap(dest / "coupling.npy", mode="w+", dtype=np.float64, shape=weights.shape)
    metrics, prediction, errors = score(weights, adjusted, theta, onehot, origins, truth.to_numpy(dtype=float), heldout, output)
    output.flush()
    del output
    for filename in ("cells.tsv", "spots.tsv"):
        shutil.copyfile(args.grid / "model" / filename, dest / filename)
    pd.DataFrame(prediction, index=spots.index, columns=truth.columns).to_csv(dest / "proportions.tsv", sep="\t")
    return metrics, errors


def finish_gene(args, theta, cells, spots, truth, codes, onehot, origins, heldout, holdout_rows, rmse):
    weights, _, target = load_run(args.job, "gene", cells, spots, truth)
    adjusted = calibrate(weights, codes, target, max_iterations=20000) if theta else None
    metrics, errors = save_holdout(args, "gene", weights, adjusted, theta, onehot, origins, spots, truth, heldout)
    holdout_rows.append({"method": METHODS["gene"], **metrics})
    rmse[METHODS["gene"]] = errors
    pd.DataFrame(holdout_rows[::-1]).to_csv(args.out / "holdout_metrics.tsv", sep="\t", index=False, float_format="%.12f")
    rmse[list(METHODS.values())].to_csv(args.out / "holdout_spot_rmse.tsv", sep="\t")
    print(f"MOUSE_CALIBRATION_DONE {args.out}", flush=True)


if __name__ == "__main__":
    main()
