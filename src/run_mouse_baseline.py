"""Fit gene-only comparators on the frozen Sample 1 model inputs."""

import argparse
import importlib.metadata
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz


def normalize(frame, spots, types):
    if not frame.index.is_unique or not frame.columns.is_unique or set(frame.index) != set(spots) or set(frame.columns) != set(types):
        raise ValueError("Predicted spot IDs or cell types do not match the benchmark")
    frame = frame.loc[spots, types].astype(float)
    mass = frame.sum(axis=1)
    if not np.isfinite(frame.to_numpy()).all() or (frame < 0).any().any() or (mass <= 0).any():
        raise ValueError("Invalid predicted cell-type mass")
    return frame.div(mass, axis=0)


def read_inputs(model):
    cells = pd.read_csv(model / "cells.tsv", sep="\t", dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    spots = pd.read_csv(model / "spots.tsv", sep="\t", dtype={"spot_id": str}).set_index("spot_id", verify_integrity=True)
    genes = pd.Index(pd.read_csv(model / "genes.tsv", sep="\t").gene_id, name=None)
    x, y = (load_npz(model / f"{name}.npz").tocsr() for name in ("X", "Y_gene"))
    if x.shape != (len(cells), len(genes)) or y.shape != (len(spots), len(genes)) or not genes.is_unique:
        raise ValueError("Count matrices do not match frozen axis tables")
    for counts in (x, y):
        if not np.isfinite(counts.data).all() or np.any(counts.data < 0) or np.any(counts.data != np.floor(counts.data)):
            raise ValueError("Expected nonnegative integer counts")
    if cells.cell_type.isna().any():
        raise ValueError("Missing cell type label")
    return x, y, cells, spots, genes


def save_coupling(model, out, coupling, cells, spots):
    if coupling.shape != (len(cells), len(spots)) or not np.isfinite(coupling).all() or np.any(coupling < 0):
        raise ValueError("Invalid cell-by-spot coupling")
    for name in ("cells.tsv", "spots.tsv"):
        shutil.copyfile(model / name, out / name)
    np.save(out / "coupling.npy", coupling)


def run_random(model, out, cells, spots, seed):
    import torch
    from scdot_author_log_ot import sinkhorn_inline_log, use_log_forward
    import ddn

    rng = np.random.default_rng(seed)
    cost = torch.from_numpy(rng.random((len(spots), len(cells)))).cuda()
    records = []
    with torch.no_grad(), use_log_forward(ddn, records.append):
        weights = sinkhorn_inline_log(cost[None], gamma=200., eps=1e-6, maxiters=50000)[0]
    if not records[-1]["author_stopping_test_satisfied"]:
        raise RuntimeError("Random Sinkhorn failed its marginal tolerance")
    del cost
    save_coupling(model, out, np.ascontiguousarray(weights.T.cpu().numpy()), cells, spots)
    return {"seed": seed, "cost": "independent uniform [0,1)", "gamma": 200, "solver": records[-1]}


def make_anndata(x, y, cells, spots, genes):
    import anndata as ad

    var = pd.DataFrame(index=genes)
    return (ad.AnnData(x.astype(np.float32), obs=cells.copy(), var=var.copy()),
            ad.AnnData(y.astype(np.float32), obs=spots.copy(), var=var.copy()))


def run_tangram(sc, st, types):
    import scanpy as scanpy
    import tangram as tg
    import torch

    np.random.seed(0)
    torch.manual_seed(0)
    scanpy.pp.normalize_per_cell(sc)
    tg.pp_adatas(sc, st, genes=list(sc.var_names))
    mapping = tg.map_cells_to_space(sc, st, mode="clusters", cluster_label="cell_type", num_epochs=1000,
                                    device="cpu", random_state=0)
    tg.project_cell_annotations(mapping, st, annotation="cell_type")
    return normalize(st.obsm["tangram_ct_pred"], st.obs_names, types), {"version": importlib.metadata.version("tangram-sc"),
              "mode": "clusters", "epochs": 1000, "seed": 0}


def run_destvi(sc, st, types):
    import scvi
    from scvi.model import CondSCVI, DestVI

    scvi.settings.seed = 0
    CondSCVI.setup_anndata(sc, labels_key="cell_type")
    ref = CondSCVI(sc, weight_obs=True)
    print("DESTVI_REFERENCE_TRAINING", flush=True)
    ref.train(max_epochs=50, accelerator="gpu", devices=1)
    DestVI.setup_anndata(st)
    model = DestVI.from_rna_model(st, ref)
    print("DESTVI_SPATIAL_TRAINING", flush=True)
    model.train(max_epochs=50, accelerator="gpu", devices=1)
    return normalize(model.get_proportions(), st.obs_names, types), {
        "version": importlib.metadata.version("scvi-tools"), "epochs_each_stage": 50,
        "seed": 0, "input": "raw integer counts"}


def run_novosparc(model, out, sc, st, cells, spots, types):
    import novosparc
    import scanpy as scanpy
    from novosparc_sinkhorn_budget import InnerSinkhornBudget, runtime_probe

    np.random.seed(0)
    scanpy.pp.normalize_per_cell(sc)
    sc.X = sc.X.toarray()
    coords = spots[["center_x", "center_y"]].to_numpy(dtype=float)
    tissue = novosparc.cm.Tissue(dataset=sc, locations=coords)
    def record_progress(row):
        line = json.dumps(row, allow_nan=False)
        with (out / "inner_sinkhorn_progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    gw = novosparc.rc._GWadjusted
    runtime_probe(gw, record_progress)
    print("NOVOSPARC_LOG_SOLVER_PREFLIGHT_OK", flush=True)
    print("NOVOSPARC_BUILD_COSTS", flush=True)
    tissue.setup_reconstruction(markers_to_use=np.arange(sc.n_vars), atlas_matrix=st.X.toarray(),
                                num_neighbors_s=5, num_neighbors_t=5, verbose=True)
    with InnerSinkhornBudget(gw, record_progress, max_iterations=50000,
                             epsilon=.0005, stage="mouse") as adapter:
        tissue.reconstruct(alpha_linear=.5, epsilon=.0005, search_epsilon=False, random_ini=False, verbose=True)
    coupling = np.asarray(tissue.gw)
    if not adapter.records or not all(r["converged"] for r in adapter.records):
        raise RuntimeError("novoSpaRc failed an inner Sinkhorn convergence check")
    if np.max(np.abs(coupling.sum(axis=1) - 1 / len(cells))) > 1e-6 or np.max(np.abs(coupling.sum(axis=0) - 1 / len(spots))) > 1e-6:
        raise RuntimeError("novoSpaRc coupling failed marginal validation")
    save_coupling(model, out, coupling, cells, spots)
    onehot = (cells.cell_type.to_numpy()[:, None] == np.asarray(types)).astype(float)
    pred = normalize(pd.DataFrame(coupling.T @ onehot, index=spots.index, columns=types), spots.index, types)
    return pred, {"version": importlib.metadata.version("novosparc"), "epsilon": .0005,
                  "alpha_linear": .5, "neighbors": 5, "inner_solver": "POT sinkhorn_log",
                  "inner_runs": adapter.records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("random", "tangram", "destvi", "novosparc"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    x, y, cells, spots, genes = read_inputs(args.model)
    types = sorted(cells.cell_type.unique())
    print("BASELINE_INPUT_READY", args.method, x.shape, y.shape, flush=True)
    if args.method == "random":
        details = run_random(args.model, args.out, cells, spots, args.seed)
    else:
        sc, st = make_anndata(x, y, cells, spots, genes)
        if args.method == "tangram":
            pred, details = run_tangram(sc, st, types)
        elif args.method == "destvi":
            pred, details = run_destvi(sc, st, types)
        else:
            pred, details = run_novosparc(args.model, args.out, sc, st, cells, spots, types)
        pred.to_csv(args.out / "proportions.tsv", sep="\t", index_label="spot_id")
    (args.out / "protocol.json").write_text(json.dumps({"method": args.method, "model": str(args.model.resolve()),
        "cells": len(cells), "spots": len(spots), "genes": len(genes), **details}, indent=2), encoding="utf-8")
    print(f"BASELINE_DONE {args.method} {args.out}", flush=True)


if __name__ == "__main__":
    main()
