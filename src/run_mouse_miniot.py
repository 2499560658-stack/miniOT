"""Paired Sample 1 miniOT run using the existing scDOT transport layer.

Training reads the frozen model directory. The score directory is used by the
separate evaluation tool after predictions have been written.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz, save_npz


NEIGHBORS = 8
SHRINKAGE_UMIS = 5.0
GRAPH_STRENGTH = 0.05
GAMMA = 200.0
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.01
INNER_TOLERANCE = 1e-6
INNER_MAX_ITERATIONS = 50000


def totals(matrix):
    return np.asarray(matrix.sum(axis=1)).ravel()


def row_normalize(matrix, norm):
    if np.any(norm <= 0):
        raise ValueError("An expression profile has zero mass")
    return matrix.multiply((1.0 / norm)[:, None]).tocsr()


def usage_laplacian(counts, isoforms, neighbors, shrinkage, edge_support_umis=0, edge_support_prior=5):
    gene_index, genes = pd.factorize(isoforms["gene_id"], sort=True)
    multiform = np.bincount(gene_index)[gene_index] > 1
    counts = counts[:, multiform].astype(np.float32)
    gene_index, genes = pd.factorize(isoforms.loc[multiform, "gene_id"], sort=True)
    n_spots, n_tx = counts.shape
    if n_spots < 2 or n_tx == 0:
        raise ValueError("Too few spots or multi-isoform genes to build the graph")
    tx_index = np.arange(n_tx)
    incidence = csr_matrix((np.ones(n_tx, np.float32), (tx_index, gene_index)), shape=(n_tx, len(genes)))
    depth = (counts @ incidence).tocsr()
    pooled_depth = np.asarray(depth.sum(axis=0)).ravel()[gene_index]
    pooled = np.asarray(counts.sum(axis=0)).ravel() / pooled_depth
    expected = depth @ incidence.T.multiply(pooled)
    residual = (counts - expected).tocoo()
    local_depth = np.asarray(depth[residual.row, gene_index[residual.col]]).ravel()
    features = csr_matrix((residual.data / (local_depth + shrinkage), (residual.row, residual.col)),
                          shape=counts.shape)
    # Zero feature rows stay isolated, including spots with no observed usage contrast.
    norm = np.sqrt(totals(features.power(2)))
    features = row_normalize(features, np.where(norm > 0, norm, 1))
    similarity = (features @ features.T).toarray()
    if edge_support_umis:
        covered = depth.copy()
        covered.data = (covered.data >= edge_support_umis).astype(np.float32)
        covered.eliminate_zeros()
        shared = (covered @ covered.T).toarray()
        similarity *= shared / (shared + edge_support_prior)
    np.fill_diagonal(similarity, -np.inf)
    k = min(neighbors, n_spots - 1)
    candidates = np.argpartition(similarity, -k, axis=1)[:, -k:]
    values = np.maximum(np.take_along_axis(similarity, candidates, axis=1), 0)
    graph = csr_matrix((values.ravel(), (np.repeat(np.arange(n_spots), k), candidates.ravel())),
                       shape=similarity.shape)
    graph.eliminate_zeros()
    graph = graph.maximum(graph.T)
    degree = totals(graph)
    stats = {"multi_isoform_genes": len(genes), "isoform_features": n_tx,
             "undirected_edges": graph.nnz // 2, "isolated_spots": int((degree == 0).sum())}
    if edge_support_umis:
        row, col = graph.nonzero()
        stats["edge_shared_genes_q10_q50_q90"] = np.percentile(shared[row, col], [10, 50, 90]).tolist() if len(row) else []
    return (diags(degree) - graph).tocsr(), stats


def deconvolve(y, signature, laplacian, strength):
    """Use the existing workflow's nonnegative FISTA objective and graph scaling."""
    gram = signature @ signature.T
    cross = np.asarray(y @ signature.T)
    spectral = np.linalg.eigvalsh(gram)[-1]
    degree = laplacian.diagonal().max()
    penalty = strength * spectral / degree if degree > 0 else 0.0
    step = 1 / (spectral + 2 * penalty * degree)
    w = accelerated = np.zeros_like(cross)
    cross_norm = np.linalg.norm(cross)
    if cross_norm == 0 or not np.isfinite(step):
        raise ValueError("Gene signature and spatial counts do not have usable overlap")
    momentum = 1.0
    for iteration in range(1, 10001):
        gradient = accelerated @ gram - cross + penalty * (laplacian @ accelerated)
        updated = np.maximum(accelerated - step * gradient, 0)
        if iteration % 25 == 0:
            gradient = updated @ gram - cross + penalty * (laplacian @ updated)
            projected = (updated - np.maximum(updated - step * gradient, 0)) / step
            ratio = float(np.linalg.norm(projected) / cross_norm)
            if ratio < 1e-6:
                mass = updated.sum(axis=1, keepdims=True)
                if np.any(mass <= 0):
                    raise ValueError("Deconvolution left a spot with zero predicted abundance")
                return updated / mass, {"iterations": iteration, "projected_gradient_ratio": ratio}
        next_momentum = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
        accelerated = updated + (momentum - 1) / next_momentum * (updated - w)
        w, momentum = updated, next_momentum
    raise RuntimeError("Deconvolution did not meet its projected gradient tolerance")


def cosine_cost(x, y):
    x, y = x.astype(np.float32), y.astype(np.float32)
    x = row_normalize(x, np.sqrt(totals(x.power(2))))
    y = row_normalize(y, np.sqrt(totals(y.power(2))))
    cost = np.empty((y.shape[0], x.shape[0]), dtype=np.float32)
    x_transpose = x.T.tocsr()
    for start in range(0, len(cost), 64):
        end = min(start + 64, len(cost))
        cost[start:end] = 1 - (y[start:end] @ x_transpose).toarray()
    np.clip(cost, 0, 1, out=cost)
    if not np.isfinite(cost).all():
        raise ValueError("Nonfinite cosine cost")
    return cost


def prepare(model, neighbors, shrinkage, strength, edge_support_umis, edge_support_prior, isoform_only=False):
    cells = pd.read_csv(model / "cells.tsv", sep="\t", dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    spots = pd.read_csv(model / "spots.tsv", sep="\t", dtype={"spot_id": str}).set_index("spot_id", verify_integrity=True)
    genes = pd.read_csv(model / "genes.tsv", sep="\t")
    isoforms = pd.read_csv(model / "isoforms.tsv", sep="\t")
    x, y, tx = (load_npz(model / f"{name}.npz").tocsr() for name in ("X", "Y_gene", "Y_isoform"))
    if x.shape != (len(cells), len(genes)) or y.shape != (len(spots), len(genes)) or tx.shape != (len(spots), len(isoforms)):
        raise ValueError("Matrix shapes do not match the cell, spot, and feature tables")
    if cells["cell_type"].isna().any() or genes["gene_id"].duplicated().any() or isoforms.duplicated().any():
        raise ValueError("Missing labels or duplicate features")
    if not set(isoforms["gene_id"]) <= set(genes["gene_id"]):
        raise ValueError("Isoform parent gene not in Y_gene")
    for matrix in (x, y, tx):
        if np.any(matrix.data < 0) or not np.isfinite(matrix.data).all():
            raise ValueError("Invalid input counts")

    types = sorted(cells["cell_type"].unique())
    onehot = (cells["cell_type"].to_numpy()[:, None] == np.asarray(types)).astype(np.float64)
    x_rel = row_normalize(x, totals(x))
    signature = np.asarray((x_rel.T @ onehot).T) / onehot.sum(axis=0)[:, None]
    y_rel = row_normalize(y, totals(y))
    graph, graph_stats = usage_laplacian(tx, isoforms, neighbors, shrinkage, edge_support_umis, edge_support_prior)
    graphs = [("isoform", graph)]
    if not isoform_only:
        graphs.insert(0, ("gene", csr_matrix(graph.shape)))
    targets = {}
    for name, laplacian in graphs:
        target, stats = deconvolve(y_rel, signature, laplacian, strength)
        targets[name] = (target, stats)
    return spots.index, types, onehot, targets, graph, graph_stats, cosine_cost(x, y)


def train(initial, onehot, target, updates, checkpoints, save, gamma, learning_rate):
    import torch
    import ddn
    from scdot_author_log_ot import use_log_forward

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    cost = torch.nn.Parameter(torch.tensor(initial, dtype=torch.float64, device=device))
    cell_types = torch.as_tensor(onehot, dtype=cost.dtype, device=device)
    goal = torch.as_tensor(target, dtype=cost.dtype, device=device)
    same = torch.ones(len(goal), dtype=cost.dtype, device=device)
    optimizer = torch.optim.AdamW([cost], lr=learning_rate, weight_decay=WEIGHT_DECAY)
    layer = ddn.OptimalTransportLayer(gamma=gamma, eps=INNER_TOLERANCE, maxiters=INNER_MAX_ITERATIONS, method="approx").to(device)
    history = []
    inner = {}

    def record(result):
        if not result["author_stopping_test_satisfied"]:
            raise RuntimeError(f"Transport solve reached its iteration limit: {result}")
        inner.update(result)

    with use_log_forward(ddn, record):
        for i in range(updates):
            optimizer.zero_grad(set_to_none=True)
            weights = layer(cost)
            proportions = (weights @ cell_types) / weights.sum(dim=1, keepdim=True)
            loss = torch.nn.functional.cosine_embedding_loss(proportions, goal, same)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite transport loss")
            loss.backward()
            if not torch.isfinite(cost.grad).all():
                raise ValueError("Nonfinite transport gradient")
            optimizer.step()
            step = {"update": i + 1, "loss": loss.item(), **inner}
            history.append(step)
            print(json.dumps(step), flush=True)
            del loss, weights, proportions
            if i + 1 in checkpoints or i + 1 == updates:
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    weights = layer(cost)
                    counts = weights @ cell_types
                    proportions = counts / counts.sum(dim=1, keepdim=True)
                save(i + 1, np.ascontiguousarray(weights.T.cpu().numpy()), proportions.cpu().numpy(), history, inner)
                del weights, counts, proportions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[])
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--neighbors", type=int, default=NEIGHBORS)
    parser.add_argument("--shrinkage-umis", type=float, default=SHRINKAGE_UMIS)
    parser.add_argument("--graph-strength", type=float, default=GRAPH_STRENGTH)
    parser.add_argument("--edge-support-umis", type=int, default=0)
    parser.add_argument("--edge-support-prior", type=float, default=5)
    parser.add_argument("--isoform-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if any(not 1 <= step <= args.updates for step in args.checkpoints):
        parser.error("Checkpoints must fall within 1..updates")
    if args.neighbors < 1 or not all(np.isfinite(p) and p > 0 for p in (args.gamma, args.learning_rate, args.shrinkage_umis)) or not np.isfinite(args.graph_strength) or args.graph_strength < 0:
        parser.error("Invalid transport or graph parameters")
    if args.edge_support_umis < 0 or not np.isfinite(args.edge_support_prior) or args.edge_support_prior <= 0:
        parser.error("Invalid edge support parameters")
    if not args.prepare_only:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for transport training")

    args.out.mkdir(parents=True, exist_ok=False)
    spots, types, onehot, targets, graph, graph_stats, initial = prepare(
        args.model, args.neighbors, args.shrinkage_umis, args.graph_strength,
        args.edge_support_umis, args.edge_support_prior, isoform_only=args.isoform_only)
    protocol = {"model_path": str(args.model.resolve()), "spot_by_cell_cost_shape": list(initial.shape),
                "graph": graph_stats, "neighbors": args.neighbors, "graph_strength": args.graph_strength,
                "shrinkage_umis": args.shrinkage_umis, "gamma": args.gamma, "learning_rate": args.learning_rate,
                "edge_support_umis": args.edge_support_umis, "edge_support_prior": args.edge_support_prior,
                "weight_decay": WEIGHT_DECAY, "inner_tolerance": INNER_TOLERANCE, "updates": args.updates,
                "checkpoints": sorted(set(args.checkpoints) | {args.updates}),
                "marginals": "uniform cell and spot mass", "prepare_only": args.prepare_only,
                "deconvolution": {name: stats for name, (_, stats) in targets.items()}}
    if args.isoform_only:
        protocol["variants"] = ["isoform"]
    else:
        protocol["mean_target_absolute_change"] = float(np.abs(targets["gene"][0] - targets["isoform"][0]).mean())
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    save_npz(args.out / "usage_laplacian.npz", graph)
    print("ISOFORM_INPUTS_READY" if args.isoform_only else "PAIRED_INPUTS_READY", json.dumps(protocol), flush=True)
    for name, (target, _) in targets.items():
        path = args.out / name
        path.mkdir()
        pd.DataFrame(target, index=spots, columns=types).to_csv(path / "target.tsv", sep="\t")
        if not args.prepare_only:
            print("MINIOT_TRAINING", name, flush=True)
            def save(step, weights, pred, history, final_solve):
                dest = path if step == args.updates else path / f"step_{step:03d}"
                dest.mkdir(exist_ok=(dest == path))
                for filename in ("cells.tsv", "spots.tsv"):
                    shutil.copyfile(args.model / filename, dest / filename)
                np.save(dest / "coupling.npy", weights)
                pd.DataFrame(pred, index=spots, columns=types).to_csv(dest / "proportions.tsv", sep="\t")
                (dest / "training.json").write_text(json.dumps({"updates": history, "final_solve": final_solve}, indent=2) + "\n", encoding="utf-8")
                print(f"CHECKPOINT_SAVED {name} {step}", flush=True)

            train(initial, onehot, target, args.updates, set(args.checkpoints), save, args.gamma, args.learning_rate)
            import torch
            torch.cuda.empty_cache()
    finished = "MINIOT_ISOFORM_DONE" if args.isoform_only else "MINIOT_PAIR_DONE"
    print("PREPARE_DONE" if args.prepare_only else finished, flush=True)


if __name__ == "__main__":
    main()
