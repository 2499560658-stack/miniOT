import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


GRID_SIZES = (200, 400)
GENE_THRESHOLDS = (1, 50, 100, 200)
ORIGIN = (5722, 4490)
GENE_ID = re.compile(r"(ENSMUSG[0-9]+)(?:\.[0-9]+)?")
TRANSCRIPT_ID = re.compile(r"ENSMUST[0-9]+(?:\.[0-9]+)?|transcript[0-9]+\.[^\s,;]+\.(?:nic|nnic)")
UMI = re.compile(r"[ACGT]+")


def labels(group):
    names = group["categories"].asstr()[:]
    return [str(names[i]) if i >= 0 else "MISSING" for i in group["codes"][:]]


def read_reference(path):
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        cell_id = obs["CellID-original"][:]
        if len(set(cell_id)) != len(cell_id):
            raise ValueError("CellID-original is not unique")
        classes = np.asarray(labels(obs["spot_class"]))
        types = np.asarray(labels(obs["first_type"]))
        keep = (classes == "singlet") & (types != "MISSING")
        xy = np.column_stack([obs["x"][:], obs["y"][:]])[keep]
        regions = np.asarray(labels(obs["region"]))[keep]
        gene_columns = {i: m[1] for i, value in enumerate(handle["raw/var/_index"].asstr()[:])
                        if (m := GENE_ID.fullmatch(value))}
        if len(gene_columns) != len(set(gene_columns.values())):
            raise ValueError("Reference Ensembl gene IDs collide after removing versions")
        return cell_id[keep].tolist(), xy, types[keep], regions, np.flatnonzero(keep), gene_columns


def collect_counts(path, ids, genes):
    lookup = {str(cid): i for i, cid in enumerate(ids)}
    gene_counts = [Counter() for _ in ids]
    transcript_counts = [Counter() for _ in ids]
    matched = np.zeros(len(ids), dtype=np.int64)
    audit = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            audit["allinfo_rows"] += 1
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 13:
                audit["unexpected_columns"] += 1
                continue
            cid = fields[2].strip().removesuffix(".0")
            index = lookup.get(cid)
            if index is None:
                audit["outside_annotated_singlets"] += 1
                continue
            matched[index] += 1
            gene = GENE_ID.fullmatch(fields[1])
            if gene is None or gene[1] not in genes:
                audit["matched_without_shared_gene"] += 1
                continue
            audit["matched_shared_gene_rows"] += 1
            # This audit uses the supplied UMI-filtered file. A missing or
            # non-ACGT UMI is reported separately from usable molecule counts.
            if UMI.fullmatch(fields[4]) is None:
                audit["shared_gene_without_acgt_umi"] += 1
                continue
            gene_counts[index][gene[1]] += 1
            audit["usable_gene_rows"] += 1
            tx = fields[11]
            if fields[9] != "known_ambiguous" and TRANSCRIPT_ID.fullmatch(tx):
                transcript_counts[index][(gene[1], tx)] += 1
                audit["usable_isoform_rows"] += 1
            else:
                audit["usable_gene_without_single_isoform"] += 1
    if audit["unexpected_columns"]:
        raise ValueError(f"Unexpected long-read column counts: {audit['unexpected_columns']}")
    return matched, gene_counts, transcript_counts, audit


def summarize_grid(size, xy, types, regions, gene_counts, tx_counts, gene_n, matched):
    grid = np.floor_divide(xy - ORIGIN, size)
    members = defaultdict(list)
    for i in np.flatnonzero(gene_n > 0):
        members[tuple(map(int, grid[i]))].append(i)

    spots = []
    retained = {threshold: np.zeros(len(xy), dtype=bool) for threshold in GENE_THRESHOLDS}
    summary = {t: {"spots": 0, "spots_with_isoforms": 0} for t in GENE_THRESHOLDS}
    for (gx, gy), indices in sorted(members.items()):
        g = Counter()
        tx = Counter()
        for i in indices:
            g.update(gene_counts[i])
            tx.update(tx_counts[i])
        n = sum(g.values())
        n_tx = sum(tx.values())
        genes_with_isoforms = Counter(gene for gene, _ in tx)
        spots.append({"spot_id": f"{gx}_{gy}", "grid_x": gx, "grid_y": gy,
                      "center_x": ORIGIN[0] + (gx + 0.5) * size,
                      "center_y": ORIGIN[1] + (gy + 0.5) * size,
                      "eligible_cells": len(indices), "gene_umis": n,
                      "isoform_umis": n_tx, "genes_detected": len(g),
                      "isoforms_detected": len(tx),
                      "genes_with_multiple_isoforms": sum(v >= 2 for v in genes_with_isoforms.values())})
        for t in GENE_THRESHOLDS:
            if n >= t:
                retained[t][indices] = True
                summary[t]["spots"] += 1
                summary[t]["spots_with_isoforms"] += int(n_tx > 0)

    groups = []
    for t, mask in retained.items():
        summary[t]["cells"] = int(mask.sum())
        for field, values in (("cell_type", types), ("region", regions)):
            for label in sorted(set(values)):
                subset = values == label
                total = int(subset.sum())
                kept = int((subset & mask).sum())
                groups.append({"min_gene_umis_per_spot": t, "group": field, "label": label,
                               "annotated_singlets": total,
                               "with_any_matched_record": int((subset & (matched > 0)).sum()),
                               "with_usable_gene": int((subset & (gene_n > 0)).sum()),
                               "kept_cells": kept, "fraction_kept": kept / total})

    quantiles = {}
    for field in ("eligible_cells", "gene_umis", "isoform_umis", "genes_with_multiple_isoforms"):
        quantiles[field] = np.percentile([s[field] for s in spots], [0, 25, 50, 75, 100]).tolist()
    return spots, groups, {"thresholds": summary, "spot_quantiles_0_25_50_75_100": quantiles}, members


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_raw_counts(path):
    from scipy.sparse import csr_matrix

    with h5py.File(path, "r") as handle:
        raw = handle["raw/X"]
        if raw.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected raw/X in CSR format")
        data = raw["data"][:]
        if not np.isfinite(data).all() or np.any(data < 0) or np.any(data != np.trunc(data)):
            raise ValueError("raw/X contains invalid counts")
        return csr_matrix((data.astype(np.int64), raw["indices"][:], raw["indptr"][:]), shape=raw.attrs["shape"])


def sparse_spot_matrix(counters, features):
    from scipy.sparse import csr_matrix

    columns = {feature: i for i, feature in enumerate(features)}
    rows, cols, data = [], [], []
    for row, counter in enumerate(counters):
        for feature, count in counter.items():
            rows.append(row)
            cols.append(columns[feature])
            data.append(count)
    return csr_matrix((data, (rows, cols)), shape=(len(counters), len(features)), dtype=np.int64)


def export_inputs(path, spots, members, ids, types, regions, xy, raw_counts, gene_columns, g, tx):
    from scipy.sparse import save_npz

    model, score = path / "model", path / "score"
    model.mkdir(parents=True)
    score.mkdir()
    genes_by_spot, tx_by_spot, truth_by_spot = [], [], []
    cell_spot = {}
    for spot in spots:
        indices = members[(spot["grid_x"], spot["grid_y"])]
        gene_counts, tx_counts = Counter(), Counter()
        for i in indices:
            gene_counts.update(g[i])
            tx_counts.update(tx[i])
            cell_spot[i] = spot["spot_id"]
        genes_by_spot.append(gene_counts)
        tx_by_spot.append(tx_counts)
        truth_by_spot.append(Counter(types[indices]))

    cells = sorted(cell_spot)
    observed_genes = set().union(*(counts.keys() for counts in genes_by_spot))
    ref_columns = [i for i, gene in gene_columns.items() if gene in observed_genes]
    genes = [gene_columns[i] for i in ref_columns]
    transcripts = sorted(set().union(*(counts.keys() for counts in tx_by_spot)))
    x = raw_counts[cells][:, ref_columns]
    y_gene = sparse_spot_matrix(genes_by_spot, genes)
    y_isoform = sparse_spot_matrix(tx_by_spot, transcripts)
    if y_gene.sum() != sum(s["gene_umis"] for s in spots) or y_isoform.sum() != sum(s["isoform_umis"] for s in spots):
        raise ValueError("Exported Y matrices disagree with the coverage audit")
    for name, matrix in (("X", x), ("Y_gene", y_gene), ("Y_isoform", y_isoform)):
        save_npz(model / f"{name}.npz", matrix)
    write_tsv(model / "genes.tsv", [{"gene_id": gene} for gene in genes])
    write_tsv(model / "isoforms.tsv", [{"gene_id": gene, "transcript_id": transcript} for gene, transcript in transcripts])
    write_tsv(model / "cells.tsv", [{"cell_id": ids[i], "cell_type": types[i]} for i in cells])
    write_tsv(model / "spots.tsv", [{k: s[k] for k in ("spot_id", "center_x", "center_y")} for s in spots])
    write_tsv(score / "cell_truth.tsv", [{"cell_id": ids[i], "spot_id": cell_spot[i],
                                         "x": xy[i, 0], "y": xy[i, 1], "region": regions[i]} for i in cells])
    cell_types = sorted(set(types[cells]))
    write_tsv(score / "spot_truth.tsv", [dict(spot_id=s["spot_id"], **{
        label: counts[label] / sum(counts.values()) for label in cell_types
    }) for s, counts in zip(spots, truth_by_spot)])
    return {"X": list(x.shape), "Y_gene": list(y_gene.shape), "Y_isoform": list(y_isoform.shape),
            "cells_with_zero_X_on_common_genes": int((np.asarray(x.sum(axis=1)).ravel() == 0).sum())}


def main():
    parser = argparse.ArgumentParser(description="Audit usable long-read coverage in Sample 1 singlets")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export-min-gene-umis", type=int, choices=GENE_THRESHOLDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    h5ad = args.raw / "Sample1_cellbin_adjusted.h5ad"
    ids, xy, types, regions, raw_rows, gene_columns = read_reference(h5ad)
    matched, g, tx, audit = collect_counts(args.raw / "S1_PB.UMI_filtered.ED4.allinfo.gz", ids, set(gene_columns.values()))
    gene_n = np.array([sum(row.values()) for row in g], dtype=np.int64)
    tx_n = np.array([sum(row.values()) for row in tx], dtype=np.int64)
    if not gene_n.any() or np.any(tx_n > gene_n):
        raise ValueError("Usable gene and isoform counts are inconsistent")
    report = {"annotated_singlets": len(ids), "with_matched_record": int((matched > 0).sum()),
              "matched_rows": int(matched.sum()), "with_usable_gene": int((gene_n > 0).sum()),
              "with_usable_isoform": int((tx_n > 0).sum()), "read_audit": dict(audit),
              "grid_origin": ORIGIN, "grids": {}}
    if args.export_min_gene_umis is not None:
        report["export_min_gene_umis_per_spot"] = args.export_min_gene_umis
        raw_counts = read_raw_counts(h5ad)[raw_rows]
    for size in GRID_SIZES:
        spots, groups, result, members = summarize_grid(size, xy, types, regions, g, tx, gene_n, matched)
        if sum(s["gene_umis"] for s in spots) != gene_n.sum():
            raise ValueError("Grid aggregation changed the total gene count")
        if sum(s["isoform_umis"] for s in spots) != tx_n.sum():
            raise ValueError("Grid aggregation changed the total isoform count")
        report["grids"][size] = result
        write_tsv(args.out / f"grid_{size}_spots.tsv", spots)
        write_tsv(args.out / f"grid_{size}_retention.tsv", groups)
        if args.export_min_gene_umis is not None:
            kept = [s for s in spots if s["gene_umis"] >= args.export_min_gene_umis]
            result["exported_shapes"] = export_inputs(args.out / f"grid_{size}", kept, members,
                ids, types, regions, xy, raw_counts, gene_columns, g, tx)

    summary = json.dumps(report, indent=2)
    (args.out / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print("COVERAGE_AUDIT_DONE")


if __name__ == "__main__":
    main()
