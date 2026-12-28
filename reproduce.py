"""Reproduce the Sample 1 experiment. Launch from any directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"
WORK = ROOT / "work"
GRID = WORK / "grid_200"
REF = ROOT / "reference"
CAL = WORK / "calibrated"
URL = "https://github.com/2499560658-stack/miniOT/releases/download/sample1-v1/"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")


def run(script, *args):
    cmd = [sys.executable, "-B", str(ROOT / "src" / (script + ".py")), *map(str, args)]
    print("Running", script, *args, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(name, target, expected):
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL + name, timeout=120) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out, 1024 * 1024)
            if digest(partial) != expected:
                raise OSError("SHA256 mismatch: " + name)
            partial.replace(target)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def data():
    manifest = json.loads((DATA / "parts.json").read_text())
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split()
        path = DATA / filename
        if not path.exists():
            cache = DATA / ".downloads"
            cache.mkdir(exist_ok=True)
            for item in manifest[filename]:
                piece = cache / item["name"]
                if not piece.exists() or digest(piece) != item["sha256"]:
                    print("Downloading", piece.name, flush=True)
                    download(piece.name, piece, item["sha256"])
            joined = path.with_suffix(path.suffix + ".part")
            with joined.open("wb") as output:
                for item in manifest[filename]:
                    with (cache / item["name"]).open("rb") as source:
                        shutil.copyfileobj(source, output, 1024 * 1024)
            if digest(joined) != expected:
                raise ValueError("Reassembled file checksum mismatch: " + filename)
            joined.replace(path)
        if digest(path) != expected:
            raise ValueError("Checksum mismatch: " + filename)
        print("SHA256 OK", filename, flush=True)


def prepare():
    data()
    if not (WORK / "summary.json").is_file():
        run("audit_coverage", "--raw", DATA, "--out", WORK, "--export-min-gene-umis", 50)
    from scipy.sparse import load_npz
    for name, shape in {"X": (32289, 16978), "Y_gene": (2494, 16978), "Y_isoform": (2494, 31942)}.items():
        matrix = load_npz(GRID / "model" / (name + ".npz"))
        if matrix.shape != shape:
            raise ValueError(f"Unexpected {name} shape: {matrix.shape}")


def fit(folder, gamma=400, strength=.05, neighbors=8, sweep=False):
    args = ["--model", GRID / "model", "--out", folder, "--gamma", gamma, "--learning-rate", .003,
            "--neighbors", neighbors, "--shrinkage-umis", 5, "--graph-strength", strength,
            "--edge-support-umis", 0, "--updates", 100 if sweep else 3]
    if sweep:
        args.extend(["--checkpoints", 3, 10, 25, 50, 75, 100])
    elif strength != .05 or neighbors != 8:
        args.append("--isoform-only")
    run("run_mouse_miniot", *args)


def tune():
    import pandas as pd
    jobs = {g: WORK / f"gamma_{g}" for g in (100, 200, 400)}
    for gamma, folder in jobs.items():
        fit(folder, gamma=gamma, sweep=True)
        run("score_mouse_reselect", "--grid", GRID, "--job", folder, "--gamma", gamma)
    report = WORK / "reselect_gamma_comparison.tsv"
    run("summarize_mouse_reselect_gamma", "--gamma100", jobs[100], "--gamma200", jobs[200],
        "--gamma400", jobs[400], "--out", report)
    winner = pd.read_table(report).sort_values("isoform_mean_rmse").iloc[0]
    if (winner.gamma, winner.updates) != (400, 3):
        raise ValueError("Training selection differs from recorded result")
    for strength in (.01, .025):
        fit(WORK / f"graph_{strength}", strength=strength)
    for neighbors in (4, 12):
        fit(WORK / f"neighbors_{neighbors}", neighbors=neighbors)
    for name in ("score_mouse_isoform_graph_rmse", "score_mouse_isoform_neighbors"):
        run(name, "--grid", GRID, "--job", WORK, "--reference", jobs[400])
    for filename, key, expected in (("graph_strength_tuning_scores.tsv", "graph_strength", .05),
                                    ("neighbor_sensitivity.tsv", "neighbors", 8)):
        if pd.read_table(WORK / filename).sort_values("mean_rmse").iloc[0][key] != expected:
            raise ValueError(f"Selection differs from recorded {key}")


def train():
    import numpy as np
    import pandas as pd
    from plot_mouse_paper import spatial_holdout
    job = WORK / "gamma_400"
    if not (job / "tuning/spot_split.tsv").is_file():
        job = WORK / "locked"
        fit(job)
        spots = pd.read_table(GRID / "model/spots.tsv", index_col="spot_id")
        split = pd.Series(np.where(spatial_holdout(spots), "holdout", "tuning"), index=spots.index, name="split")
        (job / "tuning").mkdir()
        split.to_csv(job / "tuning/spot_split.tsv", sep="\t")
    run("calibrate_mouse_transport", "--grid", GRID, "--job", job, "--out", CAL)
    if json.loads((CAL / "theta_lock.json").read_text())["theta"] != .25:
        raise ValueError("Calibration differs from recorded theta")
    metrics = pd.read_table(CAL / "holdout_metrics.tsv", index_col="method")
    print(metrics.to_string())
    np.testing.assert_allclose(metrics.loc[["miniOT-gene+iso", "miniOT-gene"], "mean_rmse"],
                               [.078663, .078397], atol=1e-5, rtol=0)
    np.testing.assert_allclose(metrics.loc[["miniOT-gene+iso", "miniOT-gene"], "q90"],
                               [77.28, 76.13], atol=.02, rtol=0)


def check_step2():
    import pandas as pd
    for name in ("candidate_details", "summary", "cell_pairs", "spot_pairs"):
        path = WORK / "step2" / ("" if name == "candidate_details" else "cells") / (name + ".tsv")
        def read(file):
            frame = pd.read_table(file)
            return frame.sort_values(list(frame.columns)).reset_index(drop=True)
        pd.testing.assert_frame_equal(read(path), read(REF / path.name), atol=1e-8, rtol=1e-6)
        print(name, "OK")


def step2(saved=False):
    args = ["--proportions", REF / "isoform_4485236_proportions.tsv"] if saved else []
    run("mouse_iso_step2", *args)
    run("check_iso_neighborhoods", *args)
    check_step2()


def baseline(method):
    seeds = range(3) if method == "random" else [0]
    for seed in seeds:
        dest = WORK / method / f"seed_{seed}" if method == "random" else WORK / method
        run("run_mouse_baseline", "--model", GRID / "model", "--method", method, "--seed", seed, "--out", dest)


def figures():
    args = ["--grid", GRID, "--calibrated", CAL, "--novosparc", WORK / "novosparc"]
    run("plot_mouse_coverage_comparison", *args, "--random", WORK / "random", "--out", WORK / "coverage")
    run("plot_mouse_rmse_boxplot", *args, "--destvi", WORK / "destvi", "--tangram", WORK / "tangram",
        "--out", WORK / "rmse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["data", "prepare", "quick", "tune", "train", "step2", "check",
                                         "random", "novosparc", "tangram", "destvi", "figures", "full"])
    stage = parser.parse_args().stage
    if stage == "quick":
        prepare()
        step2(saved=True)
    elif stage == "full":
        prepare()
        tune()
        train()
        step2()
    elif stage in ("random", "novosparc", "tangram", "destvi"):
        baseline(stage)
    else:
        {"data": data, "prepare": prepare, "tune": tune, "train": train, "step2": step2,
         "check": check_step2, "figures": figures}[stage]()
