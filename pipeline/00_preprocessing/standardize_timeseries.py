#!/usr/bin/env python3
"""
standardize_timeseries.py -- the one scaling rule applied to every cohort
before any operator is estimated (Methods 4.3): each region's timeseries is
standardized to zero mean and unit variance (ddof = 1) over its full
recording; for HCP, over the four concatenated runs. Every later stage reads
the standardized copies, so truncated recordings and bootstrap resamples are
taken from the standardized series.

The copies are written under <out-root>/<cohort>/ with the same file names and
orientation as the source. A copy that already exists is verified (same
content) rather than overwritten. Also written:
  MANIFEST.csv          file, shape, SHA-256 of source and copy (file names
                        carry subject identifiers: keep with the data)
  MANIFEST_SUMMARY.txt  identifier-free: count, rule, one fingerprint over all copies

  python3 standardize_timeseries.py --cohort HCP --ts-dir <timeseries dir> \
      --ts-suffix _native_timeseries.npy --n-regions 410 \
      [--subjects-csv <list>] --out-root <standardized dir>
"""
import argparse
import datetime as dt
import hashlib
import os
import sys

import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def zscore(X, n_regions):
    """Per-region standardization along the time axis (identified by n_regions)."""
    t_ax = 0 if X.shape[1] == n_regions else 1
    if X.shape[1 - t_ax] != n_regions:
        raise ValueError(f"timeseries {X.shape} has no axis of {n_regions} regions")
    mu = X.mean(axis=t_ax, keepdims=True)
    sd = X.std(axis=t_ax, ddof=1, keepdims=True)
    if np.any(sd == 0):
        raise ValueError("a region has zero variance")
    return (X - mu) / sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--ts-dir", required=True)
    ap.add_argument("--ts-suffix", required=True)
    ap.add_argument("--n-regions", type=int, required=True)
    ap.add_argument("--subjects-csv")
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    files = sorted(f for f in os.listdir(a.ts_dir) if f.endswith(a.ts_suffix))
    if a.subjects_csv:
        d = pd.read_csv(a.subjects_csv, sep="\t" if a.subjects_csv.endswith(".tsv") else ",", dtype=str)
        col = "subject_id" if "subject_id" in d else "participant_id"
        want = {s.replace("sub-", "", 1) for s in d[col].dropna()}
        files = [f for f in files if f[:-len(a.ts_suffix)].replace("sub-", "", 1) in want]
        if len(files) != len(want):
            sys.exit(f"STOP: {len(want)} listed subjects, {len(files)} timeseries found")
    out = os.path.join(a.out_root, a.cohort)
    os.makedirs(out, exist_ok=True)
    rows, n_new, n_same = [], 0, 0
    for f in files:
        src = os.path.join(a.ts_dir, f)
        X = np.load(src).astype(float)
        Z = zscore(X, a.n_regions)
        dst = os.path.join(out, f)
        if os.path.exists(dst):
            if not np.array_equal(np.load(dst), Z):
                sys.exit(f"STOP: staged file differs from a fresh z-scoring: {f} (copies are never overwritten)")
            n_same += 1
        else:
            np.save(dst, Z)
            n_new += 1
        rows.append(dict(file=f, source_shape="x".join(map(str, X.shape)), source_sha256=sha(src),
                         staged_sha256=sha(dst)))
    man = pd.DataFrame(rows)
    man.to_csv(os.path.join(out, "MANIFEST.csv"), index=False)
    fp = hashlib.sha256("".join(sorted(man.staged_sha256)).encode()).hexdigest()[:16]
    summary = (f"cohort {a.cohort}\nfiles {len(man)}\nrule per-region z-score over the whole series, ddof=1\n"
               f"source {a.ts_dir} *{a.ts_suffix}\nfingerprint of the standardized set {fp}\n"
               f"written {dt.datetime.now():%Y-%m-%d %H:%M:%S} (new {n_new}, existing verified {n_same})\n")
    open(os.path.join(out, "MANIFEST_SUMMARY.txt"), "w").write(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
