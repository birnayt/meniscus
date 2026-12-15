"""Minimal reproducible benchmark script demonstrating Meniscus on any AnnData h5ad file.

Usage:
    python benchmarks/run_anndata_demo.py --input path/to/raw_counts.h5ad --batch-key batch
"""
from __future__ import annotations

import argparse
import time
import anndata as ad
import numpy as np
from meniscus import Meniscus


def main():
    parser = argparse.ArgumentParser(description="Run Meniscus preprocessing on an AnnData h5ad file.")
    parser.add_argument("--input", required=True, help="Path to raw counts .h5ad file")
    parser.add_argument("--batch-key", default=None, help="Optional obs column for batch/donor")
    parser.add_argument("--layer", default=None, help="Optional layer containing raw counts")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cuda, or cpu")
    parser.add_argument("--output", default=None, help="Optional output .h5ad path")
    args = parser.parse_args()

    adata = ad.read_h5ad(args.input)
    t0 = time.perf_counter()
    model = Meniscus(device=args.device, seed=0)
    adata = model.fit_transform(adata, batch_key=args.batch_key, layer=args.layer)
    dt = time.perf_counter() - t0

    print(f"Meniscus completed on {adata.n_obs:,} cells x {adata.n_vars:,} genes in {dt:.2f}s")
    print(f"  Intrinsic rank K*:       {adata.uns['meniscus']['K_star']}")
    print(f"  Distinct lineages M_lin: {adata.uns['meniscus']['M_lin']}")
    print(f"  Median ambient fraction: {float(np.median(adata.obs['meniscus_ambient_fraction'])):.4f}")
    print(f"  Predicted doublet rate:  {float(adata.obs['meniscus_predicted_doublet'].mean()):.4f}")

    if args.output:
        adata.write_h5ad(args.output)
        print(f"Saved processed AnnData to {args.output}")


if __name__ == "__main__":
    main()
