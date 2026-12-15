# SABRE-SL

SABRE-SL ranks candidate synthetic lethal partners for a gene without observed training interactions. The repository name SABH-SL refers to the signed-axis bilinear head (SABH). The Python package uses the manuscript model name, SABRE-SL.

Each of four branches produces 65 coordinates per gene. The scoring head combines an endpoint bias with 32 positive and 32 negative product terms. The default model averages the branch logits and uses ranking supervision. L-Net is disabled in all command-line configurations.

## Installation and quick check

Use a virtual environment. For GPU training, install a CUDA-enabled PyTorch build compatible with your system before installing this package. Run these commands from the repository root.

    python -m pip install -e .
    python -m unittest discover -s tests -v
    python -m sabre_sl.train --help

The tests use synthetic inputs on CPU. The local verification environment used Python 3.13.5, PyTorch 2.11.0+cu128, NumPy 2.4.6, pandas 2.2.3, SciPy 1.17.1 and scikit-learn 1.9.0.

## Data and verification

This code release includes split counts and SHA-256 digests in [data/manifest.csv](data/manifest.csv). The underlying datasets, processed features, pair labels and saved predictions are distributed separately from the code. Redistribution permissions have not been established. The manifest alone cannot reconstruct the splits.

With access to the review files, run the following command without Python optimization flags.

    python -m sabre_sl.verify /path/to/review

The directory must contain audit_data.npz, manifest.csv, folds.csv and hits.csv. The verifier checks the nine CV2 splits, five primary metrics per fold, external pair exclusions and directed hits. The reference files yield 53 directed hits from 49 distinct pairs. Paired fusion comparisons use saved fold summaries. Verification does not retrain the models.

## Training

    python -m sabre_sl.train /path/to/features.npz --audit /path/to/review/audit_data.npz --model SABRE-SL

Training requires CUDA. The command prints fold metrics for three partitions with three folds each. The ensemble uses seeds 883 and 911 with the fold index added. Run one configuration per invocation.

| Model argument | Change from the default |
| --- | --- |
| Concat-Bilinear | Score concatenated representations with a shared bilinear head |
| "Gated Fusion" | Learn four branch weights per gene |
| Concat-MLP | Score symmetric concatenated pair features |
| no-aux | Omit branch-level binary cross-entropy |
| no-chronos | Remove the direct Chronos score |
| no-ncla | Omit biological contrastive supervision |
| no-rank | Omit both pairwise ranking terms |

Use the same ordering of 6,375 genes across both archives. The feature archive uses dense arrays esm, me, sem, msm, pos, src, dst, ctx, mc and deg. The sparse module matrix uses COO indices mi, values mv and shape ms. The neighbor sampler uses CSR arrays indptr and indices.

The audit archive uses keys of the form PARTITION_FOLD_FIELD. Partitions are CV2, repeat and fresh. Fold indices start at one. Training requires train_pos, train_neg, val_pos, val_neg, test_pos, test_neg, val_cold and test_cold. Each pair array has two gene-index columns. The cold arrays identify held-out endpoints.

## Source layout

- [train.py](sabre_sl/train.py) implements the model, fusion controls, losses and CV2 training loop.
- [metrics.py](sabre_sl/metrics.py) implements pair orientation and pooled, query-level and low-degree metrics.
- [verify.py](sabre_sl/verify.py) checks the separate review files.
- [test_ranking.py](tests/test_ranking.py) checks scoring symmetry, query orientation and ranking metrics.

Raw-data preprocessing and external baseline training are outside the scope of this package.
