# HADR-AMP

Official implementation of **HADR-AMP: Homology-Density-Aware Dual-Manifold In-Context Retrieval With Quantile Piecewise-Linear Biophysical Encoding for Multi-Label Antimicrobial Peptide Functional Prediction** *(submitted to IEEE Transactions on Computational Biology and Bioinformatics)*.

**Authors:** Guiling Meng, Hongrui Zhao, and Ping Feng*  
**Affiliation:** School of Information, Guizhou University of Finance and Economics, Guiyang 550025, China  
**Correspondence:** `969328658@qq.com`

---

## Overview

HADR-AMP is an end-to-end retrieval-augmented multimodal neural framework for multi-label antimicrobial peptide (AMP) functional profiling under severe class imbalance (up to 45:1). It combines:

- **Strictly in-fold Quantile Piecewise-Linear Biophysical Encoding (QPBE)** over 288-D five-domain physicochemical descriptors.
- **Frozen ESM-2 (650M)** Layer-33 mean-pooled evolutionary embeddings (`facebook/esm2_t33_650M_UR50D`).
- **Four-Kernel Dual-Manifold In-Context Retrieval (DM-ICR)** with exact leave-one-out masking, 15% homology-dropout regularization, and **Latent Label-Context Value Embedding**.
- **Prior-Anchored Homology-Density-Aware Residual Gating (PA-HD-Gate)** trained under dual-supervised **UW-AFL** and deterministic IEEE-754 FP32 execution (`allow_tf32=False`).

## Key Benchmark Results

| Benchmark | Nested 5-Fold OOF Macro-AP | 5-Seed Held-Out ROC-AUC | 5-Seed Held-Out Macro-AP | 5-Seed Ensemble AP | GPU-FP32 Replay Max Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TransImbAMP** (7 tasks, $N_{\text{test}}=1,923$) | `0.6858` | `0.9041 ± 0.0061` | `0.6842 ± 0.0064` | `0.6966` | `0.00e+00` |
| **MultiAMP** (6 tasks, $N_{\text{test}}=685$) | `0.6823` | `0.8724 ± 0.0025` (Major-5: `0.8954`) | `0.7090 ± 0.0062` | `0.7218` | `0.00e+00` |

## Public Datasets and Pretrained Models

This study relies exclusively on publicly available repositories (no human subjects or animal experiments):

- **TransImbAMP** (Pang et al., *Bioinformatics* 2022): <https://github.com/BiOmicsLab/TransImbAMP>
- **MultiAMP** (Chung et al., *iScience* 2023): <https://github.com/chungcr/multiAMP>
- **NeurIPS 2025 ESCAPE** (Ojeda et al., CC-BY-4.0): <https://doi.org/10.7910/DVN/C69MCD>
- **PrMFTP** (Yan et al., *PLoS Comput. Biol.* 2022): <https://github.com/xialab-ahu/PrMFTP>
- **ESM-2 (650M)** (Lin et al., *Science* 2023): HuggingFace Hub `facebook/esm2_t33_650M_UR50D`

## Repository Structure

```text
HADR-AMP/
├── requirements.txt           # General Python 3.10+ / PyTorch 2.x dependencies
├── requirements_lock.txt      # Exact locked environment (Python 3.11.15, PyTorch 2.8.0+cu128)
├── src/                       # Core modules (features, QPBE/DM-ICR/PA-HD-Gate, UW-AFL, training, plotting)
├── scripts/                   # Verification, statistical bootstrap, external transfer, gapped NW audit, CLI inference
├── results/                   # Frozen JSON/CSV/NPZ audit logs and 5-seed ensemble predictions
└── checkpoints/               # Instructions for downloading the 10 locked strict-FP32 checkpoints from Releases
```

## Installation

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

For exact environment parity, see `requirements_lock.txt`.

## Reproduction and Verification Commands

### 1. Download Primary Public Datasets and Verify Statistical Audits
Download the public TransImbAMP and MultiAMP CSV splits directly from their official GitHub repositories, build the raw feature caches, and reproduce the unified 16-comparator Holm--Bonferroni and homology-cluster bootstrap audits on the included `results/`:
```bash
python scripts/download_data.py
python -m src.preprocess
python scripts/unified_16_holm_bootstrap.py
python scripts/cluster_bootstrap_sensitivity.py
```

### 2. Full Training, External Transfer, and Gapped-NW Audit Pipeline
```bash
python -m src.extract_esm2_and_homology
python src/extract_mutagenesis_esm2.py
python src/run_experiments.py
python scripts/run_nested_5fold_cv.py
python scripts/run_reviewer_supplements.py
python scripts/cross_dataset_blind_and_export.py
python scripts/external_escape_blind_test.py
python scripts/external_prmftp_blind_test.py
python scripts/full_gapped_homology_audit.py
python scripts/run_tabpfn_comparison.py
python scripts/run_same_budget_tabpfn_control.py
python src/plot_figures.py
```

### 3. Locked Strict-FP32 Checkpoint Replay & Single-Sequence Inference
Download the 10 `.pt` files from [GitHub Releases](https://github.com/nzxzzxq/HADR-AMP/releases) into `checkpoints/`, then run:
```bash
python scripts/verify_checkpoint_replay.py
python scripts/predict.py --dataset transimbamp --seq GIGKFLHSAKKFGKAFVGEIMNS
```

## License

This project is released under the [MIT License](LICENSE).
