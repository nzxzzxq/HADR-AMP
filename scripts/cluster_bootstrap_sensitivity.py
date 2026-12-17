"""
Homology-cluster paired bootstrap sensitivity analysis (B=2,000, seed=42)
for HADR-AMP (Full) against all 16 same-split comparators on TransImbAMP and MultiAMP.

Clusters held-out test peptides into connected components at >80% ungapped sliding-window
sequence identity (min_cov=0.80, matching src/extract_esm2_and_homology.py and
HADR-AMP-TCBB/repro/check_ap.py) and resamples whole clusters with replacement to verify
how sequence relatedness among test peptides affects paired AP confidence intervals and
Holm-Bonferroni adjusted p-values.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.extract_esm2_and_homology import compute_fast_sequence_identity_matrix


def cluster_sequences_connected_components(seqs: list, threshold: float = 0.80, min_cov: float = 0.80) -> np.ndarray:
    n = len(seqs)
    sim_mat, _ = compute_fast_sequence_identity_matrix(seqs, seqs, min_cov=min_cov)
    np.fill_diagonal(sim_mat, 0.0)

    visited = np.zeros(n, dtype=bool)
    groups = np.full(n, -1, dtype=np.int32)
    cid = 0
    for i in range(n):
        if not visited[i]:
            stack = [i]
            visited[i] = True
            while stack:
                curr = stack.pop()
                groups[curr] = cid
                nbs = np.where((sim_mat[curr] > threshold) & (~visited))[0]
                for nb in nbs:
                    visited[nb] = True
                    stack.append(int(nb))
            cid += 1
    return groups


def weighted_ap(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact tie-aware weighted Average Precision matching sklearn.metrics.average_precision_score."""
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), scores.size - 1]
    w = weights[:, order]
    pos = np.cumsum(w * labels[order], axis=1)[:, ends]
    total = np.cumsum(w, axis=1)[:, ends]
    prec = np.divide(pos, total, out=np.zeros_like(pos, dtype=float), where=total > 0)
    mass = np.diff(pos, axis=1, prepend=0)
    return np.divide(
        np.sum(mass * prec, axis=1),
        pos[:, -1],
        out=np.full(len(w), np.nan),
        where=pos[:, -1] > 0,
    )


def weighted_roc_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact tie-aware weighted ROC-AUC matching sklearn.metrics.roc_auc_score."""
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), scores.size - 1]
    w = weights[:, order]
    y = labels[order]
    tp = np.cumsum(w * y, axis=1)[:, ends]
    fp = np.cumsum(w * (1.0 - y), axis=1)[:, ends]
    tp_prev = np.pad(tp[:, :-1], ((0, 0), (1, 0)), mode="constant")
    fp_prev = np.pad(fp[:, :-1], ((0, 0), (1, 0)), mode="constant")
    area = np.sum(0.5 * (tp_prev + tp) * (fp - fp_prev), axis=1)
    denom = tp[:, -1] * fp[:, -1]
    return np.divide(area, denom, out=np.full(len(w), np.nan), where=denom > 0)


def macro_ap(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.nanmean([weighted_ap(labels[:, j], scores[:, j], weights) for j in range(labels.shape[1])], axis=0)


def macro_roc_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.nanmean([weighted_roc_auc(labels[:, j], scores[:, j], weights) for j in range(labels.shape[1])], axis=0)


def holm_bonferroni(raw_pvals: dict) -> dict:
    items = sorted(raw_pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


RAW_TEST_META = {
    "transimbamp": ("data/raw/transimbamp/test_mtl.csv", "Sequence"),
    "multiamp": ("data/raw/multiamp/multiAMP_test.csv", "sequence"),
}


def evaluate_dataset(ds_name: str, n_boot: int = 2000, seed: int = 42, batch_size: int = 50) -> dict:
    csv_path, seq_col = RAW_TEST_META[ds_name]
    te_seqs = pd.read_csv(csv_path)[seq_col].astype(str).tolist()
    interp = np.load(f"results/interpretability_{ds_name}.npz", allow_pickle=True)
    cached = np.load(f"results/all_17_ensemble_probs_{ds_name}.npz", allow_pickle=True)

    y_true = interp["te_labels"].astype(np.float64)
    assert len(te_seqs) == len(y_true), f"Sequence count mismatch: {len(te_seqs)} vs {len(y_true)}"
    probs_map = {k: cached[k].astype(np.float64) for k in cached.files}
    hadr = probs_map["HADR-AMP (Full)"]
    comparators = [k for k in cached.files if k != "HADR-AMP (Full)"]

    groups = cluster_sequences_connected_components(te_seqs, threshold=0.80, min_cov=0.80)
    n_clusters = int(groups.max()) + 1
    cluster_sizes = np.bincount(groups)
    largest_cluster = int(cluster_sizes.max())

    ones = np.ones((1, len(y_true)), dtype=int)
    hadr_ap = float(macro_ap(y_true, hadr, ones)[0])
    hadr_auc = float(macro_roc_auc(y_true, hadr, ones)[0])

    # Pre-generate shared bootstrap weight batches for cluster resampling (exact match to check_ap.py)
    rng = np.random.default_rng(seed)
    n_batches = n_boot // batch_size
    assert n_batches * batch_size == n_boot
    cluster_weight_batches = []
    for _ in range(n_batches):
        chosen = rng.integers(n_clusters, size=(batch_size, n_clusters))
        w = np.stack([np.bincount(draw, minlength=n_clusters)[groups] for draw in chosen])
        cluster_weight_batches.append(w)

    hadr_boot = np.concatenate([macro_ap(y_true, hadr, w) for w in cluster_weight_batches])
    hadr_auc_boot = np.concatenate([macro_roc_auc(y_true, hadr, w) for w in cluster_weight_batches])

    results = {}
    raw_p_two_sided = {}
    raw_p_two_sided_auc = {}
    for comp in comparators:
        pred = probs_map[comp]
        comp_ap = float(macro_ap(y_true, pred, ones)[0])
        comp_auc = float(macro_roc_auc(y_true, pred, ones)[0])
        delta_obs = hadr_ap - comp_ap
        delta_auc_obs = hadr_auc - comp_auc
        comp_boot = np.concatenate([macro_ap(y_true, pred, w) for w in cluster_weight_batches])
        comp_auc_boot = np.concatenate([macro_roc_auc(y_true, pred, w) for w in cluster_weight_batches])
        deltas = hadr_boot - comp_boot
        deltas_auc = hadr_auc_boot - comp_auc_boot
        ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
        auc_ci_low, auc_ci_high = np.percentile(deltas_auc, [2.5, 97.5])
        # Two-sided bootstrap p-values
        p_pos = (np.sum(deltas <= 0.0) + 1.0) / (n_boot + 1.0)
        p_neg = (np.sum(deltas >= 0.0) + 1.0) / (n_boot + 1.0)
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        raw_p_two_sided[comp] = p_two

        p_pos_auc = (np.sum(deltas_auc <= 0.0) + 1.0) / (n_boot + 1.0)
        p_neg_auc = (np.sum(deltas_auc >= 0.0) + 1.0) / (n_boot + 1.0)
        p_two_auc = float(min(1.0, 2.0 * min(p_pos_auc, p_neg_auc)))
        raw_p_two_sided_auc[comp] = p_two_auc

        results[comp] = {
            "comparator_ensemble_AP": round(comp_ap, 6),
            "delta_AP": round(delta_obs, 6),
            "cluster_ci_95_low": round(float(ci_low), 6),
            "cluster_ci_95_high": round(float(ci_high), 6),
            "p_two_sided_raw": round(p_two, 6),
            "comparator_ensemble_AUC": round(comp_auc, 6),
            "delta_AUC": round(delta_auc_obs, 6),
            "cluster_auc_ci_95_low": round(float(auc_ci_low), 6),
            "cluster_auc_ci_95_high": round(float(auc_ci_high), 6),
            "p_two_sided_raw_auc": round(p_two_auc, 6),
        }

    adj_p = holm_bonferroni(raw_p_two_sided)
    adj_p_auc = holm_bonferroni(raw_p_two_sided_auc)
    n_sig_holm = 0
    n_sig_holm_auc = 0
    for comp in comparators:
        results[comp]["p_holm_16"] = round(adj_p[comp], 6)
        sig = bool(adj_p[comp] < 0.05 and results[comp]["delta_AP"] > 0)
        results[comp]["significant_holm_005"] = sig
        if sig:
            n_sig_holm += 1
        results[comp]["p_holm_16_auc"] = round(adj_p_auc[comp], 6)
        sig_auc = bool(adj_p_auc[comp] < 0.05 and results[comp]["delta_AUC"] > 0)
        results[comp]["significant_holm_005_auc"] = sig_auc
        if sig_auc:
            n_sig_holm_auc += 1

    return {
        "dataset": ds_name,
        "n_test_peptides": len(y_true),
        "n_clusters_gt80": n_clusters,
        "largest_cluster_size": largest_cluster,
        "singleton_clusters": int(np.sum(cluster_sizes == 1)),
        "hadr_ensemble_AP": round(hadr_ap, 6),
        "hadr_ensemble_AUC": round(hadr_auc, 6),
        "n_boot": n_boot,
        "seed": seed,
        "n_significant_holm_16": n_sig_holm,
        "n_significant_holm_16_auc": n_sig_holm_auc,
        "comparisons": results,
    }


def main():
    out = {
        "protocol": "Connected-component homology clustering (>80% ungapped sliding-window identity, min_cov=0.80); whole-cluster paired bootstrap B=2,000, seed=42, tie-aware weighted Macro-AP and Macro-ROC-AUC, unified 16-comparator Holm-Bonferroni correction.",
        "datasets": {},
    }
    for ds in ("transimbamp", "multiamp"):
        print(f"Running cluster bootstrap sensitivity on {ds}...", flush=True)
        res = evaluate_dataset(ds)
        out["datasets"][ds] = res
        xgb = res["comparisons"]["Phys+ESM-XGB"]
        mlp = res["comparisons"]["Phys+ESM-MLP"]
        rfk = res["comparisons"]["RF-STL + Phys-kNN"]
        print(
            f"  {ds}: {res['n_test_peptides']} peptides -> {res['n_clusters_gt80']} clusters "
            f"(largest {res['largest_cluster_size']}), HADR AP={res['hadr_ensemble_AP']:.5f}, AUC={res['hadr_ensemble_AUC']:.5f}, "
            f"Holm-sig AP={res['n_significant_holm_16']}/16, AUC={res['n_significant_holm_16_auc']}/16",
            flush=True,
        )
        print(
            f"    vs Phys+ESM-XGB: dAP={xgb['delta_AP']:+.5f} [{xgb['cluster_ci_95_low']:+.5f}, {xgb['cluster_ci_95_high']:+.5f}] p={xgb['p_holm_16']:.4f} | dAUC={xgb['delta_AUC']:+.5f} [{xgb['cluster_auc_ci_95_low']:+.5f}, {xgb['cluster_auc_ci_95_high']:+.5f}] p_auc={xgb['p_holm_16_auc']:.4f}",
            flush=True,
        )
        print(
            f"    vs Phys+ESM-MLP: dAP={mlp['delta_AP']:+.5f} [{mlp['cluster_ci_95_low']:+.5f}, {mlp['cluster_ci_95_high']:+.5f}] p={mlp['p_holm_16']:.4f} | dAUC={mlp['delta_AUC']:+.5f} [{mlp['cluster_auc_ci_95_low']:+.5f}, {mlp['cluster_auc_ci_95_high']:+.5f}] p_auc={mlp['p_holm_16_auc']:.4f}",
            flush=True,
        )
        print(
            f"    vs RF-STL+Phys-kNN: dAP={rfk['delta_AP']:+.5f} [{rfk['cluster_ci_95_low']:+.5f}, {rfk['cluster_ci_95_high']:+.5f}] p={rfk['p_holm_16']:.4f} | dAUC={rfk['delta_AUC']:+.5f} [{rfk['cluster_auc_ci_95_low']:+.5f}, {rfk['cluster_auc_ci_95_high']:+.5f}] p_auc={rfk['p_holm_16_auc']:.4f}",
            flush=True,
        )

    out_path = "results/cluster_bootstrap_sensitivity.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
