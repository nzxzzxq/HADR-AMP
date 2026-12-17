import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@torch.no_grad()
def gpu_tie_aware_eval_batch(yt_b: torch.Tensor, yp_b: torch.Tensor):
    """
    Exact tie-aware ROC-AUC (average rank / midrank for tied scores, identical to
    sklearn.metrics.roc_auc_score) and exact tie-aware Average Precision (grouping
    identical scores at group end, identical to sklearn.metrics.average_precision_score)
    fully vectorized on GPU.
    """
    K_b, M, N, T = yp_b.shape
    device = yp_b.device

    p_sorted, order = torch.sort(yp_b, dim=2, descending=True, stable=True)
    yt_exp = yt_b.unsqueeze(1).expand(K_b, M, N, T)
    yt_sorted = torch.gather(yt_exp, dim=2, index=order)

    diff_next = torch.ones((K_b, M, N, T), dtype=torch.bool, device=device)
    diff_next[:, :, :-1, :] = (p_sorted[:, :, :-1, :] != p_sorted[:, :, 1:, :])
    diff_prev = torch.ones((K_b, M, N, T), dtype=torch.bool, device=device)
    diff_prev[:, :, 1:, :] = (p_sorted[:, :, 1:, :] != p_sorted[:, :, :-1, :])

    idx_grid = torch.arange(N, device=device, dtype=torch.long).view(1, 1, N, 1).expand(K_b, M, N, T)
    end_idx = torch.where(diff_next, idx_grid, torch.full_like(idx_grid, N))
    group_end_idx = torch.flip(torch.cummin(torch.flip(end_idx, dims=[2]), dim=2)[0], dims=[2])
    start_idx = torch.where(diff_prev, idx_grid, torch.full_like(idx_grid, -1))
    group_start_idx = torch.cummax(start_idx, dim=2)[0]

    cum_tp = torch.cumsum(yt_sorted, dim=2)
    ranks = torch.arange(1, N + 1, device=device, dtype=torch.float32).view(1, 1, N, 1)
    prec_at_end = cum_tp / ranks
    prec_group = torch.gather(prec_at_end, dim=2, index=group_end_idx)

    n_pos = yt_exp.sum(dim=2).clamp(min=1.0)
    ap_per_task = (prec_group * yt_sorted).sum(dim=2) / n_pos

    asc_midrank = float(N) - 0.5 * (group_start_idx.float() + group_end_idx.float())
    n_neg = (float(N) - yt_exp.sum(dim=2)).clamp(min=1.0)
    auc_per_task = ((asc_midrank * yt_sorted).sum(dim=2) - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)

    valid_task = ((yt_b.sum(dim=1) > 0) & (yt_b.sum(dim=1) < N)).float().unsqueeze(1)
    n_valid = valid_task.sum(dim=-1).clamp(min=1.0)

    macro_ap = (ap_per_task * valid_task).sum(dim=-1) / n_valid
    macro_auc = (auc_per_task * valid_task).sum(dim=-1) / n_valid
    return macro_auc, macro_ap


def verify_against_sklearn_with_heavy_ties(device):
    rng = np.random.RandomState(123)
    y = rng.randint(0, 2, size=(200, 5)).astype(np.float32)
    p = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(200, 5)).astype(np.float32)
    sk_auc = float(np.mean([roc_auc_score(y[:, t], p[:, t]) for t in range(5)]))
    sk_ap = float(np.mean([average_precision_score(y[:, t], p[:, t]) for t in range(5)]))

    yt = torch.tensor(y, device=device).unsqueeze(0)
    yp = torch.tensor(p, device=device).unsqueeze(0).unsqueeze(0)
    g_auc, g_ap = gpu_tie_aware_eval_batch(yt, yp)
    d_auc = abs(sk_auc - float(g_auc.item()))
    d_ap = abs(sk_ap - float(g_ap.item()))
    print(f"[Unit Test: 90%-Tied Scores vs sklearn] AUC_diff={d_auc:.2e}, AP_diff={d_ap:.2e}", flush=True)
    assert d_auc < 1e-5 and d_ap < 1e-5, f"Tie mismatch: {d_auc}, {d_ap}"


def needleman_wunsch_identity(s1: str, s2: str, match: int = 1, mismatch: int = -1, gap: int = -2) -> float:
    n, m = len(s1), len(s2)
    if n == 0 or m == 0:
        return 0.0
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1) * gap
    dp[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        c1 = s1[i - 1]
        for j in range(1, m + 1):
            sc = match if c1 == s2[j - 1] else mismatch
            d1 = dp[i - 1, j - 1] + sc
            d2 = dp[i - 1, j] + gap
            d3 = dp[i, j - 1] + gap
            dp[i, j] = d1 if (d1 >= d2 and d1 >= d3) else (d2 if d2 >= d3 else d3)
    i, j = n, m
    matches, aln_len = 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sc = match if s1[i - 1] == s2[j - 1] else mismatch
            if dp[i, j] == dp[i - 1, j - 1] + sc:
                if s1[i - 1] == s2[j - 1]:
                    matches += 1
                aln_len += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i, j] == dp[i - 1, j] + gap:
            aln_len += 1
            i -= 1
        else:
            aln_len += 1
            j -= 1
    return matches / max(1, aln_len)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verify_against_sklearn_with_heavy_ties(device)

    audit_out = {}
    for ds_name in ["transimbamp", "multiamp"]:
        print(f"\n================ AUDIT: {ds_name.upper()} ================", flush=True)
        raw = np.load(f"data/processed/{ds_name}.npz", allow_pickle=True)
        interp = np.load(f"results/interpretability_{ds_name}.npz", allow_pickle=True)

        te_y = interp["te_labels"]
        saved_models = {
            "HADR-AMP": interp["te_probs_hadr"],
            "HADR-AMP (w/o ICR)": interp["te_probs_hadr_noicr"],
            "PLM-Phys-CrossAttn": interp["te_probs_plm_cross"],
            "ESM2-650M-MTL": interp["te_probs_esm2"],
            "RF-STL + Phys-kNN": interp["te_probs_rf_knn"],
            "RF-STL": interp["te_probs_rf"],
            "TransImb-MTL": interp["te_probs_transimb"],
            "MultiAMP-CNN": interp["te_probs_cnn"]
        }
        names = list(saved_models.keys())
        p_stack_np = np.stack([saved_models[k] for k in names], axis=0)
        y_gpu = torch.tensor(te_y, dtype=torch.float32, device=device)
        p_stack = torch.tensor(p_stack_np, dtype=torch.float32, device=device)

        obs_auc, obs_ap = gpu_tie_aware_eval_batch(y_gpu.unsqueeze(0), p_stack.unsqueeze(0))
        obs_auc = obs_auc.squeeze(0).cpu().numpy()
        obs_ap = obs_ap.squeeze(0).cpu().numpy()

        max_sk_diff_auc, max_sk_diff_ap = 0.0, 0.0
        for m_i, m_name in enumerate(names):
            sk_auc = float(np.mean([roc_auc_score(te_y[:, t], p_stack_np[m_i, :, t]) for t in range(te_y.shape[1])]))
            sk_ap = float(np.mean([average_precision_score(te_y[:, t], p_stack_np[m_i, :, t]) for t in range(te_y.shape[1])]))
            max_sk_diff_auc = max(max_sk_diff_auc, abs(sk_auc - float(obs_auc[m_i])))
            max_sk_diff_ap = max(max_sk_diff_ap, abs(sk_ap - float(obs_ap[m_i])))
        print(f"  [1. Max Diff vs sklearn across 8 saved models]: AUC={max_sk_diff_auc:.2e}, AP={max_sk_diff_ap:.2e}", flush=True)

        n_boot = 2000
        rng = np.random.RandomState(42)
        boot_indices = rng.randint(0, len(te_y), size=(n_boot, len(te_y)))
        M = len(names)
        boot_aucs = np.zeros((n_boot, M), dtype=np.float64)
        boot_aps = np.zeros((n_boot, M), dtype=np.float64)
        for st in range(0, n_boot, 50):
            en = min(st + 50, n_boot)
            idx_t = torch.tensor(boot_indices[st:en], dtype=torch.long, device=device)
            yt_c = y_gpu[idx_t]
            yp_c = p_stack[:, idx_t, :].permute(1, 0, 2, 3)
            b_auc, b_ap = gpu_tie_aware_eval_batch(yt_c, yp_c)
            boot_aucs[st:en] = b_auc.cpu().numpy()
            boot_aps[st:en] = b_ap.cpu().numpy()

        ref_i = names.index("HADR-AMP")
        tie_boot = {}
        for m_i, m_name in enumerate(names):
            if m_i == ref_i:
                continue
            d_ap_arr = boot_aps[:, ref_i] - boot_aps[:, m_i]
            d_auc_arr = boot_aucs[:, ref_i] - boot_aucs[:, m_i]
            p_ap = max(float(2.0 * min((d_ap_arr <= 0).mean(), (d_ap_arr >= 0).mean())), 1.0 / n_boot)
            p_auc = max(float(2.0 * min((d_auc_arr <= 0).mean(), (d_auc_arr >= 0).mean())), 1.0 / n_boot)
            tie_boot[m_name] = {
                "delta_PR_AUC": round(float(obs_ap[ref_i] - obs_ap[m_i]), 4),
                "ci95_PR_AUC": [round(float(np.percentile(d_ap_arr, 2.5)), 4), round(float(np.percentile(d_ap_arr, 97.5)), 4)],
                "p_raw_PR_AUC": p_ap,
                "delta_ROC_AUC": round(float(obs_auc[ref_i] - obs_auc[m_i]), 4),
                "ci95_ROC_AUC": [round(float(np.percentile(d_auc_arr, 2.5)), 4), round(float(np.percentile(d_auc_arr, 97.5)), 4)],
                "p_raw_ROC_AUC": p_auc
            }
        print(f"  [Tie-Aware Exact Bootstrap vs RF-STL + Phys-kNN]: {tie_boot['RF-STL + Phys-kNN']}", flush=True)

        dens = interp["density_stats"]
        seq_id = interp["orig_te_max_id_cov80"]
        r_p_sp, p_p_sp = stats.spearmanr(dens[:, 0], seq_id)
        r_p_pe, _ = stats.pearsonr(dens[:, 0], seq_id)
        r_e_sp, p_e_sp = stats.spearmanr(dens[:, 3], seq_id)
        r_e_pe, _ = stats.pearsonr(dens[:, 3], seq_id)

        if ds_name == "transimbamp":
            df_tr = pd.read_csv("data/raw/transimbamp/train_mtl.csv")
            df_te = pd.read_csv("data/raw/transimbamp/test_mtl.csv")
            all_seqs = df_tr["Sequence"].astype(str).str.strip().tolist() + df_te["Sequence"].astype(str).str.strip().tolist()
        else:
            df_tr = pd.read_csv("data/raw/multiamp/multiAMP_train.csv")
            df_te = pd.read_csv("data/raw/multiamp/multiAMP_test.csv")
            all_seqs = df_tr["sequence"].astype(str).str.strip().tolist() + df_te["sequence"].astype(str).str.strip().tolist()

        nw_audit = {}
        all_esm = np.vstack([raw["tr_esm2"], raw["te_esm2"]])
        all_esm = all_esm / (np.linalg.norm(all_esm, axis=1, keepdims=True) + 1e-8)
        for split_tag, tr_k, te_k, cutoff in [("Homology_80", "hom80_tr_idx", "hom80_te_idx", 0.80),
                                              ("Homology_60", "hom60_tr_idx", "hom60_te_idx", 0.60)]:
            tr_idx = raw[tr_k]
            te_idx = raw[te_k]
            rng_s = np.random.RandomState(42)
            sample_te_pos = rng_s.choice(len(te_idx), size=min(200, len(te_idx)), replace=False)
            sims = all_esm[te_idx[sample_te_pos]] @ all_esm[tr_idx].T
            top5 = np.argpartition(-sims, 5, axis=1)[:, :5]

            max_nw_ids = []
            for row_i, te_p in enumerate(sample_te_pos):
                s_q = all_seqs[int(te_idx[te_p])]
                best_nw = 0.0
                for cand in top5[row_i]:
                    s_t = all_seqs[int(tr_idx[cand])]
                    nw_id = needleman_wunsch_identity(s_q, s_t)
                    if nw_id > best_nw:
                        best_nw = nw_id
                max_nw_ids.append(best_nw)
            max_nw_ids = np.array(max_nw_ids)
            frac_exceed = float((max_nw_ids > cutoff).mean())
            nw_audit[split_tag] = {
                "n_audited_test": len(sample_te_pos),
                "nw_max_id_median": round(float(np.median(max_nw_ids)), 4),
                "nw_max_id_p95": round(float(np.percentile(max_nw_ids, 95)), 4),
                "nw_max_id_max": round(float(np.max(max_nw_ids)), 4),
                "frac_gt_cutoff": round(frac_exceed, 4)
            }

        audit_out[ds_name] = {
            "max_sk_diff_auc": float(max_sk_diff_auc),
            "max_sk_diff_ap": float(max_sk_diff_ap),
            "tie_aware_bootstrap_8models": tie_boot,
            "proxy_vs_seq_id": {
                "phys_spearman_rho": round(float(r_p_sp), 4),
                "phys_pearson_r": round(float(r_p_pe), 4),
                "esm_spearman_rho": round(float(r_e_sp), 4),
                "esm_pearson_r": round(float(r_e_pe), 4)
            },
            "nw_gapped_audit": nw_audit
        }

    with open("results/code_and_stat_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_out, f, indent=2, ensure_ascii=False)
    print(f"\nCompleted full GPU-vectorized tie-aware audit in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
