import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.evaluate import find_optimal_thresholds, compute_multitask_metrics
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from src.run_experiments import set_seed, get_pos_weights, summarize_seed_runs


def compute_ece_and_brier(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """Computes per-task and macro Expected Calibration Error (ECE) and Brier Score."""
    N, T = y_true.shape
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    eces = []
    briers = []
    rel_data = []

    for t in range(T):
        yt = y_true[:, t]
        yp = np.clip(y_prob[:, t], 0.0, 1.0)
        briers.append(float(np.mean((yp - yt) ** 2)))
        ece_t = 0.0
        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            if b == n_bins - 1:
                mask = (yp >= lo) & (yp <= hi)
            else:
                mask = (yp >= lo) & (yp < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                acc = float(yt[mask].mean())
                conf = float(yp[mask].mean())
                ece_t += (cnt / N) * abs(acc - conf)
        eces.append(float(ece_t))

    # Micro / pooled reliability curve across all tasks
    yt_all = y_true.reshape(-1)
    yp_all = np.clip(y_prob.reshape(-1), 0.0, 1.0)
    micro_ece = 0.0
    bin_confs, bin_accs, bin_cnts = [], [], []
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (yp_all >= lo) & (yp_all <= hi) if b == n_bins - 1 else (yp_all >= lo) & (yp_all < hi)
        cnt = int(mask.sum())
        bin_cnts.append(cnt)
        if cnt > 0:
            acc = float(yt_all[mask].mean())
            conf = float(yp_all[mask].mean())
            bin_confs.append(conf)
            bin_accs.append(acc)
            micro_ece += (cnt / len(yt_all)) * abs(acc - conf)
        else:
            bin_confs.append(0.5 * (lo + hi))
            bin_accs.append(np.nan)

    return {
        "Macro_ECE": round(float(np.mean(eces)), 4),
        "Micro_ECE": round(float(micro_ece), 4),
        "Macro_Brier": round(float(np.mean(briers)), 4),
        "Micro_Brier": round(float(np.mean((yp_all - yt_all) ** 2)), 4),
        "per_task_ECE": [round(x, 4) for x in eces],
        "per_task_Brier": [round(x, 4) for x in briers],
        "bin_confs": bin_confs,
        "bin_accs": bin_accs,
        "bin_cnts": bin_cnts
    }


class FusedMLP(nn.Module):
    def __init__(self, in_dim: int, num_tasks: int, d_model: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.25),
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, num_tasks)
        )

    def forward(self, x):
        return self.net(x)


def run_fused_mlknn(X_tr_phys, X_tr_esm, Y_tr, X_val_phys, X_val_esm, X_te_phys, X_te_esm, device, k: int = 25):
    """
    Prior-calibrated Fused Multi-Label kNN (ML-kNN style with Laplace prior smoothing)
    operating on L2-normalized concatenated [Phys || ESM-2] features.
    """
    tr_p = F.normalize(torch.tensor(X_tr_phys, dtype=torch.float32, device=device), dim=-1)
    tr_e = F.normalize(torch.tensor(X_tr_esm, dtype=torch.float32, device=device), dim=-1)
    tr_f = F.normalize(torch.cat([tr_p, tr_e], dim=-1), dim=-1)
    tr_y = torch.tensor(Y_tr, dtype=torch.float32, device=device)

    # Prior smoothing (Bayesian ML-kNN Laplace prior)
    prior = tr_y.mean(dim=0, keepdim=True)  # (1, T)

    def infer(xp, xe):
        qp = F.normalize(torch.tensor(xp, dtype=torch.float32, device=device), dim=-1)
        qe = F.normalize(torch.tensor(xe, dtype=torch.float32, device=device), dim=-1)
        qf = F.normalize(torch.cat([qp, qe], dim=-1), dim=-1)
        sim = torch.matmul(qf, tr_f.T)
        vals, idx = torch.topk(sim, k=k, dim=-1)
        w = F.softmax(vals * 18.0, dim=-1)
        # Bayesian smoothed posterior: (sum w_i y_i + alpha * prior) / (1 + alpha)
        raw_p = torch.einsum("bk,bkc->bc", w, tr_y[idx])
        alpha = 0.05
        return ((raw_p + alpha * prior) / (1.0 + alpha)).cpu().numpy()

    return infer(X_val_phys, X_val_esm), infer(X_te_phys, X_te_esm)


def run_fused_mlp(X_tr, Y_tr, X_val, Y_val, X_te, device, seed: int, epochs: int = 28, batch_size: int = 192):
    set_seed(seed)
    num_tasks = Y_tr.shape[1]
    model = FusedMLP(X_tr.shape[1], num_tasks, d_model=256).to(device)
    pos_w = get_pos_weights(Y_tr).to(device)
    criterion = UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pos_w, use_uncertainty=True, use_asymmetric_focal=True).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()), lr=1.4e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    xt = torch.tensor(X_tr, dtype=torch.float32, device=device)
    yt = torch.tensor(Y_tr, dtype=torch.float32, device=device)
    xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    xte = torch.tensor(X_te, dtype=torch.float32, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    top_snaps = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=gen, device=device)
        for st in range(0, len(xt), batch_size):
            bi = perm[st:st + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xt[bi]), yt[bi])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= 7:
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(xv)).cpu().numpy()
                ap = compute_multitask_metrics(Y_val, vp, [str(i) for i in range(num_tasks)])["Macro_PR_AUC"]
                if len(top_snaps) < 3 or ap > top_snaps[-1][0]:
                    tp = torch.sigmoid(model(xte)).cpu().numpy()
                    top_snaps.append((ap, vp, tp))
                    top_snaps.sort(key=lambda x: x[0], reverse=True)
                    if len(top_snaps) > 3:
                        top_snaps.pop()

    val_p = np.mean([x[1] for x in top_snaps], axis=0)
    te_p = np.mean([x[2] for x in top_snaps], axis=0)
    return val_p, te_p


def run_fused_xgb(X_tr, Y_tr, X_val, X_te, seed: int):
    num_tasks = Y_tr.shape[1]
    val_p = np.zeros((len(X_val), num_tasks), dtype=np.float32)
    te_p = np.zeros((len(X_te), num_tasks), dtype=np.float32)
    for t in range(num_tasks):
        pos = max(1.0, float(Y_tr[:, t].sum()))
        neg = len(Y_tr) - pos
        clf = XGBClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.07,
            subsample=0.8, colsample_bytree=0.5,
            scale_pos_weight=float(np.sqrt(neg / pos)),
            tree_method="hist", device="cuda",
            random_state=seed, eval_metric="logloss"
        )
        clf.fit(X_tr, Y_tr[:, t])
        val_p[:, t] = clf.predict_proba(X_val)[:, 1]
        te_p[:, t] = clf.predict_proba(X_te)[:, 1]
    return val_p, te_p


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-only", action="store_true", help="Reuse existing fused_baselines and refresh calibration/t-tests/mutagenesis from latest HADR-AMP")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 1024, 2024, 2025, 2026]

    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        all_exp = json.load(f)

    prev_supp = None
    if args.refresh_only and os.path.exists("results/reviewer_supplements.json"):
        with open("results/reviewer_supplements.json", "r", encoding="utf-8") as f:
            prev_supp = json.load(f)

    supp_out = {"datasets": {}}

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": "#333333",
        "font.size": 10.2, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "pdf.fonttype": 42, "ps.fonttype": 42
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), dpi=300)

    for ds_idx, ds_name in enumerate(["transimbamp", "multiamp"]):
        print(f"\n=== Reviewer Supplements on {ds_name.upper()} ===", flush=True)
        raw = np.load(f"data/processed/{ds_name}.npz", allow_pickle=True)
        interp = np.load(f"results/interpretability_{ds_name}.npz", allow_pickle=True)
        task_cols = [str(x) for x in raw["task_cols"]]

        # 1. Calibration Analysis (ECE & Brier)
        te_y = interp["te_labels"]
        cal_models = {
            "HADR-AMP (Full)": interp["te_probs_hadr"],
            "HADR-AMP (w/o ICR)": interp["te_probs_hadr_noicr"],
            "PLM-Phys-CrossAttn": interp["te_probs_plm_cross"],
            "ESM2-650M-MTL": interp["te_probs_esm2"],
            "RF-STL + Phys-kNN": interp["te_probs_rf_knn"],
            "RF-STL": interp["te_probs_rf"]
        }
        cal_res = {}
        ax = axes[ds_idx]
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
        colors = {
            "HADR-AMP (Full)": "#bd0026",
            "RF-STL + Phys-kNN": "#6a3d9a",
            "PLM-Phys-CrossAttn": "#1f78b4",
            "ESM2-650M-MTL": "#33a02c",
            "RF-STL": "#ff7f00"
        }
        for m_name, m_p in cal_models.items():
            c_m = compute_ece_and_brier(te_y, m_p, n_bins=10)
            cal_res[m_name] = c_m
            print(f"  [Calibration] {m_name:22s} | Macro-ECE={c_m['Macro_ECE']:.4f} | Micro-ECE={c_m['Micro_ECE']:.4f} | Macro-Brier={c_m['Macro_Brier']:.4f}", flush=True)
            if m_name in colors:
                lw = 2.4 if "Full" in m_name else 1.5
                short_m = m_name.replace("HADR-AMP (Full)", "HADR-AMP").replace("PLM-Phys-CrossAttn", "CrossAttn").replace("ESM2-650M-MTL", "ESM2-MTL").replace("RF-STL + Phys-kNN", "RF+kNN")
                ax.plot(c_m["bin_confs"], c_m["bin_accs"], marker="o", ms=5.0, lw=lw, color=colors[m_name],
                        label=f"{short_m} (Micro-ECE {c_m['Micro_ECE']:.3f}, Brier {c_m['Macro_Brier']:.3f})")

        ax.set_title(f"({'A' if ds_idx==0 else 'B'}) Reliability Diagram ({ds_name.upper()})", fontweight="bold", loc="left", fontsize=11.0)
        ax.set_xlabel("Mean Predicted Probability", fontweight="bold", fontsize=10.2)
        ax.set_ylabel("Empirical Positive Fraction", fontweight="bold", fontsize=10.2)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.94)

        # 2. Seed-level paired t-test & mean differences vs HADR-AMP
        ds_bl = all_exp["datasets"][ds_name]["baselines"]
        hadr_pr_vals = np.array(ds_bl["HADR-AMP"]["Macro_PR_AUC"]["values"])
        hadr_auc_vals = np.array(ds_bl["HADR-AMP"]["Macro_ROC_AUC"]["values"])
        seed_paired_stats = {}
        for m_name, m_dict in ds_bl.items():
            if m_name == "HADR-AMP":
                continue
            b_pr = np.array(m_dict["Macro_PR_AUC"]["values"])
            b_auc = np.array(m_dict["Macro_ROC_AUC"]["values"])
            d_pr = hadr_pr_vals - b_pr
            d_auc = hadr_auc_vals - b_auc
            t_pr, p_pr = stats.ttest_rel(hadr_pr_vals, b_pr)
            t_auc, p_auc = stats.ttest_rel(hadr_auc_vals, b_auc)
            seed_paired_stats[m_name] = {
                "mean_diff_PR_AUC": round(float(d_pr.mean()), 4),
                "sd_diff_PR_AUC": round(float(d_pr.std(ddof=1)), 4),
                "p_paired_t_PR_AUC": round(float(p_pr), 5),
                "mean_diff_ROC_AUC": round(float(d_auc.mean()), 4),
                "sd_diff_ROC_AUC": round(float(d_auc.std(ddof=1)), 4),
                "p_paired_t_ROC_AUC": round(float(p_auc), 5)
            }
        print(f"  [Seed-Level Paired-t vs RF-STL + Phys-kNN]: {seed_paired_stats['RF-STL + Phys-kNN']}", flush=True)

        # 3. Three Missing Fused-Feature Baselines (5 Seeds, strictly in-fold StandardScaler): Fused-ML-kNN, Phys+ESM-MLP, Phys+ESM-XGB
        if prev_supp is not None and ds_name in prev_supp.get("datasets", {}):
            new_summaries = prev_supp["datasets"][ds_name]["fused_baselines"]
            print(f"  [Reused Existing Fused Baselines] {list(new_summaries.keys())}", flush=True)
        else:
            X_tr_raw = raw["tr_glob_raw"].astype(np.float32) if "tr_glob_raw" in raw else raw["tr_glob_phys"].astype(np.float32)
            X_te_raw = raw["te_glob_raw"].astype(np.float32) if "te_glob_raw" in raw else raw["te_glob_phys"].astype(np.float32)
            X_tr_e = raw["tr_esm2"].astype(np.float32)
            Y_tr_all = raw["tr_labels"]
            X_te_e = raw["te_esm2"].astype(np.float32)
            Y_te_all = raw["te_labels"]

            new_runs = {"Fused-ML-kNN (Phys+ESM)": [], "Phys+ESM-MLP (1568-D)": [], "Phys+ESM-XGB (1568-D)": []}
            for s in seeds:
                idx = np.random.RandomState(s).permutation(len(Y_tr_all))
                n_val = int(0.15 * len(Y_tr_all))
                val_i, tr_i = idx[:n_val], idx[n_val:]

                sc = StandardScaler().fit(X_tr_raw[tr_i])
                Xp_tr = sc.transform(X_tr_raw[tr_i]).astype(np.float32)
                Xp_val = sc.transform(X_tr_raw[val_i]).astype(np.float32)
                Xp_te = sc.transform(X_te_raw).astype(np.float32)

                Xcat_tr = np.hstack([Xp_tr, X_tr_e[tr_i]]).astype(np.float32)
                Xcat_val = np.hstack([Xp_val, X_tr_e[val_i]]).astype(np.float32)
                Xcat_te = np.hstack([Xp_te, X_te_e]).astype(np.float32)

                # Fused-ML-kNN
                vp, tp = run_fused_mlknn(Xp_tr, X_tr_e[tr_i], Y_tr_all[tr_i], Xp_val, X_tr_e[val_i], Xp_te, X_te_e, device, k=25)
                th = find_optimal_thresholds(Y_tr_all[val_i], vp)
                new_runs["Fused-ML-kNN (Phys+ESM)"].append(compute_multitask_metrics(Y_te_all, tp, task_cols, th))

                # Phys+ESM-MLP
                vp, tp = run_fused_mlp(Xcat_tr, Y_tr_all[tr_i], Xcat_val, Y_tr_all[val_i], Xcat_te, device, seed=s)
                th = find_optimal_thresholds(Y_tr_all[val_i], vp)
                new_runs["Phys+ESM-MLP (1568-D)"].append(compute_multitask_metrics(Y_te_all, tp, task_cols, th))

                # Phys+ESM-XGB
                vp, tp = run_fused_xgb(Xcat_tr, Y_tr_all[tr_i], Xcat_val, Xcat_te, seed=s)
                th = find_optimal_thresholds(Y_tr_all[val_i], vp)
                new_runs["Phys+ESM-XGB (1568-D)"].append(compute_multitask_metrics(Y_te_all, tp, task_cols, th))

            new_summaries = {}
            for m_name, runs in new_runs.items():
                sm = summarize_seed_runs(runs, task_cols)
                new_summaries[m_name] = sm
                m5 = f" | Major5-AUC={sm['Major5_Macro_ROC_AUC']['mean']:.4f}" if "Major5_Macro_ROC_AUC" in sm else ""
                print(f"  [New Fused Baseline] {m_name:24s} | Macro-AUC={sm['Macro_ROC_AUC']['mean']:.4f}±{sm['Macro_ROC_AUC']['std']:.4f}{m5} | Macro-AUPRC={sm['Macro_PR_AUC']['mean']:.4f}±{sm['Macro_PR_AUC']['std']:.4f} | F1={sm['Macro_F1']['mean']:.4f} | MCC={sm['Macro_MCC']['mean']:.4f}", flush=True)

        # 4. Mutagenesis Percentile Rank Shift on Test Set Distribution
        p_hadr_te = interp["te_probs_hadr"]
        mc_idx = 5 if ds_name == "transimbamp" else 1
        te_mc_dist = p_hadr_te[:, mc_idx]
        mut_parents = all_exp["datasets"][ds_name]["mutagenesis_study"]["parents"]
        rank_shifts = []
        for p_info in mut_parents:
            wt_mc = p_info["wt_p_MC"]
            wt_pct = float((te_mc_dist < wt_mc).mean() * 100.0)
            top_m = p_info["top_detox_mutants"][0] if p_info["top_detox_mutants"] else None
            if top_m is not None:
                mut_pct = float((te_mc_dist < top_m["p_MC"]).mean() * 100.0)
                rank_shifts.append({
                    "parent_id": p_info["parent_id"],
                    "mutation": top_m["mutation"],
                    "wt_p_MC": wt_mc,
                    "mut_p_MC": top_m["p_MC"],
                    "wt_test_percentile": round(wt_pct, 1),
                    "mut_test_percentile": round(mut_pct, 1),
                    "percentile_drop": round(wt_pct - mut_pct, 1)
                })
        print(f"  [Mutagenesis Rank Shifts]: {rank_shifts[:3]}", flush=True)

        supp_out["datasets"][ds_name] = {
            "calibration": cal_res,
            "seed_level_paired_stats": seed_paired_stats,
            "fused_baselines": new_summaries,
            "mutagenesis_rank_shifts": rank_shifts
        }

    plt.tight_layout()
    plt.savefig("figures/fig_s1_calibration.png", bbox_inches="tight")
    plt.savefig("figures/fig_s1_calibration.pdf", bbox_inches="tight")
    plt.close()

    with open("results/reviewer_supplements.json", "w", encoding="utf-8") as f:
        json.dump(supp_out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results/reviewer_supplements.json and figures/fig_s1_calibration.png in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
