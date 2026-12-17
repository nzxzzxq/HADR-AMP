import os
import sys
import json
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.run_reviewer_supplements import run_fused_mlknn, run_fused_mlp, run_fused_xgb, compute_ece_and_brier
from src.run_experiments import run_all_paired_bootstraps_gpu


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 1024, 2024, 2025, 2026]

    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        all_exp = json.load(f)

    out = {}
    for ds_name in ["transimbamp", "multiamp"]:
        print(f"\n=== Auditing & Bootstrapping 3 Fused Baselines on {ds_name.upper()} ===", flush=True)
        raw = np.load(f"data/processed/{ds_name}.npz", allow_pickle=True)
        interp = np.load(f"results/interpretability_{ds_name}.npz", allow_pickle=True)

        te_y = interp["te_labels"]
        # 1. Exact 6-decimal Brier & ECE check for RF-STL vs ESM2-650M-MTL
        for m_k, arr_k in [("HADR-AMP", "te_probs_hadr"), ("RF-STL + Phys-kNN", "te_probs_rf_knn"),
                           ("RF-STL", "te_probs_rf"), ("ESM2-650M-MTL", "te_probs_esm2"),
                           ("PLM-Phys-CrossAttn", "te_probs_plm_cross"), ("HADR-AMP (w/o ICR)", "te_probs_hadr_noicr")]:
            yp = np.clip(interp[arr_k], 0.0, 1.0)
            brier_per_task = np.mean((yp - te_y) ** 2, axis=0)
            macro_brier = float(np.mean(brier_per_task))
            print(f"  [Exact 6-dec Brier] {m_k:22s}: {macro_brier:.6f}", flush=True)

        # 2. Collect 5-seed ensemble test probabilities for the 3 fused baselines
        X_tr_p = raw["tr_glob_phys"]
        X_tr_e = raw["tr_esm2"]
        Y_tr_all = raw["tr_labels"]
        X_te_p = raw["te_glob_phys"]
        X_te_e = raw["te_esm2"]
        X_tr_cat = np.hstack([X_tr_p, X_tr_e]).astype(np.float32)
        X_te_cat = np.hstack([X_te_p, X_te_e]).astype(np.float32)

        probs_acc = {"Fused-ML-kNN (Phys+ESM)": [], "Phys+ESM-MLP (1568-D)": [], "Phys+ESM-XGB (1568-D)": []}
        for s in seeds:
            idx = np.random.RandomState(s).permutation(len(Y_tr_all))
            n_val = int(0.15 * len(Y_tr_all))
            val_i, tr_i = idx[:n_val], idx[n_val:]

            _, tp1 = run_fused_mlknn(X_tr_p[tr_i], X_tr_e[tr_i], Y_tr_all[tr_i], X_tr_p[val_i], X_tr_e[val_i], X_te_p, X_te_e, device, k=25)
            probs_acc["Fused-ML-kNN (Phys+ESM)"].append(tp1)

            _, tp2 = run_fused_mlp(X_tr_cat[tr_i], Y_tr_all[tr_i], X_tr_cat[val_i], Y_tr_all[val_i], X_te_cat, device, seed=s)
            probs_acc["Phys+ESM-MLP (1568-D)"].append(tp2)

            _, tp3 = run_fused_xgb(X_tr_cat[tr_i], Y_tr_all[tr_i], X_tr_cat[val_i], X_te_cat, seed=s)
            probs_acc["Phys+ESM-XGB (1568-D)"].append(tp3)

        mean_probs = {
            "HADR-AMP": interp["te_probs_hadr"],
            "Fused-ML-kNN (Phys+ESM)": np.mean(probs_acc["Fused-ML-kNN (Phys+ESM)"], axis=0),
            "Phys+ESM-MLP (1568-D)": np.mean(probs_acc["Phys+ESM-MLP (1568-D)"], axis=0),
            "Phys+ESM-XGB (1568-D)": np.mean(probs_acc["Phys+ESM-XGB (1568-D)"], axis=0)
        }
        boot = run_all_paired_bootstraps_gpu(te_y, mean_probs, ref_key="HADR-AMP", n_boot=2000, seed=42, device=device)
        # Also compute conservative 16-comparison Holm floor (16 * raw p)
        for m_name, d in boot.items():
            d["p_holm_16"] = round(min(1.0, d["p_boot_PR_AUC"] * 16), 6)
            d["p_holm_16_auc"] = round(min(1.0, d["p_boot_ROC_AUC"] * 16), 6)
            print(f"  [Bootstrap vs {m_name:24s}]: dPR={d['delta_PR_AUC']:+.4f} {d['ci95_PR_AUC']} (p={d['p_boot_PR_AUC']:.4f}, p_holm3={d['p_boot_PR_AUC_holm']:.4f}, p_holm16={d['p_holm_16']:.4f}) | dAUC={d['delta_ROC_AUC']:+.4f} {d['ci95_ROC_AUC']} (p={d['p_boot_ROC_AUC']:.4f})", flush=True)

        # 3. Exact test-set percentile ranks for ALL top-3 mutants in Table 11A
        mc_idx = 5 if ds_name == "transimbamp" else 1
        te_mc_dist = interp["te_probs_hadr"][:, mc_idx]
        mut_pcts = {}
        for p_info in all_exp["datasets"][ds_name]["mutagenesis_study"]["parents"]:
            pid = p_info["parent_id"]
            wt_pct = round(float((te_mc_dist < p_info["wt_p_MC"]).mean() * 100.0), 1)
            mut_list = []
            for m in p_info["top_detox_mutants"][:3]:
                mp = round(float((te_mc_dist < m["p_MC"]).mean() * 100.0), 1)
                mut_list.append({
                    "mutation": m["mutation"],
                    "wt_pct": wt_pct,
                    "mut_pct": mp,
                    "pct_drop": round(wt_pct - mp, 1)
                })
            mut_pcts[pid] = mut_list
            if mut_list:
                print(f"  [Percentiles] {pid:18s}: {mut_list}", flush=True)

        out[ds_name] = {"boot_fused": boot, "mut_percentiles": mut_pcts}

    with open("results/fused_bootstraps_and_ranks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nCompleted in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
