"""
Single-entry, fully traceable unified 16-comparison tie-aware paired intact-row
Bootstrap (B=2,000) with one-shot step-down Holm-Bonferroni correction.

Eliminates any split-script p-value provenance ambiguity by evaluating ALL 16
comparison baselines against HADR-AMP (Full) in ONE unified bootstrap matrix
and applying ONE step-down Holm-Bonferroni adjustment per dataset.
"""
import os
import sys
import csv
import json
import time
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.run_experiments import (
    run_all_paired_bootstraps_gpu,
    run_classical_and_knn_baselines,
    GPUDataCache,
    prepare_dl_job,
    instantiate_job_on_main_thread,
    execute_dl_job_on_stream,
)
from src.models import BiLSTM_MTL_Baseline, MLP_Phys_MTL_Baseline
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from scripts.run_reviewer_supplements import run_fused_mlknn, run_fused_mlp, run_fused_xgb


SEEDS = [42, 1024, 2024, 2025, 2026]
N_BOOT = 2000


def collect_all_17_ensemble_probs(ds_name: str, device: torch.device) -> tuple:
    cache_path = f"results/all_17_ensemble_probs_{ds_name}.npz"
    raw = np.load(f"data/processed/{ds_name}.npz", allow_pickle=True)
    interp = np.load(f"results/interpretability_{ds_name}.npz", allow_pickle=True)
    te_y = interp["te_labels"].astype(np.float32)

    if os.path.exists(cache_path):
        print(f"  [Cache Hit] Loading all 17 ensemble probabilities from {cache_path}", flush=True)
        cached = np.load(cache_path, allow_pickle=True)
        probs_map = {k: cached[k] for k in cached.files}
        return te_y, probs_map

    # 1. Start from the 8 saved 5-seed ensemble predictions in interpretability_{ds_name}.npz
    probs_map = {
        "HADR-AMP (Full)": interp["te_probs_hadr"].astype(np.float32),
        "HADR-AMP (w/o ICR)": interp["te_probs_hadr_noicr"].astype(np.float32),
        "PLM-Phys-CrossAttn": interp["te_probs_plm_cross"].astype(np.float32),
        "ESM2-650M-MTL": interp["te_probs_esm2"].astype(np.float32),
        "RF-STL + Phys-kNN": interp["te_probs_rf_knn"].astype(np.float32),
        "RF-STL": interp["te_probs_rf"].astype(np.float32),
        "TransImb-MTL": interp["te_probs_transimb"].astype(np.float32),
        "MultiAMP-CNN": interp["te_probs_cnn"].astype(np.float32),
    }

    # 2. Compute 5-seed ensemble probabilities for the remaining 9 baselines (strictly in-fold StandardScaler)
    data = {k: raw[k] for k in raw.files}
    X_tr_raw = raw["tr_glob_raw"].astype(np.float32) if "tr_glob_raw" in raw else raw["tr_glob_phys"].astype(np.float32)
    X_te_raw = raw["te_glob_raw"].astype(np.float32) if "te_glob_raw" in raw else raw["te_glob_phys"].astype(np.float32)
    X_tr_e = raw["tr_esm2"].astype(np.float32)
    X_te_e = raw["te_esm2"].astype(np.float32)
    Y_tr_all = raw["tr_labels"].astype(np.float32)
    n_tasks = Y_tr_all.shape[1]

    gpu_cache = GPUDataCache(data, device)

    acc = {
        "BiLSTM-Att-MTL": [],
        "MLP-Phys-MTL": [],
        "LGBM-CC": [],
        "XGB-STL": [],
        "ESM2-kNN": [],
        "Phys-kNN": [],
        "Fused-ML-kNN": [],
        "Phys+ESM-MLP": [],
        "Phys+ESM-XGB": [],
    }

    for s in SEEDS:
        idx = np.random.RandomState(s).permutation(len(Y_tr_all))
        n_val = int(0.15 * len(Y_tr_all))
        val_i, tr_i = idx[:n_val], idx[n_val:]

        # Classical & kNN baselines (exact match to src/run_experiments.py, strictly in-fold scaler)
        ml_res = run_classical_and_knn_baselines(data, gpu_cache, seed=s, include_boosted_trees=True)
        for mk in ["Phys-kNN", "ESM2-kNN", "XGB-STL", "LGBM-CC"]:
            acc[mk].append(ml_res[mk][1].astype(np.float32))

        # 1,568-D Fused baselines (strictly in-fold StandardScaler)
        sc = StandardScaler().fit(X_tr_raw[tr_i])
        Xp_tr = sc.transform(X_tr_raw[tr_i]).astype(np.float32)
        Xp_val = sc.transform(X_tr_raw[val_i]).astype(np.float32)
        Xp_te = sc.transform(X_te_raw).astype(np.float32)
        Xcat_tr = np.hstack([Xp_tr, X_tr_e[tr_i]]).astype(np.float32)
        Xcat_val = np.hstack([Xp_val, X_tr_e[val_i]]).astype(np.float32)
        Xcat_te = np.hstack([Xp_te, X_te_e]).astype(np.float32)

        _, tp_fknn = run_fused_mlknn(Xp_tr, X_tr_e[tr_i], Y_tr_all[tr_i], Xp_val, X_tr_e[val_i], Xp_te, X_te_e, device, k=25)
        acc["Fused-ML-kNN"].append(tp_fknn)

        _, tp_fmlp = run_fused_mlp(Xcat_tr, Y_tr_all[tr_i], Xcat_val, Y_tr_all[val_i], Xcat_te, device, seed=s)
        acc["Phys+ESM-MLP"].append(tp_fmlp)

        _, tp_fxgb = run_fused_xgb(Xcat_tr, Y_tr_all[tr_i], Xcat_val, Xcat_te, seed=s)
        acc["Phys+ESM-XGB"].append(tp_fxgb)

        # DL baselines (BiLSTM-Att-MTL & MLP-Phys-MTL, exact match to src/run_experiments.py, strictly in-fold scaler)
        for m_name, m_fn, lr_v, tk in [
            ("BiLSTM-Att-MTL", lambda: BiLSTM_MTL_Baseline(num_tasks=n_tasks, d_model=192), 1.6e-3, 1),
            ("MLP-Phys-MTL", lambda: MLP_Phys_MTL_Baseline(num_tasks=n_tasks, phys_dim=X_tr_raw.shape[1], d_model=192), 1.6e-3, 1),
        ]:
            job = prepare_dl_job(
                tag=f"{m_name}_s{s}",
                model_fn=m_fn,
                loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(
                    n_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=False
                ),
                gpu_cache=gpu_cache,
                epochs=28,
                batch_size=192,
                lr=lr_v,
                seed=s,
                train_idx_np=tr_i,
                val_idx_np=val_i,
                return_model=False,
                top_k_avg=tk,
            )
            instantiate_job_on_main_thread(job)
            res = execute_dl_job_on_stream(job)
            acc[m_name].append(res["te_probs"].astype(np.float32))

    for k, v_list in acc.items():
        probs_map[k] = np.mean(v_list, axis=0).astype(np.float32)

    np.savez_compressed(cache_path, **probs_map)
    print(f"  [Saved] Cached all {len(probs_map)} 5-seed ensemble predictions to {cache_path}", flush=True)
    return te_y, probs_map


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_out = {}
    csv_rows = []

    for ds_name in ["transimbamp", "multiamp"]:
        print(f"\n================ UNIFIED 16-COMPARISON HOLM AUDIT: {ds_name.upper()} ================", flush=True)
        te_y, probs_map = collect_all_17_ensemble_probs(ds_name, device)
        assert len(probs_map) == 17, f"Expected 17 models (1 ref + 16 baselines), got {len(probs_map)}"

        boot = run_all_paired_bootstraps_gpu(
            te_y, probs_map, ref_key="HADR-AMP (Full)", n_boot=N_BOOT, seed=42, device=device
        )
        all_out[ds_name] = boot

        for m_name, stats in sorted(boot.items(), key=lambda kv: kv[1]["delta_PR_AUC"]):
            print(
                f"  vs {m_name:22s} | dPR={stats['delta_PR_AUC']:+.4f} {stats['ci95_PR_AUC']} "
                f"(p_raw={stats['p_boot_PR_AUC']:.4f}, p_holm16={stats['p_boot_PR_AUC_holm']:.4f}) | "
                f"dAUC={stats['delta_ROC_AUC']:+.4f} {stats['ci95_ROC_AUC']} "
                f"(p_raw={stats['p_boot_ROC_AUC']:.4f}, p_holm16={stats['p_boot_ROC_AUC_holm']:.4f})",
                flush=True
            )
            csv_rows.append({
                "dataset": ds_name,
                "baseline": m_name,
                "n_comparisons_holm": len(boot),
                "n_boot": N_BOOT,
                "delta_PR_AUC": stats["delta_PR_AUC"],
                "ci95_PR_low": stats["ci95_PR_AUC"][0],
                "ci95_PR_high": stats["ci95_PR_AUC"][1],
                "p_raw_PR_AUC": stats["p_boot_PR_AUC"],
                "p_holm16_PR_AUC": stats["p_boot_PR_AUC_holm"],
                "delta_ROC_AUC": stats["delta_ROC_AUC"],
                "ci95_ROC_low": stats["ci95_ROC_AUC"][0],
                "ci95_ROC_high": stats["ci95_ROC_AUC"][1],
                "p_raw_ROC_AUC": stats["p_boot_ROC_AUC"],
                "p_holm16_ROC_AUC": stats["p_boot_ROC_AUC_holm"],
            })

    os.makedirs("results", exist_ok=True)
    with open("results/unified_16_holm_audit.json", "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2, ensure_ascii=False)

    with open("results/unified_16_holm_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nUnified 16-comparison tie-aware Holm audit saved in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
