"""
Same-Budget HADR-AMP (N_sub=1,500/seed) + Fuller-Data Bagged TabPFN-v2-LP (3 bags/seed x 5 seeds = 15 bags)
Controlled Fairness Comparison on TransImbAMP, MultiAMP, and ESCAPE Strict Gapped-NW Subsets.

Directly addresses reviewer feedback on TabPFN v2 data-budget parity:
1. HADR-AMP (Sub-1500/seed): Trains HADR-AMP (Full architecture) on the EXACT SAME 1,500
   unbiased training rows per seed as TabPFN v2 (strict FP32, allow_tf32=False), isolating
   architectural & representation gains from training sample count.
2. TabPFN-v2-LP (Bagged-3/seed, 34-D Coarse & 64-D Phys+ESM): Runs 3 independent unbiased
   1,500-row bags per seed (15 bags across 5 seeds, covering ~99.5% of TransImbAMP and
   ~97.8% of MultiAMP training rows within the 8 GB RTX 5070 Laptop VRAM limit).
"""
import os
import sys
import gc
import json
import time
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import HADR_AMP
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from src.evaluate import compute_multitask_metrics, find_optimal_thresholds
from src.run_experiments import (
    GPUDataCache,
    prepare_dl_job,
    instantiate_job_on_main_thread,
    execute_dl_job_on_stream,
    run_all_paired_bootstraps_gpu,
)
from scripts.run_tabpfn_comparison import (
    SEEDS,
    COARSE_COLS,
    MAX_TRAIN_SUBSAMPLE,
    run_label_powerset_one_seed,
    map_to_escape_4,
    eval_escape_metrics,
)
from scripts.cross_dataset_blind_and_export import predict_from_saved_checkpoints

N_BAGS = 3


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Same-Budget HADR-AMP (Sub-1500) + Bagged-3 TabPFN-v2-LP on {device}...", flush=True)

    esc = np.load("data/processed/escape_blind_amps.npz", allow_pickle=True)
    esc_glob_raw = esc["glob_raw"].astype(np.float32)
    esc_esm2 = esc["esm2"].astype(np.float32)
    esc_labels = esc["labels"].astype(np.float32)
    esc_nw = np.load("data/processed/escape_full_gapped_nw.npz")
    esc_nw_glob = esc_nw["nw_global_max_id"].astype(np.float32)
    esc_nw_cov80 = esc_nw["nw_cov80_max_id"].astype(np.float32)

    out = {
        "protocol": {
            "hadr_sub1500": "HADR-AMP trained on the EXACT SAME 1,500 unbiased training rows per seed as single-bag TabPFN v2 (strict FP32, allow_tf32=False).",
            "tabpfn_bagged3": "Official Apache-2.0 TabPFN v2 Label Powerset with 3 independent unbiased 1,500-row bags per seed (15 bags across 5 seeds, float16, <=4.75 GB VRAM).",
            "seeds": SEEDS,
            "n_sub_per_bag": MAX_TRAIN_SUBSAMPLE,
            "n_bags_per_seed": N_BAGS,
        },
        "benchmarks": {},
        "escape_external": {},
    }

    esc_ens = {"multiamp": {}, "transimbamp": {}}

    for ds in ["transimbamp", "multiamp"]:
        print(f"\n================ {ds.upper()} ================", flush=True)
        z = dict(np.load(f"data/processed/{ds}.npz", allow_pickle=True))
        task_cols = [str(x) for x in z["task_cols"]]
        num_tasks = len(task_cols)
        tr_glob_raw = z["tr_glob_raw"].astype(np.float32)
        te_glob_raw = z["te_glob_raw"].astype(np.float32)
        tr_esm2 = z["tr_esm2"].astype(np.float32)
        te_esm2 = z["te_esm2"].astype(np.float32)
        Y_tr_all = z["tr_labels"].astype(np.float32)
        Y_te = z["te_labels"].astype(np.float32)

        exp_npz = np.load(f"results/exported_hadr_seed_preds_{ds}.npz", allow_pickle=True)
        hadr_full_ens = np.load(f"results/all_17_ensemble_probs_{ds}.npz", allow_pickle=True)["HADR-AMP (Full)"].astype(np.float32)
        prev_tabpfn = np.load(f"results/tabpfn_v2_preds_{ds}.npz", allow_pickle=True)

        # --- Part 1: HADR-AMP (Sub-1500/seed) under strict FP32 ---
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        gpu_cache = GPUDataCache(z, device)
        phys_dim = gpu_cache.tr_glob_phys.size(1)
        esm_dim = gpu_cache.tr_esm2.size(1)

        hadr_sub_metrics, hadr_sub_te_list, hadr_sub_esc_list = [], [], []
        esc_tok_dummy = torch.zeros((len(esc_glob_raw), 100), dtype=torch.long, device=device)
        esc_rp_dummy = torch.zeros((len(esc_glob_raw), 100, 8), dtype=torch.float32, device=device)
        esc_esm_t = torch.tensor(esc_esm2, dtype=torch.float32, device=device)

        for s_i, seed in enumerate(SEEDS):
            tr_idx = exp_npz["train_indices"][s_i]
            val_idx = exp_npz["val_indices"][s_i]
            rng = np.random.RandomState(seed)
            sub_pos = rng.choice(len(tr_idx), size=min(MAX_TRAIN_SUBSAMPLE, len(tr_idx)), replace=False)
            sub_tr_idx = tr_idx[sub_pos]

            job = prepare_dl_job(
                tag=f"hadr_sub1500_s{seed}",
                model_fn=lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=esm_dim),
                loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw),
                gpu_cache=gpu_cache, epochs=28, batch_size=192, lr=1.5e-3,
                seed=seed, train_idx_np=sub_tr_idx, val_idx_np=val_idx,
                top_k_avg=3, return_top_k_states=True
            )
            instantiate_job_on_main_thread(job)
            res = execute_dl_job_on_stream(job, None)

            m = res["test_metrics"]
            pt = res["te_probs"].astype(np.float32)
            if ds == "multiamp":
                m["Major5_Macro_ROC_AUC"] = float(np.mean([roc_auc_score(Y_te[:, i], pt[:, i]) for i in range(5)]))
                m["Major5_Macro_PR_AUC"] = float(np.mean([average_precision_score(Y_te[:, i], pt[:, i]) for i in range(5)]))
            hadr_sub_metrics.append(m)
            hadr_sub_te_list.append(pt)

            # Predict on ESCAPE using the exact Top-3 snapshots of HADR-AMP (Sub-1500)
            fold_sc = res["fold_scaler"]
            esc_gp_t = torch.tensor(fold_sc.transform(esc_glob_raw).astype(np.float32), dtype=torch.float32, device=device)
            sub_tr_t = torch.tensor(sub_tr_idx, dtype=torch.long, device=device)
            sub_gp_t = torch.tensor(fold_sc.transform(tr_glob_raw[sub_tr_idx]).astype(np.float32), dtype=torch.float32, device=device)
            snap_esc = []
            for sd in res["top_k_states"]:
                mdl = HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=esm_dim).to(device)
                mdl.build_support_memory(sub_gp_t, gpu_cache.tr_esm2[sub_tr_t], gpu_cache.tr_labels_gpu[sub_tr_t])
                mdl.load_state_dict({k: v.to(device) for k, v in sd.items()})
                mdl.eval()
                with torch.no_grad():
                    lg, _ = mdl(esc_tok_dummy, esc_rp_dummy, esc_gp_t, esm_emb=esc_esm_t)
                    snap_esc.append(torch.sigmoid(lg.float()).cpu().numpy())
                del mdl
            hadr_sub_esc_list.append(map_to_escape_4(np.mean(snap_esc, axis=0), ds))
            print(f"  [HADR-AMP Sub-1500 {ds} seed={seed}] AUC={m['Macro_ROC_AUC']:.4f}, PR={m['Macro_PR_AUC']:.4f}", flush=True)

        del gpu_cache
        gc.collect()
        torch.cuda.empty_cache()

        # --- Part 2: Fuller-Data Bagged-3 TabPFN-v2-LP (34-D Coarse & 64-D Phys+ESM) ---
        bag_variants = [
            "TabPFN-v2-LP-Bag3 (34-D Coarse)",
            "TabPFN-v2-LP-Bag3 (64-D Phys+ESM)",
        ]
        bag_metrics = {v: [] for v in bag_variants}
        bag_te_list = {v: [] for v in bag_variants}
        bag_esc_list = {v: [] for v in bag_variants}
        covered_bag_ids = set()

        for s_i, seed in enumerate(SEEDS):
            ts = time.time()
            tr_idx = exp_npz["train_indices"][s_i]
            val_idx = exp_npz["val_indices"][s_i]

            sc = StandardScaler()
            X_tr_288_full = sc.fit_transform(tr_glob_raw[tr_idx]).astype(np.float32)
            X_val_288 = sc.transform(tr_glob_raw[val_idx]).astype(np.float32)
            X_te_288 = sc.transform(te_glob_raw).astype(np.float32)
            X_esc_288 = sc.transform(esc_glob_raw).astype(np.float32)

            pca_p = PCA(n_components=32, random_state=seed)
            P_tr_full = pca_p.fit_transform(X_tr_288_full).astype(np.float32)
            P_val = pca_p.transform(X_val_288).astype(np.float32)
            P_te = pca_p.transform(X_te_288).astype(np.float32)
            P_esc = pca_p.transform(X_esc_288).astype(np.float32)

            pca_e = PCA(n_components=32, random_state=seed)
            E_tr_full = pca_e.fit_transform(tr_esm2[tr_idx]).astype(np.float32)
            E_val = pca_e.transform(tr_esm2[val_idx]).astype(np.float32)
            E_te = pca_e.transform(te_esm2).astype(np.float32)
            E_esc = pca_e.transform(esc_esm2).astype(np.float32)

            X_val_c, X_te_c, X_esc_c = X_val_288[:, COARSE_COLS], X_te_288[:, COARSE_COLS], X_esc_288[:, COARSE_COLS]
            X_val_f = np.hstack([P_val, E_val])
            X_te_f = np.hstack([P_te, E_te])
            X_esc_f = np.hstack([P_esc, E_esc])
            Y_val = Y_tr_all[val_idx]

            c_val_bags, c_te_bags, c_esc_bags = [], [], []
            f_val_bags, f_te_bags, f_esc_bags = [], [], []
            for b_i in range(N_BAGS):
                rng = np.random.RandomState(seed + b_i * 7919)
                sub_pos = rng.choice(len(tr_idx), size=min(MAX_TRAIN_SUBSAMPLE, len(tr_idx)), replace=False)
                for idx_val in tr_idx[sub_pos]:
                    covered_bag_ids.add(int(idx_val))
                Y_tr_b = Y_tr_all[tr_idx[sub_pos]]
                X_tr_c_b = X_tr_288_full[sub_pos][:, COARSE_COLS]
                X_tr_f_b = np.hstack([P_tr_full[sub_pos], E_tr_full[sub_pos]])

                pv, pt, pe = run_label_powerset_one_seed(X_tr_c_b, Y_tr_b, X_val_c, X_te_c, X_esc_c, seed=seed + b_i * 31, batch_size=768)
                c_val_bags.append(pv); c_te_bags.append(pt); c_esc_bags.append(pe)

                pv2, pt2, pe2 = run_label_powerset_one_seed(X_tr_f_b, Y_tr_b, X_val_f, X_te_f, X_esc_f, seed=seed + 2000 + b_i * 31, batch_size=512)
                f_val_bags.append(pv2); f_te_bags.append(pt2); f_esc_bags.append(pe2)

            v_map = {
                "TabPFN-v2-LP-Bag3 (34-D Coarse)": (np.mean(c_val_bags, axis=0), np.mean(c_te_bags, axis=0), np.mean(c_esc_bags, axis=0)),
                "TabPFN-v2-LP-Bag3 (64-D Phys+ESM)": (np.mean(f_val_bags, axis=0), np.mean(f_te_bags, axis=0), np.mean(f_esc_bags, axis=0)),
            }
            for vn, (pv, pt, pe) in v_map.items():
                th = find_optimal_thresholds(Y_val, pv)
                m = compute_multitask_metrics(Y_te, pt, task_cols, thresholds=th)
                if ds == "multiamp":
                    m["Major5_Macro_ROC_AUC"] = float(np.mean([roc_auc_score(Y_te[:, i], pt[:, i]) for i in range(5)]))
                    m["Major5_Macro_PR_AUC"] = float(np.mean([average_precision_score(Y_te[:, i], pt[:, i]) for i in range(5)]))
                bag_metrics[vn].append(m)
                bag_te_list[vn].append(pt.astype(np.float32))
                bag_esc_list[vn].append(map_to_escape_4(pe, ds))

            print(
                f"  [Bag3-TabPFN {ds} seed={seed}] ({time.time()-ts:.1f}s) | "
                f"34D: AUC={bag_metrics[bag_variants[0]][-1]['Macro_ROC_AUC']:.4f}, PR={bag_metrics[bag_variants[0]][-1]['Macro_PR_AUC']:.4f} | "
                f"64D: AUC={bag_metrics[bag_variants[1]][-1]['Macro_ROC_AUC']:.4f}, PR={bag_metrics[bag_variants[1]][-1]['Macro_PR_AUC']:.4f}",
                flush=True
            )

        # Summarize and paired bootstrap comparisons
        hadr_sub_ens = np.mean(hadr_sub_te_list, axis=0).astype(np.float32)
        bag34_ens = np.mean(bag_te_list[bag_variants[0]], axis=0).astype(np.float32)
        bag64_ens = np.mean(bag_te_list[bag_variants[1]], axis=0).astype(np.float32)

        esc_ens[ds]["HADR-AMP (Sub-1500/seed)"] = np.mean(hadr_sub_esc_list, axis=0).astype(np.float32)
        esc_ens[ds][bag_variants[0]] = np.mean(bag_esc_list[bag_variants[0]], axis=0).astype(np.float32)
        esc_ens[ds][bag_variants[1]] = np.mean(bag_esc_list[bag_variants[1]], axis=0).astype(np.float32)

        def summarize(m_list, ens_p):
            ks = ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC", "Micro_PR_AUC", "Hamming_Loss", "LRAP"]
            if ds == "multiamp":
                ks += ["Major5_Macro_ROC_AUC", "Major5_Macro_PR_AUC"]
            return {
                "5seed_mean": {k: round(float(np.mean([x[k] for x in m_list])), 4) for k in ks},
                "5seed_std": {k: round(float(np.std([x[k] for x in m_list], ddof=1)), 4) for k in ks},
                "ensemble_Macro_ROC_AUC": round(float(np.mean([roc_auc_score(Y_te[:, t], ens_p[:, t]) for t in range(num_tasks)])), 5),
                "ensemble_Macro_PR_AUC": round(float(np.mean([average_precision_score(Y_te[:, t], ens_p[:, t]) for t in range(num_tasks)])), 5),
            }

        # Same-budget bootstrap: HADR-AMP (Sub-1500) vs single-bag TabPFN-v2-LP (34-D & 64-D) & CC (64-D)
        same_budget_map = {
            "HADR-AMP (Sub-1500/seed)": hadr_sub_ens,
            "TabPFN-v2-LP (34-D Coarse)": prev_tabpfn["TabPFN-v2-LP (34-D Coarse)"].astype(np.float32),
            "TabPFN-v2-LP (64-D Phys+ESM)": prev_tabpfn["TabPFN-v2-LP (64-D Phys+ESM)"].astype(np.float32),
            "TabPFN-v2-CC (64-D Phys+ESM)": prev_tabpfn["TabPFN-v2-CC (64-D Phys+ESM)"].astype(np.float32),
        }
        boot_same_budget = run_all_paired_bootstraps_gpu(Y_te, same_budget_map, ref_key="HADR-AMP (Sub-1500/seed)", n_boot=2000, seed=42, device=device)

        # Full-data HADR-AMP vs Bag3 TabPFN-v2-LP
        full_vs_bag_map = {
            "HADR-AMP (Full)": hadr_full_ens,
            bag_variants[0]: bag34_ens,
            bag_variants[1]: bag64_ens,
        }
        boot_full_vs_bag = run_all_paired_bootstraps_gpu(Y_te, full_vs_bag_map, ref_key="HADR-AMP (Full)", n_boot=2000, seed=42, device=device)

        out["benchmarks"][ds] = {
            "bag3_unique_train_rows_covered": int(len(covered_bag_ids)),
            "bag3_train_coverage_frac": round(len(covered_bag_ids) / len(Y_tr_all), 4),
            "models": {
                "HADR-AMP (Sub-1500/seed)": summarize(hadr_sub_metrics, hadr_sub_ens),
                bag_variants[0]: summarize(bag_metrics[bag_variants[0]], bag34_ens),
                bag_variants[1]: summarize(bag_metrics[bag_variants[1]], bag64_ens),
            },
            "paired_bootstrap_HADR_Sub1500_vs_TabPFN_1500": boot_same_budget,
            "paired_bootstrap_HADR_Full_vs_TabPFN_Bag3": boot_full_vs_bag,
        }
        np.savez_compressed(
            f"results/same_budget_bagged_preds_{ds}.npz",
            y_te=Y_te,
            hadr_sub1500=hadr_sub_ens,
            tabpfn_bag3_34d=bag34_ens,
            tabpfn_bag3_64d=bag64_ens,
        )

        print(f"\n  === {ds.upper()} SUMMARY (Bag3 Coverage: {len(covered_bag_ids)}/{len(Y_tr_all)} = {len(covered_bag_ids)/len(Y_tr_all)*100:.2f}%) ===", flush=True)
        for mn in ["HADR-AMP (Sub-1500/seed)", bag_variants[0], bag_variants[1]]:
            mm = out["benchmarks"][ds]["models"][mn]["5seed_mean"]
            ss = out["benchmarks"][ds]["models"][mn]["5seed_std"]
            eap = out["benchmarks"][ds]["models"][mn]["ensemble_Macro_PR_AUC"]
            print(f"    {mn:35s} | 5s AUC={mm['Macro_ROC_AUC']:.4f}±{ss['Macro_ROC_AUC']:.4f}, PR={mm['Macro_PR_AUC']:.4f}±{ss['Macro_PR_AUC']:.4f}, EnsAP={eap:.5f}", flush=True)
        print("    [Same-Budget HADR-Sub1500 vs TabPFN-1500]:", {k: (v["delta_PR_AUC"], v["p_boot_PR_AUC_holm"]) for k, v in boot_same_budget.items()}, flush=True)
        print("    [Full HADR vs Bag3-TabPFN]:", {k: (v["delta_PR_AUC"], v["p_boot_PR_AUC_holm"]) for k, v in boot_full_vs_bag.items()}, flush=True)

    # ESCAPE evaluation on Exact_Dedup_All and Strict_Gapped_NW subsets
    subsets = {
        "Exact_Dedup_All": np.ones(len(esc_labels), dtype=bool),
        "Strict_Gapped_NW_global_le80": esc_nw_glob <= 0.80,
        "Strict_Gapped_NW_global_le60": esc_nw_glob <= 0.60,
        "Strict_Gapped_NW_cov80_le80": esc_nw_cov80 <= 0.80,
    }
    for src_ds in ["multiamp", "transimbamp"]:
        ckpt_paths = [f"checkpoints/hadr_amp_{src_ds}_seed{s}.pt" for s in SEEDS]
        hadr_full_esc = map_to_escape_4(predict_from_saved_checkpoints(ckpt_paths, esc_glob_raw, esc_esm2, device=device), src_ds)
        models_map = {"HADR-AMP (Full)": hadr_full_esc, **esc_ens[src_ds]}
        out["escape_external"][src_ds] = {}
        for sub_name, mask in subsets.items():
            y_sub = esc_labels[mask]
            sub_d = {"n_samples": int(mask.sum()), "models": {}}
            p3 = {}
            for mn, p4 in models_map.items():
                sub_d["models"][mn] = eval_escape_metrics(y_sub, p4[mask])
                p3[mn] = p4[mask, :3]
            sub_d["paired_bootstrap_3major_vs_HADR_Full"] = run_all_paired_bootstraps_gpu(
                y_sub[:, :3], p3, ref_key="HADR-AMP (Full)", n_boot=2000, seed=42, device=device
            )
            out["escape_external"][src_ds][sub_name] = sub_d

    out["total_elapsed_sec"] = round(time.time() - t0, 2)
    with open("results/same_budget_and_bagged_tabpfn.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results/same_budget_and_bagged_tabpfn.json in {out['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
