"""
Second Independent External Cross-Source Evaluation on PrMFTP (MFTP 21-Class Multi-Functional
Therapeutic Peptides Dataset; Yan et al., PLOS Computational Biology, 2022,
https://github.com/xialab-ahu/PrMFTP).

Protocol:
1. Loads official PrMFTP train.txt + test.txt (9,874 peptides across 21 therapeutic classes).
2. Removes ALL internal duplicates and ALL exact sequence overlaps with the ENTIRE union of
   development datasets (TransImbAMP U MultiAMP = 10,588 unique sequences) -> N=6,544 novel
   therapeutic peptides (comprising 5,688 therapeutic peptides without positive annotations on
   the 5 selected shared endpoints—note: 39 carry ACVP and 166 carry ATP annotations among the
   21 classes, so zero labels do not prove experimentally verified antimicrobial negativity—and
   856 peptides positive on at least one of the 5 shared endpoints: ABP, AFP, AVP, ACP, APP).
3. Runs 100% EXHAUSTIVE exact gapped Needleman-Wunsch audit (Bio.Align.PairwiseAligner +
   exact amino-acid multiset upper-bound pruning) against ALL 10,588 unique dev sequences to
   construct 0.00% zero-exceedance Strict_Gapped_NW_global <= 80% / <= 60% and
   Strict_Gapped_NW_cov80 <= 80% subsets.
4. Extracts 288-D biophysical descriptors and frozen Layer-33 ESM-2 (650M) embeddings.
5. Replays LOCKED strict-FP32 HADR-AMP checkpoints (MultiAMP and TransImbAMP, zero retraining)
   against the 5 project-retrained locked baselines (RF-STL + Phys-kNN, Fused-ML-kNN,
   Phys+ESM-MLP, Phys+ESM-XGB, ESM2-650M-MTL) across BOTH:
     - 5-Endpoint Positive Subset (N=856; ABP 26.2%, AFP 32.5%, AVP 27.2%, ACP 15.5%, APP 10.6%)
     - All-Therapeutic Exact-Dedup Set (N=6,544, including 5,688 therapeutic peptides with zero
       annotations on the 5 shared endpoints)
     - Plus strict exhaustive NW-global <=80% and <=60% zero-exceedance subsets!
"""
import os
import sys
import re
import gc
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import encode_sequence_and_biophysics
from src.extract_esm2_and_homology import load_esm2_model, extract_esm2_embeddings
from src.models import ESM2_MTL_Baseline, compute_knn_memory_probs
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from src.run_experiments import (
    GPUDataCache,
    prepare_dl_job,
    instantiate_job_on_main_thread,
    execute_dl_job_on_stream,
    select_best_beta_on_val,
    fuse_probs_in_logit_space,
    run_all_paired_bootstraps_gpu,
)
from scripts.run_reviewer_supplements import run_fused_mlknn, run_fused_mlp, run_fused_xgb
from scripts.cross_dataset_blind_and_export import predict_from_saved_checkpoints
from scripts.full_gapped_homology_audit import run_exhaustive_nw, clean_seq

SEEDS = [42, 1024, 2024, 2025, 2026]
SHARED_TASKS = ["ABP", "AFP", "AVP", "ACP", "APP"]


def load_prmftp_raw():
    txt = open("data/raw/prmftp/main.py", "r", encoding="utf-8").read()
    m = re.search(r"peptide_type\s*=\s*\[([^\]]+)\]", txt, re.S)
    types = eval("[" + m.group(1) + "]")
    idxs = [types.index(k) for k in SHARED_TASKS]

    def read_fasta_labels(path):
        seqs, labs = [], []
        lines = [l.strip() for l in open(path, "r", encoding="utf-8") if l.strip()]
        for i in range(0, len(lines), 2):
            lab = [int(c) for c in lines[i][1:]]
            seq = "".join(c for c in lines[i + 1].upper() if c.isalpha())
            seqs.append(seq)
            labs.append([lab[j] for j in idxs])
        return seqs, np.array(labs, dtype=np.float32)

    s_tr, y_tr = read_fasta_labels("data/raw/prmftp/train.txt")
    s_te, y_te = read_fasta_labels("data/raw/prmftp/test.txt")
    return s_tr + s_te, np.vstack([y_tr, y_te])


def load_all_dev_seqs():
    dev = set()
    for p, col in [
        ("data/raw/transimbamp/train_mtl.csv", "Sequence"),
        ("data/raw/transimbamp/test_mtl.csv", "Sequence"),
        ("data/raw/multiamp/multiAMP_train.csv", "sequence"),
        ("data/raw/multiamp/multiAMP_test.csv", "sequence"),
    ]:
        df = pd.read_csv(p)
        for s in df[col].astype(str):
            dev.add(clean_seq(s))
    return sorted(dev)


def map_source_to_prmftp5(probs: np.ndarray, source_ds: str) -> np.ndarray:
    """Maps source dataset predictions to PrMFTP 5 shared endpoints [ABP, AFP, AVP, ACP, APP]."""
    if source_ds == "multiamp":
        # MultiAMP: ['Antibacterial', 'MammalianCells', 'Antifungal', 'Antiviral', 'Anticancer', 'Antiparasitic']
        return probs[:, [0, 2, 3, 4, 5]].astype(np.float32)
    else:
        # TransImbAMP: ['AntiGramp', 'AntiGramn', 'Antifungal', 'Antiviral', 'Anticancer', 'Antimammal', 'Antiparasite']
        ab = np.maximum(probs[:, 0], probs[:, 1])
        return np.stack([ab, probs[:, 2], probs[:, 3], probs[:, 4], probs[:, 6]], axis=1).astype(np.float32)


def eval_5task_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    aucs, aps = [], []
    per_task = {}
    for t, name in enumerate(SHARED_TASKS):
        yt, yp = y_true[:, t], probs[:, t]
        auc_v = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")
        ap_v = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")
        aucs.append(auc_v)
        aps.append(ap_v)
        per_task[name] = {"ROC_AUC": round(auc_v, 4), "PR_AUC": round(ap_v, 4)}
    return {
        "Macro5_ROC_AUC": round(float(np.nanmean(aucs)), 4),
        "Macro5_PR_AUC": round(float(np.nanmean(aps)), 4),
        "Macro4_NoAPP_ROC_AUC": round(float(np.nanmean(aucs[:4])), 4),
        "Macro4_NoAPP_PR_AUC": round(float(np.nanmean(aps[:4])), 4),
        "per_task": per_task,
    }


def predict_5_baselines(src_ds: str, ext_glob_raw: np.ndarray, ext_esm: np.ndarray, device: torch.device) -> dict:
    """Fits the exact 5 locked project baselines on src_ds (5 seeds, exact split indices) and predicts on ext."""
    z = dict(np.load(f"data/processed/{src_ds}.npz", allow_pickle=True))
    task_cols = [str(x) for x in z["task_cols"]]
    num_tasks = len(task_cols)
    tr_glob_raw = z["tr_glob_raw"].astype(np.float32)
    tr_esm = z["tr_esm2"].astype(np.float32)
    Y_tr_all = z["tr_labels"].astype(np.float32)
    exp_npz = np.load(f"results/exported_hadr_seed_preds_{src_ds}.npz", allow_pickle=True)

    names = ["RF-STL + Phys-kNN", "Fused-ML-kNN", "Phys+ESM-MLP", "Phys+ESM-XGB", "ESM2-650M-MTL"]
    accum = {n: [] for n in names}

    gpu_cache = GPUDataCache(z, device)
    ext_esm_t = torch.tensor(ext_esm, dtype=torch.float32, device=device)
    ext_tok_d = torch.zeros((len(ext_esm), 100), dtype=torch.long, device=device)
    ext_rp_d = torch.zeros((len(ext_esm), 100, 8), dtype=torch.float32, device=device)

    for s_i, seed in enumerate(SEEDS):
        tr_idx = exp_npz["train_indices"][s_i]
        val_idx = exp_npz["val_indices"][s_i]
        sc = StandardScaler()
        X_tr_p = sc.fit_transform(tr_glob_raw[tr_idx]).astype(np.float32)
        X_val_p = sc.transform(tr_glob_raw[val_idx]).astype(np.float32)
        X_ext_p = sc.transform(ext_glob_raw).astype(np.float32)

        E_tr, E_val, E_ext = tr_esm[tr_idx], tr_esm[val_idx], ext_esm
        Y_tr, Y_val = Y_tr_all[tr_idx], Y_tr_all[val_idx]

        # 1. RF-STL + Phys-kNN (exact same hyperparameters as run_experiments.py & external_escape_blind_test.py)
        rf_val = np.zeros_like(Y_val)
        rf_ext = np.zeros((len(ext_glob_raw), num_tasks), dtype=np.float32)
        for t in range(num_tasks):
            rf = RandomForestClassifier(
                n_estimators=120, max_depth=14,
                class_weight="balanced", n_jobs=-1, random_state=seed
            )
            rf.fit(X_tr_p, Y_tr[:, t].astype(int))
            rf_val[:, t] = rf.predict_proba(X_val_p)[:, 1]
            rf_ext[:, t] = rf.predict_proba(X_ext_p)[:, 1]

        mem_x_t = torch.tensor(X_tr_p, dtype=torch.float32, device=device)
        mem_y_t = torch.tensor(Y_tr, dtype=torch.float32, device=device)
        knn_val = compute_knn_memory_probs(
            mem_x_t, mem_y_t, torch.tensor(X_val_p, dtype=torch.float32, device=device), k=25, temp=12.0
        ).cpu().numpy()
        knn_ext = compute_knn_memory_probs(
            mem_x_t, mem_y_t, torch.tensor(X_ext_p, dtype=torch.float32, device=device), k=25, temp=12.0
        ).cpu().numpy()
        beta = select_best_beta_on_val(Y_val, rf_val, knn_val, task_cols)
        accum["RF-STL + Phys-kNN"].append(fuse_probs_in_logit_space(rf_ext, knn_ext, beta))

        # 2. Fused-ML-kNN
        _, p_mlknn = run_fused_mlknn(X_tr_p, E_tr, Y_tr, X_val_p, E_val, X_ext_p, E_ext, device, k=25)
        accum["Fused-ML-kNN"].append(p_mlknn)

        # 3. Phys+ESM-MLP (1568-D)
        X_tr_f = np.hstack([X_tr_p, E_tr]).astype(np.float32)
        X_val_f = np.hstack([X_val_p, E_val]).astype(np.float32)
        X_ext_f = np.hstack([X_ext_p, E_ext]).astype(np.float32)
        _, p_mlp = run_fused_mlp(X_tr_f, Y_tr, X_val_f, Y_val, X_ext_f, device, seed=seed)
        accum["Phys+ESM-MLP"].append(p_mlp)

        # 4. Phys+ESM-XGB (1568-D)
        _, p_xgb = run_fused_xgb(X_tr_f, Y_tr, X_val_f, X_ext_f, seed=seed)
        accum["Phys+ESM-XGB"].append(p_xgb)

        # 5. ESM2-650M-MTL
        job = prepare_dl_job(
            tag=f"esm_mtl_s{seed}",
            model_fn=lambda: ESM2_MTL_Baseline(num_tasks=num_tasks, esm_dim=E_tr.shape[1], d_model=256),
            loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=True),
            gpu_cache=gpu_cache, epochs=28, batch_size=192, lr=1.2e-3,
            seed=seed, train_idx_np=tr_idx, val_idx_np=val_idx,
            top_k_avg=3, return_top_k_states=True
        )
        instantiate_job_on_main_thread(job)
        res = execute_dl_job_on_stream(job, None)
        ext_gp_d = torch.tensor(X_ext_p, dtype=torch.float32, device=device)
        snaps = []
        for sd in res["top_k_states"]:
            m = ESM2_MTL_Baseline(num_tasks=num_tasks, esm_dim=E_tr.shape[1], d_model=256).to(device)
            m.load_state_dict({k: v.to(device) for k, v in sd.items()})
            m.eval()
            with torch.no_grad():
                lg = m(ext_tok_d, ext_rp_d, ext_gp_d, esm_emb=ext_esm_t)
                snaps.append(torch.sigmoid(lg.float()).cpu().numpy())
            del m
        accum["ESM2-650M-MTL"].append(np.mean(snaps, axis=0))

    del gpu_cache
    gc.collect()
    torch.cuda.empty_cache()

    return {n: map_source_to_prmftp5(np.mean(accum[n], axis=0), src_ds) for n in names}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Second Independent External Evaluation (PrMFTP, Yan et al., PLOS Comput. Biol. 2022) on {device}...", flush=True)

    npz_cache = "data/processed/prmftp_external.npz"
    dev_seqs = load_all_dev_seqs()
    dev_set = set(dev_seqs)

    if os.path.exists(npz_cache):
        z = np.load(npz_cache, allow_pickle=True)
        seqs = z["seqs"].tolist()
        labels = z["labels"].astype(np.float32)
        glob_raw = z["glob_raw"].astype(np.float32)
        esm2 = z["esm2"].astype(np.float32)
        nw_glob = z["nw_global_max_id"].astype(np.float32)
        nw_cov80 = z["nw_cov80_max_id"].astype(np.float32)
        print(f"Loaded cached {npz_cache} (N={len(seqs)})", flush=True)
    else:
        raw_seqs, raw_labels = load_prmftp_raw()
        seen = set()
        seqs, lab_list = [], []
        for s, y in zip(raw_seqs, raw_labels):
            cs = clean_seq(s)
            if len(cs) < 5 or cs in dev_set or cs in seen:
                continue
            seen.add(cs)
            seqs.append(cs)
            lab_list.append(y)
        labels = np.array(lab_list, dtype=np.float32)
        print(f"PrMFTP after exact dedup vs {len(dev_seqs)} dev seqs: N={len(seqs)} (active AMP/ACP={int((labels.sum(axis=1)>0).sum())})", flush=True)

        # 1. Extract 288-D biophysical descriptors
        t_f = time.time()
        glob_raw = np.zeros((len(seqs), 288), dtype=np.float32)
        for i, s in enumerate(seqs):
            _, _, g = encode_sequence_and_biophysics(s, max_len=100)
            glob_raw[i] = g
        print(f"  Extracted 288-D biophysical descriptors in {time.time()-t_f:.1f}s", flush=True)

        # 2. Extract frozen ESM-2 (650M) embeddings
        t_e = time.time()
        tok, esm_model = load_esm2_model(device)
        esm2 = extract_esm2_embeddings(seqs, tok, esm_model, device, batch_size=128)
        del tok, esm_model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Extracted ESM-2 (650M) embeddings in {time.time()-t_e:.1f}s", flush=True)

        # 3. 100% Exhaustive exact gapped Needleman-Wunsch audit vs ALL 10,588 dev seqs
        t_nw = time.time()
        n_workers = max(2, min(12, (os.cpu_count() or 4) - 2))
        nw_glob, nw_cov80, eg, ec = run_exhaustive_nw(seqs, dev_seqs, n_workers=n_workers)
        print(f"  100% Exhaustive Gapped NW ({len(seqs)} x {len(dev_seqs)} = {len(seqs)*len(dev_seqs):,} pairs) finished in {time.time()-t_nw:.1f}s", flush=True)

        np.savez_compressed(
            npz_cache,
            seqs=np.array(seqs),
            labels=labels,
            glob_raw=glob_raw,
            esm2=esm2,
            nw_global_max_id=nw_glob,
            nw_cov80_max_id=nw_cov80,
        )

    active_mask = labels.sum(axis=1) > 0
    subsets = {
        "Active_AMP_ACP_ExactDedup": active_mask,
        "Active_Strict_NW_global_le80": active_mask & (nw_glob <= 0.80),
        "Active_Strict_NW_global_le60": active_mask & (nw_glob <= 0.60),
        "Active_Strict_NW_cov80_le80": active_mask & (nw_cov80 <= 0.80),
        "All_Therapeutic_ExactDedup": np.ones(len(seqs), dtype=bool),
        "All_Therapeutic_Strict_NW_global_le80": nw_glob <= 0.80,
    }

    report = {
        "dataset_meta": {
            "source": "PrMFTP (Yan et al., PLOS Computational Biology, 2022, 18(9): e1010511; github.com/xialab-ahu/PrMFTP)",
            "raw_total": 9874,
            "dev_union_dedup_size": len(dev_seqs),
            "exact_dedup_all_therapeutic_n": int(len(seqs)),
            "exact_dedup_active_amp_acp_n": int(active_mask.sum()),
            "shared_tasks": SHARED_TASKS,
            "active_prevalence": {t: round(float(labels[active_mask, i].mean()), 4) for i, t in enumerate(SHARED_TASKS)},
            "all_therapeutic_prevalence": {t: round(float(labels[:, i].mean()), 4) for i, t in enumerate(SHARED_TASKS)},
            "positive_counts": {t: int(labels[:, i].sum()) for i, t in enumerate(SHARED_TASKS)},
            "nw_audit_active_gt80_global": int((nw_glob[active_mask] > 0.80).sum()),
            "nw_audit_active_gt60_global": int((nw_glob[active_mask] > 0.60).sum()),
            "nw_audit_all_gt80_global": int((nw_glob > 0.80).sum()),
        },
        "evaluations": {},
    }

    save_preds = {"y_prmftp5": labels, "active_mask": active_mask, "nw_glob": nw_glob, "nw_cov80": nw_cov80}

    for src_ds in ["multiamp", "transimbamp"]:
        print(f"\n=== Source Locked Models: {src_ds.upper()} -> PrMFTP ===", flush=True)
        ckpt_paths = [f"checkpoints/hadr_amp_{src_ds}_seed{s}.pt" for s in SEEDS]
        hadr_raw = predict_from_saved_checkpoints(ckpt_paths, glob_raw, esm2, device=device)
        hadr_5 = map_source_to_prmftp5(hadr_raw, src_ds)

        base_preds = predict_5_baselines(src_ds, glob_raw, esm2, device=device)
        all_models = {"HADR-AMP (Full)": hadr_5, **base_preds}
        for mn, p5 in all_models.items():
            save_preds[f"{src_ds}__{mn}"] = p5

        report["evaluations"][src_ds] = {}
        for sub_name, mask in subsets.items():
            y_sub = labels[mask]
            sub_res = {
                "n_samples": int(mask.sum()),
                "positive_counts": {t: int(y_sub[:, i].sum()) for i, t in enumerate(SHARED_TASKS)},
                "models": {},
            }
            p_map5 = {}
            p_map4 = {}
            for mn, p5 in all_models.items():
                sub_res["models"][mn] = eval_5task_metrics(y_sub, p5[mask])
                p_map5[mn] = p5[mask]
                p_map4[mn] = p5[mask, :4]

            sub_res["paired_bootstrap_5task_vs_HADR"] = run_all_paired_bootstraps_gpu(
                y_sub, p_map5, ref_key="HADR-AMP (Full)", n_boot=2000, seed=42, device=device
            )
            sub_res["paired_bootstrap_4task_NoAPP_vs_HADR"] = run_all_paired_bootstraps_gpu(
                y_sub[:, :4], p_map4, ref_key="HADR-AMP (Full)", n_boot=2000, seed=42, device=device
            )
            report["evaluations"][src_ds][sub_name] = sub_res

            if sub_name in ("Active_AMP_ACP_ExactDedup", "Active_Strict_NW_global_le80", "Active_Strict_NW_global_le60", "All_Therapeutic_ExactDedup"):
                print(f"  [PrMFTP {src_ds} | {sub_name} (N={int(mask.sum())})]", flush=True)
                for mn in all_models:
                    em = sub_res["models"][mn]
                    b5 = sub_res["paired_bootstrap_5task_vs_HADR"].get(mn, {})
                    p_str = f" | HADR-dPR5={b5['delta_PR_AUC']:+.4f} (p_holm={b5['p_boot_PR_AUC_holm']:.4f})" if b5 else ""
                    print(
                        f"    {mn:22s} | 5T AUC={em['Macro5_ROC_AUC']:.4f}, PR={em['Macro5_PR_AUC']:.4f} | "
                        f"4T(NoAPP) AUC={em['Macro4_NoAPP_ROC_AUC']:.4f}, PR={em['Macro4_NoAPP_PR_AUC']:.4f}{p_str}",
                        flush=True,
                    )

    np.savez_compressed("results/prmftp_external_preds.npz", **save_preds)
    report["total_elapsed_sec"] = round(time.time() - t0, 2)
    with open("results/prmftp_external_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved results/prmftp_external_eval.json in {report['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
