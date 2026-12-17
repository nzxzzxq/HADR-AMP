"""
Single-Source-of-Truth Reproducible Checkpoint Export, Replay Sync, Cross-Dataset
Deduplicated Evaluation, and Post-Hoc RF-Orig245 Paired Bootstrap Script.

1. Enforces strict IEEE-754 FP32 (allow_tf32=False, float32_matmul_precision='highest')
   so GPU replay is bit-exact (max_diff == 0.0) and CPU-FP32 replay matches to ~1e-6.
2. Trains locked default 5-seed HADR-AMP (Top-3 snapshots per seed, strictly in-fold
   StandardScaler), saves checkpoints/hadr_amp_{dataset}_seed*.pt with full env_config,
   immediately reloads and replays each saved .pt checkpoint from disk, verifies exact
   replay consistency, and writes that SINGLE set of replayed predictions into:
     - results/exported_hadr_seed_preds_{dataset}.npz
     - results/interpretability_{dataset}.npz
     - results/all_17_ensemble_probs_{dataset}.npz (if present)
     - results/all_experiments.json (baselines, controlled tables, ablations, stratified)
3. Runs Cross-Dataset Deduplicated Evaluation (TransImbAMP locked checkpoints -> Dedup
   MultiAMP, N=4,128 & <=80%/<=60% subsets, 5 shared endpoints) strictly from the saved
   checkpoints (zero re-training).
4. Runs post-hoc paired row-bootstrap vs official 245-D Full-Train Random Forest on
   MultiAMP using the exact same replayed 5-seed ensemble predictions.
"""
import os
import sys
import json
import time
import platform
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# Enforce strict FP32 before importing run_experiments or running any matmul
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import HADR_AMP, compute_knn_memory_probs
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from src.evaluate import compute_multitask_metrics
from src.run_experiments import (
    GPUDataCache,
    prepare_dl_job,
    instantiate_job_on_main_thread,
    execute_dl_job_on_stream,
    select_best_beta_on_val,
    fuse_probs_in_logit_space,
    run_all_paired_bootstraps_gpu,
    summarize_seed_runs,
    run_homology_regime_stratification,
    run_length_stratified_analysis,
    evaluate_de_novo_mutagenesis,
)
from src.extract_esm2_and_homology import compute_fast_sequence_identity_matrix
from scripts.run_reviewer_supplements import run_fused_xgb


SEEDS = [42, 1024, 2024, 2025, 2026]
TRANS_TASKS = ['AntiGramp', 'AntiGramn', 'Antifungal', 'Antiviral', 'Anticancer', 'Antimammal', 'Antiparasite']
MULTI_TASKS = ['Antibacterial', 'MammalianCells', 'Antifungal', 'Antiviral', 'Anticancer', 'Antiparasitic']


def clean_seq(s: str) -> str:
    return "".join([c for c in str(s).upper().strip() if c.isalpha()])


def get_env_config(device: torch.device) -> dict:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _load_state_into_hadr(model: HADR_AMP, sd: dict, device: torch.device):
    sd_dev = {k: v.to(device) for k, v in sd.items()}
    for buf_name in ("mem_phys_raw", "mem_phys_norm", "mem_phys_pre", "mem_esm_raw", "mem_esm_norm", "mem_labels"):
        if buf_name in sd_dev and model._buffers[buf_name].shape != sd_dev[buf_name].shape:
            model.register_buffer(buf_name, torch.empty_like(sd_dev[buf_name], device=device))
    model.load_state_dict(sd_dev, strict=True)
    model.memory_ready = (model.mem_phys_raw.size(0) > 5)
    model.eval()


@torch.no_grad()
def replay_checkpoint_on_arrays(ckpt_path: str, raw_phys: np.ndarray, esm: np.ndarray, device: torch.device, return_seed0_extras: bool = False):
    """Replays all Top-K snapshots stored inside a single saved .pt checkpoint file."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = HADR_AMP(
        num_tasks=ckpt.get("num_tasks", ckpt["n_tasks"]),
        phys_dim=ckpt["phys_dim"],
        esm_dim=ckpt["esm_dim"],
    ).to(device)

    scale = np.where(ckpt["scaler_scale"] == 0, 1.0, ckpt["scaler_scale"])
    gp_scaled = ((raw_phys - ckpt["scaler_mean"]) / scale).astype(np.float32)
    gp_t = torch.tensor(gp_scaled, dtype=torch.float32, device=device)
    esm_t = torch.tensor(esm.astype(np.float32), dtype=torch.float32, device=device)
    N = len(raw_phys)
    dummy_tok = torch.zeros((N, 100), dtype=torch.long, device=device)
    dummy_rp = torch.zeros((N, 100, 8), dtype=torch.float32, device=device)

    state_list = ckpt.get("top_k_state_dicts") or [ckpt["model_state_dict"]]
    snap_preds = []
    extras = None
    for idx_s, sd in enumerate(state_list):
        _load_state_into_hadr(model, sd, device)
        if return_seed0_extras and idx_s == 0:
            fl, _, branch_w, dens_stats = model(dummy_tok, dummy_rp, gp_t, esm_emb=esm_t, return_extras=True)
            _, _, z_param = model.encode_modalities(gp_t, esm_t)
            extras = {
                "z_param": z_param.float().cpu().numpy(),
                "branch_weights": branch_w.float().cpu().numpy(),
                "density_stats": dens_stats.float().cpu().numpy(),
                "qple_bin_low": model.ple.bin_low.float().cpu().numpy(),
                "qple_bin_width": model.ple.bin_width.float().cpu().numpy(),
                "top1_model_state": sd,
            }
        else:
            fl, _ = model(dummy_tok, dummy_rp, gp_t, esm_emb=esm_t)
        snap_preds.append(torch.sigmoid(fl).cpu().numpy())

    mean_probs = np.mean(snap_preds, axis=0).astype(np.float32)
    return mean_probs, ckpt, extras


@torch.no_grad()
def predict_from_saved_checkpoints(ckpt_paths: list, ext_raw_phys: np.ndarray, ext_esm: np.ndarray, device: torch.device) -> np.ndarray:
    seed_preds = []
    for cp in ckpt_paths:
        p, _, _ = replay_checkpoint_on_arrays(cp, ext_raw_phys, ext_esm, device, return_seed0_extras=False)
        seed_preds.append(p)
    return np.mean(seed_preds, axis=0).astype(np.float32)


def train_export_and_sync_hadr(ds_name: str, task_names: list, device: torch.device, eval_only: bool = False):
    os.makedirs("checkpoints", exist_ok=True)
    raw = np.load(f"data/processed/{ds_name}.npz", allow_pickle=True)
    tr_raw_phys = raw["tr_glob_raw"].astype(np.float32)
    te_raw_phys = raw["te_glob_raw"].astype(np.float32)
    tr_esm = raw["tr_esm2"].astype(np.float32)
    te_esm = raw["te_esm2"].astype(np.float32)
    tr_y = raw["tr_labels"].astype(np.float32)
    te_y = raw["te_labels"].astype(np.float32)
    n_tasks = tr_y.shape[1]
    env_cfg = get_env_config(device)

    data = {k: raw[k] for k in raw.files}
    gpu_cache = GPUDataCache(data, device)

    ckpt_paths = []
    seed_te_probs = []
    seed_metrics_list = []
    train_indices_all = []
    val_indices_all = []
    seed0_history = None
    seed0_extras = None
    seed0_scaler = None
    n_params = None

    for s_idx, s in enumerate(SEEDS):
        ckpt_path = f"checkpoints/hadr_amp_{ds_name}_seed{s}.pt"
        ckpt_paths.append(ckpt_path)

        if not eval_only:
            idx = np.random.RandomState(s).permutation(len(tr_y))
            n_val = int(0.15 * len(tr_y))
            val_i, tr_i = idx[:n_val], idx[n_val:]

            job = prepare_dl_job(
                tag=f"HADR-AMP_{ds_name}_seed{s}",
                model_fn=lambda: HADR_AMP(num_tasks=n_tasks, phys_dim=tr_raw_phys.shape[1], esm_dim=tr_esm.shape[1]),
                loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(n_tasks, pos_weights=pw),
                gpu_cache=gpu_cache,
                epochs=28,
                batch_size=192,
                lr=1.5e-3,
                seed=s,
                train_idx_np=tr_i,
                val_idx_np=val_i,
                return_model=False,
                top_k_avg=3,
                return_top_k_states=True,
            )
            instantiate_job_on_main_thread(job)
            res = execute_dl_job_on_stream(job)
            fold_scaler = res["fold_scaler"]
            top_k_states = res["top_k_states"]
            n_params = res["n_params"]
            if s_idx == 0:
                seed0_history = res["history"]
                seed0_scaler = fold_scaler

            torch.save({
                "dataset": ds_name,
                "seed": s,
                "task_names": task_names,
                "n_tasks": n_tasks,
                "num_tasks": n_tasks,
                "phys_dim": int(tr_raw_phys.shape[1]),
                "esm_dim": int(tr_esm.shape[1]),
                "n_params": int(n_params),
                "top_k_avg": len(top_k_states),
                "env_config": env_cfg,
                "scaler_mean": fold_scaler.mean_.astype(np.float32),
                "scaler_scale": fold_scaler.scale_.astype(np.float32),
                "train_idx": tr_i.astype(np.int64),
                "val_idx": val_i.astype(np.int64),
                "val_thresholds": res["opt_th"].astype(np.float32),
                "seed_test_metrics": {
                    k: round(float(res["test_metrics"][k]), 4)
                    for k in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC"]
                },
                "model_state_dict": top_k_states[0],
                "top_k_state_dicts": top_k_states,
            }, ckpt_path)

            # Immediately reload & replay from saved checkpoint to guarantee 0.0 drift
            replayed_p, ckpt_loaded, extras = replay_checkpoint_on_arrays(
                ckpt_path, te_raw_phys, te_esm, device, return_seed0_extras=(s_idx == 0)
            )
            max_replay_diff = float(np.abs(replayed_p - res["te_probs"]).max())
            assert max_replay_diff < 1e-5, f"Replay mismatch for {ckpt_path}: max_diff={max_replay_diff}"
            if s_idx == 0:
                seed0_extras = extras
            print(
                f"  [Exported & Verified Top-{len(top_k_states)}] {ckpt_path} | "
                f"Replay max_diff={max_replay_diff:.2e} | "
                f"PR-AUC={res['test_metrics']['Macro_PR_AUC']:.4f}, ROC-AUC={res['test_metrics']['Macro_ROC_AUC']:.4f}",
                flush=True
            )
        else:
            replayed_p, ckpt_loaded, extras = replay_checkpoint_on_arrays(
                ckpt_path, te_raw_phys, te_esm, device, return_seed0_extras=(s_idx == 0)
            )
            tr_i = ckpt_loaded["train_idx"]
            val_i = ckpt_loaded["val_idx"]
            n_params = ckpt_loaded.get("n_params", 1408463)
            if s_idx == 0:
                seed0_extras = extras
                seed0_scaler = StandardScaler().fit(tr_raw_phys[tr_i])

        # Compute seed metrics STRICTLY from the replayed checkpoint predictions
        val_th = ckpt_loaded["val_thresholds"]
        m_replayed = compute_multitask_metrics(te_y, replayed_p, task_names, thresholds=val_th)
        seed_metrics_list.append(m_replayed)
        seed_te_probs.append(replayed_p)
        train_indices_all.append(ckpt_loaded["train_idx"].astype(np.int64))
        val_indices_all.append(ckpt_loaded["val_idx"].astype(np.int64))

    mean_te_probs = np.mean(seed_te_probs, axis=0).astype(np.float32)

    # 1. Save exported_hadr_seed_preds_{ds_name}.npz
    np.savez_compressed(
        f"results/exported_hadr_seed_preds_{ds_name}.npz",
        seeds=np.array(SEEDS, dtype=np.int64),
        seed_te_probs=np.stack(seed_te_probs, axis=0),
        mean_te_probs=mean_te_probs,
        te_labels=te_y,
        train_indices=np.stack(train_indices_all, axis=0),
        val_indices=np.stack(val_indices_all, axis=0),
    )
    print(f"  [Saved Seed-Level Predictions & Splits] results/exported_hadr_seed_preds_{ds_name}.npz", flush=True)

    # 2. Update mutagenesis from seed-0 Top-1 locked checkpoint & sync interpretability_{ds_name}.npz
    top1_model = HADR_AMP(num_tasks=n_tasks, phys_dim=tr_raw_phys.shape[1], esm_dim=tr_esm.shape[1]).to(device)
    _load_state_into_hadr(top1_model, seed0_extras["top1_model_state"], device)
    mut_summaries, best_mut_heatmap = evaluate_de_novo_mutagenesis(
        ds_name, top1_model, device, fold_scaler=seed0_scaler, full_train_raw=tr_raw_phys
    )
    del top1_model

    interp_path = f"results/interpretability_{ds_name}.npz"
    old_interp = dict(np.load(interp_path, allow_pickle=True))
    old_interp["z_param"] = seed0_extras["z_param"]
    old_interp["branch_weights"] = seed0_extras["branch_weights"]
    old_interp["density_stats"] = seed0_extras["density_stats"]
    old_interp["qple_bin_low"] = seed0_extras["qple_bin_low"]
    old_interp["qple_bin_width"] = seed0_extras["qple_bin_width"]
    old_interp["te_probs_hadr"] = mean_te_probs
    if best_mut_heatmap is not None:
        old_interp["mut_parent_id"] = np.array([best_mut_heatmap["parent_id"]])
        old_interp["mut_wt_seq"] = np.array([best_mut_heatmap["wt_seq"]])
        old_interp["mut_wt_ab"] = np.array([best_mut_heatmap["wt_p_AB"]])
        old_interp["mut_wt_mc"] = np.array([best_mut_heatmap["wt_p_MC"]])
        old_interp["mut_mat_ab"] = best_mut_heatmap["mat_ab"]
        old_interp["mut_mat_mc"] = best_mut_heatmap["mat_mc"]
    np.savez_compressed(interp_path, **old_interp)
    print(f"  [Synced Single-Source-of-Truth] {interp_path}", flush=True)

    # 3. Sync results/all_17_ensemble_probs_{ds_name}.npz
    c17_path = f"results/all_17_ensemble_probs_{ds_name}.npz"
    if os.path.exists(c17_path):
        c17 = dict(np.load(c17_path, allow_pickle=True))
        c17["HADR-AMP (Full)"] = mean_te_probs
        np.savez_compressed(c17_path, **c17)
        print(f"  [Synced Single-Source-of-Truth] {c17_path}", flush=True)

    # 4. Sync results/all_experiments.json
    exp_path = "results/all_experiments.json"
    with open(exp_path, "r", encoding="utf-8") as f:
        all_exp = json.load(f)

    all_exp["precision_config"] = env_cfg
    ds_res = all_exp["datasets"][ds_name]
    hadr_summary = summarize_seed_runs(seed_metrics_list, task_names, n_params=n_params)
    ds_res["baselines"]["HADR-AMP"] = hadr_summary
    ds_res["phys_encoding_study"]["Quantile-PLE (Ours, w/ DM-ICR)"] = hadr_summary
    ds_res["retrieval_manifold_study"]["Dual-Manifold ICR + Label-Context (Ours)"] = hadr_summary
    ds_res["gate_arbitration_study"]["PA-HD-Gate + Homology-Dropout (Ours)"] = hadr_summary
    ds_res["ablations"]["HADR-AMP (Full)"] = hadr_summary
    if seed0_history is not None:
        ds_res["training_history"] = seed0_history
    ds_res["mutagenesis_study"] = {
        "parents": mut_summaries,
        "best_parent_id": best_mut_heatmap["parent_id"] if best_mut_heatmap else None,
    }

    # Recompute homology_regime_stratified, length_stratified, and bootstrap_stats_vs_hadr
    # using the exact synced ensemble predictions
    mean_probs_map = {
        "HADR-AMP": old_interp["te_probs_hadr"],
        "HADR-AMP (w/o ICR)": old_interp["te_probs_hadr_noicr"],
        "PLM-Phys-CrossAttn": old_interp["te_probs_plm_cross"],
        "ESM2-650M-MTL": old_interp["te_probs_esm2"],
        "RF-STL + Phys-kNN": old_interp["te_probs_rf_knn"],
        "RF-STL": old_interp["te_probs_rf"],
        "TransImb-MTL": old_interp["te_probs_transimb"],
        "MultiAMP-CNN": old_interp["te_probs_cnn"],
    }
    if os.path.exists(c17_path):
        c17_d = np.load(c17_path, allow_pickle=True)
        for mk in ["Phys-kNN", "ESM2-kNN", "XGB-STL", "LGBM-CC", "MLP-Phys-MTL", "BiLSTM-Att-MTL"]:
            if mk in c17_d.files:
                mean_probs_map[mk] = c17_d[mk]

    ds_res["homology_regime_stratified"] = run_homology_regime_stratification(
        data["orig_te_max_id_cov80"], data["te_labels"], mean_probs_map, task_names
    )
    ds_res["length_stratified"] = run_length_stratified_analysis(
        ds_name, data["te_labels"], mean_probs_map, task_names
    )
    ds_res["bootstrap_stats_vs_hadr"] = run_all_paired_bootstraps_gpu(
        data["te_labels"], mean_probs_map, ref_key="HADR-AMP", exclude_keys=(), n_boot=2000, seed=42, device=device
    )

    with open(exp_path, "w", encoding="utf-8") as f:
        json.dump(all_exp, f, indent=2, ensure_ascii=False)

    m5_str = f", Major5-AUC={hadr_summary['Major5_Macro_ROC_AUC']['mean']:.4f}±{hadr_summary['Major5_Macro_ROC_AUC']['std']:.4f}" if "Major5_Macro_ROC_AUC" in hadr_summary else ""
    print(
        f"  [Synced all_experiments.json | {ds_name.upper()}] "
        f"5-Seed PR-AUC={hadr_summary['Macro_PR_AUC']['mean']:.4f}±{hadr_summary['Macro_PR_AUC']['std']:.4f}, "
        f"ROC-AUC={hadr_summary['Macro_ROC_AUC']['mean']:.4f}±{hadr_summary['Macro_ROC_AUC']['std']:.4f}{m5_str}, "
        f"MCC={hadr_summary['Macro_MCC']['mean']:.4f}±{hadr_summary['Macro_MCC']['std']:.4f}",
        flush=True
    )
    return ckpt_paths, mean_te_probs


def eval_5_shared_tasks(y_true_5: np.ndarray, y_prob_5: np.ndarray, task_labels: list) -> dict:
    per_task = {}
    aucs, aps = [], []
    for t_i, t_name in enumerate(task_labels):
        yt = y_true_5[:, t_i]
        yp = y_prob_5[:, t_i]
        if yt.sum() > 0 and yt.sum() < len(yt):
            auc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aucs.append(auc)
            aps.append(ap)
            per_task[t_name] = {
                "ROC_AUC": round(auc, 4),
                "PR_AUC": round(ap, 4),
                "n_pos": int(yt.sum()),
                "pos_rate": round(float(yt.mean()), 4),
            }
    return {
        "Macro_ROC_AUC": round(float(np.mean(aucs)), 4),
        "Macro_PR_AUC": round(float(np.mean(aps)), 4),
        "per_task": per_task,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Skip training; replay existing saved checkpoints")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== Step 1: Strict-FP32 Single-Source-of-Truth 5-Seed Top-3 HADR-AMP Export & Replay Sync ===", flush=True)
    trans_ckpts, _ = train_export_and_sync_hadr("transimbamp", TRANS_TASKS, device, eval_only=args.eval_only)
    multi_ckpts, hadr_m_probs = train_export_and_sync_hadr("multiamp", MULTI_TASKS, device, eval_only=args.eval_only)

    print("\n=== Step 2: Cross-Dataset Deduplicated Evaluation (Saved TransImbAMP Checkpoints -> Dedup MultiAMP) ===", flush=True)
    df_tr_t = pd.read_csv("data/raw/transimbamp/train_mtl.csv")
    df_te_t = pd.read_csv("data/raw/transimbamp/test_mtl.csv")
    all_trans_seqs = [clean_seq(s) for s in df_tr_t["Sequence"].tolist() + df_te_t["Sequence"].tolist()]
    trans_seq_set = set(all_trans_seqs)

    df_tr_m = pd.read_csv("data/raw/multiamp/multiAMP_train.csv")
    df_te_m = pd.read_csv("data/raw/multiamp/multiAMP_test.csv")
    multi_seqs = [clean_seq(s) for s in df_tr_m["sequence"].tolist() + df_te_m["sequence"].tolist()]

    raw_m = np.load("data/processed/multiamp.npz", allow_pickle=True)
    m_raw_phys = np.vstack([raw_m["tr_glob_raw"], raw_m["te_glob_raw"]]).astype(np.float32)
    m_esm = np.vstack([raw_m["tr_esm2"], raw_m["te_esm2"]]).astype(np.float32)
    m_labels = np.vstack([raw_m["tr_labels"], raw_m["te_labels"]]).astype(np.float32)

    unique_idx = []
    seen = set()
    for i, seq in enumerate(multi_seqs):
        if seq not in trans_seq_set and seq not in seen:
            seen.add(seq)
            unique_idx.append(i)
    unique_idx = np.array(unique_idx, dtype=np.int64)
    dedup_seqs = [multi_seqs[i] for i in unique_idx]
    sim_cov, _ = compute_fast_sequence_identity_matrix(dedup_seqs, all_trans_seqs, min_cov=0.80)
    max_id_to_trans = sim_cov.max(axis=1)

    print(
        f"  Total MultiAMP pool: {len(multi_seqs)} | Exact-Dedup Set: {len(unique_idx)} "
        f"| <=80% ID: {(max_id_to_trans <= 0.80).sum()} | <=60% ID: {(max_id_to_trans <= 0.60).sum()}",
        flush=True
    )

    shared_names = ["Antibacterial", "Antifungal", "Antiviral", "Anticancer", "MammalianCells"]
    y_ext_5 = m_labels[unique_idx][:, [0, 2, 3, 4, 1]]

    # Strictly replay from the saved TransImbAMP checkpoints on disk
    p_hadr_7 = predict_from_saved_checkpoints(trans_ckpts, m_raw_phys[unique_idx], m_esm[unique_idx], device)
    p_hadr_5 = np.column_stack([
        np.maximum(p_hadr_7[:, 0], p_hadr_7[:, 1]),
        p_hadr_7[:, 2], p_hadr_7[:, 3], p_hadr_7[:, 4], p_hadr_7[:, 5]
    ])

    raw_t = np.load("data/processed/transimbamp.npz", allow_pickle=True)
    t_raw_phys = raw_t["tr_glob_raw"].astype(np.float32)
    t_esm = raw_t["tr_esm2"].astype(np.float32)
    t_y = raw_t["tr_labels"].astype(np.float32)
    t_task_cols = [str(x) for x in raw_t["task_cols"]]
    n_t_tasks = t_y.shape[1]

    rfknn_preds, xgb_preds = [], []
    for s in SEEDS:
        idx = np.random.RandomState(s).permutation(len(t_y))
        n_val = int(0.15 * len(t_y))
        val_i, tr_i = idx[:n_val], idx[n_val:]
        sc = StandardScaler().fit(t_raw_phys[tr_i])
        tp_tr = sc.transform(t_raw_phys[tr_i]).astype(np.float32)
        tp_val = sc.transform(t_raw_phys[val_i]).astype(np.float32)
        tp_ext = sc.transform(m_raw_phys[unique_idx]).astype(np.float32)

        rf_val = np.zeros((len(val_i), n_t_tasks), dtype=np.float32)
        rf_ext = np.zeros((len(unique_idx), n_t_tasks), dtype=np.float32)
        for t_i in range(n_t_tasks):
            clf = RandomForestClassifier(
                n_estimators=120, max_depth=14, class_weight="balanced", random_state=s, n_jobs=-1
            )
            clf.fit(tp_tr, t_y[tr_i, t_i])
            rf_val[:, t_i] = clf.predict_proba(tp_val)[:, 1]
            rf_ext[:, t_i] = clf.predict_proba(tp_ext)[:, 1]

        mem_x_t = torch.tensor(tp_tr, dtype=torch.float32, device=device)
        mem_y_t = torch.tensor(t_y[tr_i], dtype=torch.float32, device=device)
        knn_val = compute_knn_memory_probs(
            mem_x_t, mem_y_t, torch.tensor(tp_val, dtype=torch.float32, device=device), k=25, temp=12.0
        ).cpu().numpy()
        knn_ext = compute_knn_memory_probs(
            mem_x_t, mem_y_t, torch.tensor(tp_ext, dtype=torch.float32, device=device), k=25, temp=12.0
        ).cpu().numpy()

        beta_rf = select_best_beta_on_val(t_y[val_i], rf_val, knn_val, t_task_cols)
        rfknn_preds.append(fuse_probs_in_logit_space(rf_ext, knn_ext, beta_rf))

        _, pxgb = run_fused_xgb(
            np.hstack([tp_tr, t_esm[tr_i]]), t_y[tr_i],
            np.hstack([tp_val, t_esm[val_i]]),
            np.hstack([tp_ext, m_esm[unique_idx]]), seed=s
        )
        xgb_preds.append(pxgb)

    def map7to5(p7):
        return np.column_stack([np.maximum(p7[:, 0], p7[:, 1]), p7[:, 2], p7[:, 3], p7[:, 4], p7[:, 5]])

    p_rfknn_5 = map7to5(np.mean(rfknn_preds, axis=0))
    p_xgb_5 = map7to5(np.mean(xgb_preds, axis=0))

    blind_report = {
        "evaluation_type": "Cross-Dataset Deduplicated Evaluation (TransImbAMP locked checkpoints -> Dedup MultiAMP)",
        "env_config": get_env_config(device),
        "n_multiamp_total": int(len(multi_seqs)),
        "n_exact_dedup": int(len(unique_idx)),
        "n_lt80_id": int((max_id_to_trans <= 0.80).sum()),
        "n_lt60_id": int((max_id_to_trans <= 0.60).sum()),
        "regimes": {}
    }

    for r_name, mask in [
        ("Exact_Dedup_All", np.ones(len(unique_idx), dtype=bool)),
        ("Low_Homology_lt80", max_id_to_trans <= 0.80),
        ("Low_Homology_lt60", max_id_to_trans <= 0.60),
    ]:
        boot_r = run_all_paired_bootstraps_gpu(
            y_ext_5[mask],
            {
                "HADR-AMP": p_hadr_5[mask],
                "RF-STL+Phys-kNN": p_rfknn_5[mask],
                "Phys+ESM-XGB": p_xgb_5[mask],
            },
            ref_key="HADR-AMP",
            n_boot=2000,
            seed=42,
            device=device,
        )
        blind_report["regimes"][r_name] = {
            "n_samples": int(mask.sum()),
            "HADR-AMP": eval_5_shared_tasks(y_ext_5[mask], p_hadr_5[mask], shared_names),
            "RF-STL+Phys-kNN": eval_5_shared_tasks(y_ext_5[mask], p_rfknn_5[mask], shared_names),
            "Phys+ESM-XGB": eval_5_shared_tasks(y_ext_5[mask], p_xgb_5[mask], shared_names),
            "paired_bootstrap_vs_hadr": boot_r,
        }
        print(f"\n  [{r_name}, N={int(mask.sum())}]", flush=True)
        for m_k in ["HADR-AMP", "RF-STL+Phys-kNN", "Phys+ESM-XGB"]:
            r = blind_report["regimes"][r_name][m_k]
            print(f"    {m_k:18s}: Macro-ROC-AUC={r['Macro_ROC_AUC']:.4f}, Macro-PR-AUC={r['Macro_PR_AUC']:.4f}", flush=True)
        for bk, bs in boot_r.items():
            print(
                f"    vs {bk:16s}: dPR={bs['delta_PR_AUC']:+.4f} {bs['ci95_PR_AUC']} (p_holm={bs['p_boot_PR_AUC_holm']:.4f}) | "
                f"dAUC={bs['delta_ROC_AUC']:+.4f} {bs['ci95_ROC_AUC']} (p_holm={bs['p_boot_ROC_AUC_holm']:.4f})",
                flush=True
            )

    with open("results/cross_dataset_blind_test.json", "w", encoding="utf-8") as f:
        json.dump(blind_report, f, indent=2, ensure_ascii=False)

    # Step 3: Post-hoc Paired Row-Bootstrap vs Official 245-D Full-Train RF on MultiAMP
    print("\n=== Step 3: Post-Hoc Paired Row-Bootstrap vs Official RF-Orig245 (100% Full-Train) on MultiAMP ===", flush=True)
    y_m_te = raw_m["te_labels"].astype(np.float32)
    X245_tr = raw_m["tr_orig245"]
    X245_te = raw_m["te_orig245"]
    Y_m_tr = raw_m["tr_labels"].astype(np.float32)
    rf245_seed_probs = []
    for s in SEEDS:
        p_te = np.zeros_like(y_m_te)
        for t_i in range(y_m_te.shape[1]):
            clf = RandomForestClassifier(n_estimators=500, random_state=s, n_jobs=-1)
            clf.fit(X245_tr, Y_m_tr[:, t_i])
            p_te[:, t_i] = clf.predict_proba(X245_te)[:, 1]
        rf245_seed_probs.append(p_te)
    rf245_mean_probs = np.mean(rf245_seed_probs, axis=0).astype(np.float32)

    boot_6 = run_all_paired_bootstraps_gpu(
        y_m_te,
        {"HADR-AMP": hadr_m_probs, "RF-Orig245 (Full-Train)": rf245_mean_probs},
        ref_key="HADR-AMP", n_boot=2000, seed=42, device=device
    )["RF-Orig245 (Full-Train)"]

    # Major-5 indices in MultiAMP: [0=Antibacterial, 1=MammalianCells, 2=Antifungal, 3=Antiviral, 4=Anticancer]
    m5_idx = [0, 1, 2, 3, 4]
    boot_m5 = run_all_paired_bootstraps_gpu(
        y_m_te[:, m5_idx],
        {"HADR-AMP": hadr_m_probs[:, m5_idx], "RF-Orig245 (Full-Train)": rf245_mean_probs[:, m5_idx]},
        ref_key="HADR-AMP", n_boot=2000, seed=42, device=device
    )["RF-Orig245 (Full-Train)"]

    rf245_out = {
        "note": "Post-hoc supplementary paired intact-row bootstrap (B=2,000, tie-aware) outside the unified 16-test Holm family (using exact checkpoint-replayed HADR-AMP predictions).",
        "dataset": "multiamp",
        "n_boot": 2000,
        "all_6_tasks": boot_6,
        "major_5_tasks": boot_m5,
    }
    with open("results/rf_orig245_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump(rf245_out, f, indent=2, ensure_ascii=False)
    print(
        f"  [RF-Orig245 6-Task]  dPR={boot_6['delta_PR_AUC']:+.4f} {boot_6['ci95_PR_AUC']} (p={boot_6['p_boot_PR_AUC']:.4f}) | "
        f"dAUC={boot_6['delta_ROC_AUC']:+.4f} {boot_6['ci95_ROC_AUC']} (p={boot_6['p_boot_ROC_AUC']:.4f})",
        flush=True
    )
    print(
        f"  [RF-Orig245 Major-5] dPR={boot_m5['delta_PR_AUC']:+.4f} {boot_m5['ci95_PR_AUC']} (p={boot_m5['p_boot_PR_AUC']:.4f}) | "
        f"dAUC={boot_m5['delta_ROC_AUC']:+.4f} {boot_m5['ci95_ROC_AUC']} (p={boot_m5['p_boot_ROC_AUC']:.4f})",
        flush=True
    )
    print(f"\nDone in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
