import os
import sys
import gc
import time
import json
import random
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import ClassifierChain
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import (
    HADR_AMP,
    PLM_Phys_CrossAttn_Baseline,
    PhysMTP_AMP,
    ESM2_MTL_Baseline,
    MLP_Phys_MTL_Baseline,
    MultiAMP_CNN_Baseline,
    BiLSTM_MTL_Baseline,
    Transformer_MTL_Baseline,
    compute_knn_memory_probs
)
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from src.evaluate import find_optimal_thresholds, compute_multitask_metrics
from src.features import encode_sequence_and_biophysics, AA_LIST

os.makedirs("results", exist_ok=True)

# Enforce strict IEEE-754 FP32 precision (disable TF32) for bit-exact cross-script checkpoint replay
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_pos_weights(y_train: np.ndarray) -> torch.Tensor:
    pos = y_train.sum(axis=0)
    neg = len(y_train) - pos
    ratio = np.sqrt(np.clip(neg / np.maximum(pos, 1.0), 1.0, 16.0))
    return torch.tensor(ratio, dtype=torch.float32)


def compute_co_mat(labels_np: np.ndarray) -> np.ndarray:
    """Computes directed conditional label co-occurrence matrix P(T_j=1 | T_i=1) strictly from fold training labels."""
    num_tasks = labels_np.shape[1]
    co_mat = np.zeros((num_tasks, num_tasks), dtype=np.float32)
    for i in range(num_tasks):
        denom = float(labels_np[:, i].sum()) + 1e-6
        for j in range(num_tasks):
            co_mat[i, j] = float((labels_np[:, i] * labels_np[:, j]).sum()) / denom
    return co_mat


class GPUDataCache:
    """Keeps dataset tensors resident in GPU VRAM and provides strictly in-fold StandardScaler & co_mat."""
    def __init__(self, data: dict, device: torch.device):
        self.device = device
        self.tr_tokens = torch.tensor(data["tr_tokens"], dtype=torch.long, device=device)
        self.tr_res_phys = torch.tensor(data["tr_res_phys"], dtype=torch.float32, device=device)
        self.tr_glob_phys = torch.tensor(data["tr_glob_phys"], dtype=torch.float32, device=device)
        self.tr_glob_raw = (
            data["tr_glob_raw"].astype(np.float32)
            if "tr_glob_raw" in data
            else data["tr_glob_phys"].astype(np.float32)
        )
        self.tr_labels_gpu = torch.tensor(data["tr_labels"], dtype=torch.float32, device=device)
        self.tr_labels_cpu = data["tr_labels"]

        self.te_tokens = torch.tensor(data["te_tokens"], dtype=torch.long, device=device)
        self.te_res_phys = torch.tensor(data["te_res_phys"], dtype=torch.float32, device=device)
        self.te_glob_phys = torch.tensor(data["te_glob_phys"], dtype=torch.float32, device=device)
        self.te_glob_raw = (
            data["te_glob_raw"].astype(np.float32)
            if "te_glob_raw" in data
            else data["te_glob_phys"].astype(np.float32)
        )
        self.te_labels_cpu = data["te_labels"]
        self.task_cols = [str(x) for x in data["task_cols"]]
        self.co_mat = torch.tensor(data["co_mat"], dtype=torch.float32, device=device)
        self._fold_scaler_cache = {}

        if "tr_esm2" in data and "te_esm2" in data:
            self.tr_esm2 = torch.tensor(data["tr_esm2"], dtype=torch.float32, device=device)
            self.te_esm2 = torch.tensor(data["te_esm2"], dtype=torch.float32, device=device)
        else:
            self.tr_esm2 = None
            self.te_esm2 = None

    def get_fold_phys_and_comat(self, train_idx_np: np.ndarray):
        """Fits StandardScaler and conditional co-occurrence matrix strictly on train_idx_np (zero val/test leakage)."""
        idx_arr = np.asarray(train_idx_np, dtype=np.int64)
        key = (len(idx_arr), hashlib.md5(idx_arr.tobytes()).hexdigest())
        if key not in self._fold_scaler_cache:
            sc = StandardScaler()
            sc.fit(self.tr_glob_raw[idx_arr])
            tr_scaled_np = sc.transform(self.tr_glob_raw).astype(np.float32)
            te_scaled_np = sc.transform(self.te_glob_raw).astype(np.float32)
            tr_scaled_gpu = torch.tensor(tr_scaled_np, dtype=torch.float32, device=self.device)
            te_scaled_gpu = torch.tensor(te_scaled_np, dtype=torch.float32, device=self.device)
            fold_co_gpu = torch.tensor(compute_co_mat(self.tr_labels_cpu[idx_arr]), dtype=torch.float32, device=self.device)
            self._fold_scaler_cache[key] = (tr_scaled_gpu, te_scaled_gpu, fold_co_gpu, sc)
        return self._fold_scaler_cache[key]


@torch.no_grad()
def fast_gpu_ap_approx(y_true_gpu: torch.Tensor, y_prob_gpu: torch.Tensor) -> float:
    """Vectorized GPU-native ranking AUPRC calculation for epoch-level checkpoint selection."""
    order = torch.argsort(y_prob_gpu, dim=0, descending=True)
    yt_sorted = torch.gather(y_true_gpu, dim=0, index=order)
    cum_tp = torch.cumsum(yt_sorted, dim=0)
    ranks = torch.arange(1, y_true_gpu.size(0) + 1, device=y_true_gpu.device, dtype=torch.float32).unsqueeze(1)
    prec = cum_tp / ranks
    n_pos = y_true_gpu.sum(dim=0).clamp(min=1.0)
    ap = (prec * yt_sorted).sum(dim=0) / n_pos
    return float(ap.mean().item())


def prepare_dl_job(tag: str, model_fn, loss_fn_builder, gpu_cache: GPUDataCache,
                   epochs: int = 28, batch_size: int = 192, lr: float = 1.5e-3,
                   seed: int = 42, train_idx_np=None, val_idx_np=None,
                   return_model: bool = False, top_k_avg: int = 3, zero_phys_slice=None,
                   return_top_k_states: bool = False):
    if train_idx_np is None or val_idx_np is None:
        n_total = len(gpu_cache.tr_labels_cpu)
        idx_np = np.random.RandomState(seed).permutation(n_total)
        n_val = int(0.15 * n_total)
        val_idx_np, train_idx_np = idx_np[:n_val], idx_np[n_val:]

    return {
        "tag": tag,
        "model_fn": model_fn,
        "loss_fn_builder": loss_fn_builder,
        "gpu_cache": gpu_cache,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "train_idx_np": train_idx_np,
        "val_idx_np": val_idx_np,
        "return_model": return_model,
        "top_k_avg": top_k_avg,
        "zero_phys_slice": zero_phys_slice,
        "return_top_k_states": return_top_k_states
    }


def instantiate_job_on_main_thread(job: dict):
    set_seed(job["seed"])
    gpu_cache = job["gpu_cache"]
    device = gpu_cache.device
    model = job["model_fn"]().to(device)
    tr_idx_t = torch.tensor(job["train_idx_np"], dtype=torch.long, device=device)

    # Strictly fit StandardScaler and co_mat ONLY on this fold's training split (zero val/test leakage)
    tr_gp_fold, te_gp_fold, fold_co_gpu, fold_scaler = gpu_cache.get_fold_phys_and_comat(job["train_idx_np"])
    if job.get("zero_phys_slice") is not None:
        st, en = job["zero_phys_slice"]
        tr_gp_fold = tr_gp_fold.clone()
        te_gp_fold = te_gp_fold.clone()
        tr_gp_fold[:, st:en] = 0.0
        te_gp_fold[:, st:en] = 0.0
    job["tr_glob_phys"] = tr_gp_fold
    job["te_glob_phys"] = te_gp_fold
    job["fold_scaler"] = fold_scaler

    # Strictly attach ONLY current fold's training split to HADR_AMP support memory bank & static GCN prior
    if isinstance(model, HADR_AMP):
        model.build_support_memory(
            tr_gp_fold[tr_idx_t],
            gpu_cache.tr_esm2[tr_idx_t],
            gpu_cache.tr_labels_gpu[tr_idx_t]
        )
        if model.static_gcn is not None:
            adj = fold_co_gpu.clone().float()
            adj.fill_diagonal_(0.0)
            adj = adj / adj.sum(dim=0, keepdim=True).clamp(min=1e-6)
            model.static_gcn.prior_adj.copy_(adj)
    elif isinstance(model, PhysMTP_AMP):
        prior_t = gpu_cache.tr_labels_gpu[tr_idx_t].float().mean(dim=0, keepdim=True)
        model.register_buffer("task_prior", prior_t)
        if getattr(model, "use_proto_memory", False) and getattr(model, "use_phys_stream", False):
            model.register_buffer("mem_x_norm", F.normalize(torch.asinh(tr_gp_fold[tr_idx_t].float()), dim=-1))
            model.register_buffer("mem_y", gpu_cache.tr_labels_gpu[tr_idx_t].float())
            model.has_memory = True

    pos_w = get_pos_weights(gpu_cache.tr_labels_cpu[job["train_idx_np"]]).to(device)
    criterion = job["loss_fn_builder"](pos_w).to(device)
    job["model"] = model
    job["criterion"] = criterion
    job["n_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)


def execute_dl_job_on_stream(job: dict, stream: torch.cuda.Stream = None):
    gpu_cache = job["gpu_cache"]
    device = gpu_cache.device
    if stream is not None and device.type == "cuda":
        with torch.cuda.stream(stream):
            return _train_loop(job)
    else:
        return _train_loop(job)


def _train_loop(job: dict):
    gpu_cache = job["gpu_cache"]
    device = gpu_cache.device
    model = job["model"]
    criterion = job["criterion"]
    epochs = job["epochs"]
    batch_size = job["batch_size"]
    lr = job["lr"]
    seed = job["seed"]
    train_idx_np = job["train_idx_np"]
    val_idx_np = job["val_idx_np"]
    top_k_avg = job.get("top_k_avg", 3)

    is_hadr = isinstance(model, HADR_AMP)
    is_esm_or_dual = isinstance(model, (ESM2_MTL_Baseline, PLM_Phys_CrossAttn_Baseline))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    train_idx = torch.tensor(train_idx_np, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_idx_np, dtype=torch.long, device=device)

    tr_gp_all = job["tr_glob_phys"]
    te_gp_all = job["te_glob_phys"]

    X_tok_tr = gpu_cache.tr_tokens[train_idx]
    X_rp_tr = gpu_cache.tr_res_phys[train_idx]
    X_gp_tr = tr_gp_all[train_idx]
    X_esm_tr = gpu_cache.tr_esm2[train_idx] if gpu_cache.tr_esm2 is not None else None
    Y_tr = gpu_cache.tr_labels_gpu[train_idx]

    X_tok_val = gpu_cache.tr_tokens[val_idx]
    X_rp_val = gpu_cache.tr_res_phys[val_idx]
    X_gp_val = tr_gp_all[val_idx]
    X_esm_val = gpu_cache.tr_esm2[val_idx] if gpu_cache.tr_esm2 is not None else None
    Y_val_gpu = gpu_cache.tr_labels_gpu[val_idx]
    Y_val_cpu = gpu_cache.tr_labels_cpu[val_idx_np]

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=lr, weight_decay=2e-4 if is_hadr else 3e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    n_train = len(train_idx_np)
    best_val_ap = -1.0
    best_state = None
    top_snaps = []
    history = {"train_loss": [], "val_ap": []}

    for ep in range(epochs):
        model.train()
        criterion.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        ep_loss_gpu = torch.zeros(1, device=device)

        for start in range(0, n_train, batch_size):
            b_idx = perm[start:start + batch_size]
            b_tok = X_tok_tr[b_idx]
            b_rp = X_rp_tr[b_idx]
            b_gp = X_gp_tr[b_idx]
            b_y = Y_tr[b_idx]

            optimizer.zero_grad(set_to_none=True)
            if is_hadr:
                b_esm = X_esm_tr[b_idx]
                fl, pl = model(b_tok, b_rp, b_gp, esm_emb=b_esm, query_indices=b_idx)
                loss = criterion(fl.float(), b_y)
                if model.retrieval_mode != "none":
                    loss_p = criterion(pl.float(), b_y)
                    loss = 0.70 * loss + 0.30 * loss_p
            elif is_esm_or_dual:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b_esm = X_esm_tr[b_idx]
                    logits = model(b_tok, b_rp, b_gp, esm_emb=b_esm)
                    loss = criterion(logits.float(), b_y)
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(b_tok, b_rp, b_gp)
                    loss = criterion(logits.float(), b_y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss_gpu += loss.detach() * b_tok.size(0)

        scheduler.step()

        if ep >= 7 or (ep + 1) % 2 == 0:
            model.eval()
            with torch.no_grad():
                if is_hadr:
                    val_logits, _ = model(X_tok_val, X_rp_val, X_gp_val, esm_emb=X_esm_val)
                    val_logits = val_logits.float()
                elif is_esm_or_dual:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        val_logits = model(X_tok_val, X_rp_val, X_gp_val, esm_emb=X_esm_val).float()
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        val_logits = model(X_tok_val, X_rp_val, X_gp_val).float()
                val_probs_gpu = torch.sigmoid(val_logits)
                val_ap = fast_gpu_ap_approx(Y_val_gpu, val_probs_gpu)

            history["train_loss"].append(float((ep_loss_gpu / n_train).item()))
            history["val_ap"].append(val_ap)

            if val_ap > best_val_ap:
                best_val_ap = val_ap
                if job["return_model"]:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if ep >= 7 and (len(top_snaps) < top_k_avg or val_ap > top_snaps[-1][0]):
                with torch.no_grad():
                    if is_hadr:
                        te_l, _ = model(gpu_cache.te_tokens, gpu_cache.te_res_phys, te_gp_all, esm_emb=gpu_cache.te_esm2)
                        te_l = te_l.float()
                    elif is_esm_or_dual:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            te_l = model(gpu_cache.te_tokens, gpu_cache.te_res_phys, te_gp_all, esm_emb=gpu_cache.te_esm2).float()
                    else:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            te_l = model(gpu_cache.te_tokens, gpu_cache.te_res_phys, te_gp_all).float()
                    te_p = torch.sigmoid(te_l).cpu().numpy()
                vp_np = val_probs_gpu.cpu().numpy()
                snap_sd = (
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if job.get("return_top_k_states", False)
                    else None
                )
                top_snaps.append((val_ap, vp_np, te_p, snap_sd))
                top_snaps.sort(key=lambda x: x[0], reverse=True)
                if len(top_snaps) > top_k_avg:
                    top_snaps.pop()

    val_probs = np.mean([x[1] for x in top_snaps], axis=0)
    te_probs = np.mean([x[2] for x in top_snaps], axis=0)
    top_k_states = [x[3] for x in top_snaps] if job.get("return_top_k_states", False) else None

    opt_th = find_optimal_thresholds(Y_val_cpu, val_probs)
    test_metrics = compute_multitask_metrics(gpu_cache.te_labels_cpu, te_probs, gpu_cache.task_cols, thresholds=opt_th)
    val_final_metrics = compute_multitask_metrics(Y_val_cpu, val_probs, gpu_cache.task_cols, thresholds=opt_th)

    if job["return_model"] and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        ret_model = model
    else:
        ret_model = None
        job["model"] = None
        job["criterion"] = None
        job["tr_glob_phys"] = None
        job["te_glob_phys"] = None
        del model, criterion, optimizer, best_state

    return {
        "tag": job["tag"],
        "n_params": job["n_params"],
        "test_metrics": test_metrics,
        "val_metrics": val_final_metrics,
        "val_probs": val_probs,
        "te_probs": te_probs,
        "opt_th": opt_th,
        "history": history,
        "model": ret_model,
        "top_k_states": top_k_states,
        "train_idx_np": train_idx_np,
        "val_idx_np": val_idx_np,
        "fold_scaler": job.get("fold_scaler")
    }


def run_parallel_gpu_jobs(jobs: list, device: torch.device, max_workers: int = 4) -> dict:
    max_workers = 4 if max_workers == 2 else max_workers
    results = {}
    if device.type == "cuda":
        fixed_streams = [torch.cuda.Stream(device=device) for _ in range(max_workers)]
        for start in range(0, len(jobs), max_workers):
            chunk = jobs[start:start + max_workers]
            for j in chunk:
                instantiate_job_on_main_thread(j)
            with ThreadPoolExecutor(max_workers=len(chunk)) as ex:
                futs = [ex.submit(execute_dl_job_on_stream, chunk[i], fixed_streams[i]) for i in range(len(chunk))]
                for f in futs:
                    res = f.result()
                    results[res["tag"]] = res
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            if (start // max_workers + 1) % 5 == 0 or (start + max_workers) >= len(jobs):
                print(f"    [GPU Progress {min(start+max_workers, len(jobs))}/{len(jobs)}] Dedicated VRAM: {torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)
        return results
    else:
        for j in jobs:
            instantiate_job_on_main_thread(j)
            res = execute_dl_job_on_stream(j, None)
            results[res["tag"]] = res
        return results


@torch.no_grad()
def run_all_paired_bootstraps_gpu(
    y_true_np: np.ndarray,
    mean_probs_map: dict,
    ref_key: str,
    exclude_keys: tuple = (),
    n_boot: int = 2000,
    seed: int = 42,
    device: torch.device = None
) -> dict:
    """
    GPU-vectorized sample-level paired bootstrap test (B=2,000 iterations):
    Resamples intact peptide rows (preserving multi-label correlations within each peptide)
    and evaluates exact ranking ROC-AUC (Mann-Whitney U) and PR-AUC (Average Precision)
    for all methods simultaneously on the RTX 5070 GPU (~0.4s total vs ~400s on 1-core CPU).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    method_names = [m for m in mean_probs_map.keys() if m not in exclude_keys]
    M = len(method_names)
    N, T = y_true_np.shape

    y_gpu = torch.tensor(y_true_np, dtype=torch.float32, device=device)  # (N, T)
    p_stack = torch.stack([
        torch.tensor(mean_probs_map[m], dtype=torch.float32, device=device)
        for m in method_names
    ], dim=0)  # (M, N, T)

    def eval_batch_metrics(yt_b: torch.Tensor, yp_b: torch.Tensor):
        # Exact tie-aware GPU-vectorized ROC-AUC (average rank / midrank for ties)
        # and Average Precision (tie-grouped precision at group end), matching sklearn to <1e-7.
        # yt_b: (K, N, T), yp_b: (K, M, N, T)
        K_b = yt_b.size(0)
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

        n_pos = yt_exp.sum(dim=2).clamp(min=1.0)  # (K, M, T)
        n_neg = (float(N) - yt_exp.sum(dim=2)).clamp(min=1.0)

        ap_per_task = (prec_group * yt_sorted).sum(dim=2) / n_pos  # (K, M, T)
        asc_midrank = float(N) - 0.5 * (group_start_idx.float() + group_end_idx.float())
        auc_per_task = ((asc_midrank * yt_sorted).sum(dim=2) - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)

        valid_task = ((yt_b.sum(dim=1) > 0) & (yt_b.sum(dim=1) < N)).float().unsqueeze(1)  # (K, 1, T)
        n_valid = valid_task.sum(dim=-1).clamp(min=1.0)  # (K, 1)

        macro_ap = (ap_per_task * valid_task).sum(dim=-1) / n_valid   # (K, M)
        macro_auc = (auc_per_task * valid_task).sum(dim=-1) / n_valid # (K, M)
        return macro_auc, macro_ap

    # Observed test set scores
    obs_auc, obs_ap = eval_batch_metrics(y_gpu.unsqueeze(0), p_stack.unsqueeze(0))
    obs_auc = obs_auc.squeeze(0).cpu().numpy()  # (M,)
    obs_ap = obs_ap.squeeze(0).cpu().numpy()    # (M,)

    # 2,000 bootstrap resamples in GPU chunks of 50
    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, N, size=(n_boot, N))
    boot_aucs = np.zeros((n_boot, M), dtype=np.float64)
    boot_aps = np.zeros((n_boot, M), dtype=np.float64)

    chunk = 50
    for st in range(0, n_boot, chunk):
        en = min(st + chunk, n_boot)
        idx_t = torch.tensor(boot_indices[st:en], dtype=torch.long, device=device)  # (K, N)
        yt_c = y_gpu[idx_t]  # (K, N, T)
        yp_c = p_stack[:, idx_t, :].permute(1, 0, 2, 3)  # (K, M, N, T)
        b_auc, b_ap = eval_batch_metrics(yt_c, yp_c)
        boot_aucs[st:en] = b_auc.cpu().numpy()
        boot_aps[st:en] = b_ap.cpu().numpy()

    ref_idx = method_names.index(ref_key)
    stats_out = {}
    for m_i, m_name in enumerate(method_names):
        if m_name == ref_key:
            continue
        obs_diff_ap = float(obs_ap[ref_idx] - obs_ap[m_i])
        obs_diff_auc = float(obs_auc[ref_idx] - obs_auc[m_i])
        diff_aps = boot_aps[:, ref_idx] - boot_aps[:, m_i]
        diff_aucs = boot_aucs[:, ref_idx] - boot_aucs[:, m_i]

        ci_ap = [float(np.percentile(diff_aps, 2.5)), float(np.percentile(diff_aps, 97.5))]
        ci_auc = [float(np.percentile(diff_aucs, 2.5)), float(np.percentile(diff_aucs, 97.5))]
        p_ap = max(float(2.0 * min((diff_aps <= 0).mean(), (diff_aps >= 0).mean())), 1.0 / n_boot)
        p_auc = max(float(2.0 * min((diff_aucs <= 0).mean(), (diff_aucs >= 0).mean())), 1.0 / n_boot)

        stats_out[m_name] = {
            "delta_PR_AUC": round(obs_diff_ap, 4),
            "ci95_PR_AUC": [round(ci_ap[0], 4), round(ci_ap[1], 4)],
            "p_boot_PR_AUC": p_ap,
            "delta_ROC_AUC": round(obs_diff_auc, 4),
            "ci95_ROC_AUC": [round(ci_auc[0], 4), round(ci_auc[1], 4)],
            "p_boot_ROC_AUC": p_auc
        }

    apply_holm_bonferroni(stats_out, "p_boot_PR_AUC")
    apply_holm_bonferroni(stats_out, "p_boot_ROC_AUC")
    return stats_out


def apply_holm_bonferroni(stats_dict: dict, p_key: str) -> None:
    """Applies Holm-Bonferroni step-down multiple comparison adjustment in place."""
    items = [(m, d[p_key]) for m, d in stats_dict.items()]
    items.sort(key=lambda x: x[1])
    M = len(items)
    running_max = 0.0
    for rank, (m, p_raw) in enumerate(items):
        p_adj = min(1.0, p_raw * (M - rank))
        running_max = max(running_max, p_adj)
        stats_dict[m][p_key + "_holm"] = round(running_max, 6)


def fuse_probs_in_logit_space(p_base: np.ndarray, p_knn: np.ndarray, beta: float) -> np.ndarray:
    p1 = np.clip(p_base, 1e-4, 1.0 - 1e-4)
    p2 = np.clip(p_knn, 1e-4, 1.0 - 1e-4)
    l1 = np.log(p1 / (1.0 - p1))
    l2 = np.log(p2 / (1.0 - p2))
    l_fused = (1.0 - beta) * l1 + beta * l2
    return 1.0 / (1.0 + np.exp(-l_fused))


def select_best_beta_on_val(y_val: np.ndarray, val_p_base: np.ndarray, val_p_knn: np.ndarray, task_cols: list) -> float:
    best_ap = -1.0
    best_b = 0.16
    for b in np.linspace(0.0, 0.40, 21):
        pf = fuse_probs_in_logit_space(val_p_base, val_p_knn, float(b))
        ap = compute_multitask_metrics(y_val, pf, task_cols)["Macro_PR_AUC"]
        if ap > best_ap:
            best_ap = ap
            best_b = float(b)
    return best_b


def run_5fold_cv_hadr(gpu_cache: GPUDataCache, epochs: int = 28, batch_size: int = 192):
    """
    Runs STRICTLY NESTED 5-Fold Cross-Validation on Training Set for HADR-AMP (Full):
    - Outer 5-fold split (80% outer-train / 20% untouched outer-test).
    - Inside each outer-train (80%), holds out an inner 15% validation split strictly for
      Top-3 checkpoint selection and classification threshold optimization; StandardScaler,
      co-occurrence prior, and support memory are fit strictly on the inner 85% training subset.
    - Outer-test fold probabilities and thresholded decisions are evaluated with zero outer-fold leakage.
    """
    device = gpu_cache.device
    task_cols = gpu_cache.task_cols
    num_tasks = len(task_cols)
    phys_dim = gpu_cache.tr_glob_phys.size(1)
    esm_dim = gpu_cache.tr_esm2.size(1)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(kf.split(gpu_cache.tr_labels_cpu))
    jobs = []
    outer_meta = {}
    for fold, (outer_tr_idx, outer_te_idx) in enumerate(splits):
        perm = np.random.RandomState(42 + fold).permutation(len(outer_tr_idx))
        n_inner_val = max(1, int(0.15 * len(outer_tr_idx)))
        inner_val_idx = outer_tr_idx[perm[:n_inner_val]]
        inner_tr_idx = outer_tr_idx[perm[n_inner_val:]]
        outer_meta[fold] = (inner_tr_idx, inner_val_idx, outer_te_idx)
        job = prepare_dl_job(
            tag=f"fold_{fold}",
            model_fn=lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=esm_dim),
            loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw),
            gpu_cache=gpu_cache, epochs=epochs, batch_size=batch_size, lr=1.5e-3,
            seed=42 + fold, train_idx_np=inner_tr_idx, val_idx_np=inner_val_idx,
            top_k_avg=3, return_top_k_states=True
        )
        jobs.append(job)

    res_map = run_parallel_gpu_jobs(jobs, device, max_workers=2)
    oof_probs = np.zeros_like(gpu_cache.tr_labels_cpu, dtype=np.float32)
    oof_preds = np.zeros_like(gpu_cache.tr_labels_cpu, dtype=np.int32)
    fold_metrics = []
    fold_thresholds = []

    for fold in range(5):
        inner_tr_idx, inner_val_idx, outer_te_idx = outer_meta[fold]
        r = res_map[f"fold_{fold}"]
        fold_scaler = r["fold_scaler"]
        opt_th = np.asarray(r["opt_th"], dtype=np.float32)
        fold_thresholds.append(opt_th.tolist())

        outer_te_t = torch.tensor(outer_te_idx, dtype=torch.long, device=device)
        outer_gp = torch.tensor(
            fold_scaler.transform(gpu_cache.tr_glob_raw[outer_te_idx]).astype(np.float32),
            dtype=torch.float32, device=device
        )
        outer_tok = gpu_cache.tr_tokens[outer_te_t]
        outer_rp = gpu_cache.tr_res_phys[outer_te_t]
        outer_esm = gpu_cache.tr_esm2[outer_te_t]

        snap_probs = []
        for sd in r["top_k_states"]:
            m = HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=esm_dim).to(device)
            # Register buffers matching checkpoint shapes before loading state_dict
            inner_tr_t = torch.tensor(inner_tr_idx, dtype=torch.long, device=device)
            inner_gp = torch.tensor(
                fold_scaler.transform(gpu_cache.tr_glob_raw[inner_tr_idx]).astype(np.float32),
                dtype=torch.float32, device=device
            )
            m.build_support_memory(inner_gp, gpu_cache.tr_esm2[inner_tr_t], gpu_cache.tr_labels_gpu[inner_tr_t])
            m.load_state_dict({k: v.to(device) for k, v in sd.items()})
            m.eval()
            with torch.no_grad():
                logits, _ = m(outer_tok, outer_rp, outer_gp, esm_emb=outer_esm)
                snap_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            del m

        fold_outer_probs = np.mean(snap_probs, axis=0).astype(np.float32)
        oof_probs[outer_te_idx] = fold_outer_probs
        oof_preds[outer_te_idx] = (fold_outer_probs >= opt_th[None, :]).astype(np.int32)

        y_outer = gpu_cache.tr_labels_cpu[outer_te_idx]
        fm = compute_multitask_metrics(y_outer, fold_outer_probs, task_cols, thresholds=opt_th)
        fold_metrics.append(fm)
        print(
            f"  [Nested 5-Fold CV HADR-AMP] Outer Fold {fold+1}: "
            f"Macro-AUC={fm['Macro_ROC_AUC']:.4f}, Macro-AUPRC={fm['Macro_PR_AUC']:.4f}, "
            f"Macro-F1={fm['Macro_F1']:.4f}, Macro-MCC={fm['Macro_MCC']:.4f}",
            flush=True
        )

    # Aggregate strictly out-of-fold metrics consistently using each fold's own inner-locked
    # binary decisions (oof_preds) for ALL global and per-task classification metrics.
    y_all = gpu_cache.tr_labels_cpu
    oof_overall = compute_multitask_metrics(
        y_all, oof_probs, task_cols, y_pred_override=oof_preds
    )
    oof_overall["nested_protocol"] = "outer_5fold_inner_85_15_zero_outer_leakage_all_metrics_per_fold_thresholds"

    fold_mean = {}
    fold_std = {}
    for k in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC", "Micro_ROC_AUC", "Micro_PR_AUC", "Hamming_Loss", "LRAP"]:
        vals = [fm[k] for fm in fold_metrics]
        fold_mean[k] = float(np.mean(vals))
        fold_std[k] = float(np.std(vals, ddof=1))

    return {
        "protocol": "strictly_nested_5fold_cv",
        "folds": fold_metrics,
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "oof_overall": oof_overall,
        "fold_inner_thresholds": fold_thresholds,
    }


def run_classical_and_knn_baselines(data: dict, gpu_cache: GPUDataCache, seed: int = 42, include_boosted_trees: bool = True):
    """
    Evaluates Phys-kNN, ESM2-kNN, RF-STL, RF-STL + Phys-kNN, XGB-STL, and LGBM-CC
    under identical training/validation split with strictly in-fold StandardScaler fitting.
    """
    Y_all = data["tr_labels"]
    Y_te = data["te_labels"]
    task_cols = [str(x) for x in data["task_cols"]]
    num_tasks = len(task_cols)

    idx = np.random.RandomState(seed).permutation(len(Y_all))
    n_val = int(0.15 * len(Y_all))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    # Fit StandardScaler strictly on current fold's training indices (zero validation leakage)
    tr_gp_fold, te_gp_fold, _, fold_sc = gpu_cache.get_fold_phys_and_comat(tr_idx)
    X_tr = fold_sc.transform(gpu_cache.tr_glob_raw[tr_idx]).astype(np.float32)
    X_val = fold_sc.transform(gpu_cache.tr_glob_raw[val_idx]).astype(np.float32)
    X_te = fold_sc.transform(gpu_cache.te_glob_raw).astype(np.float32)
    Y_tr, Y_val = Y_all[tr_idx], Y_all[val_idx]

    results = {}

    # 0a. Standalone Biophysical kNN (Phys-kNN)
    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=gpu_cache.device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=gpu_cache.device)
    mem_x = tr_gp_fold[tr_idx_t]
    mem_y = gpu_cache.tr_labels_gpu[tr_idx_t]
    knn_val_probs = compute_knn_memory_probs(mem_x, mem_y, tr_gp_fold[val_idx_t], k=25, temp=12.0).cpu().numpy()
    knn_te_probs = compute_knn_memory_probs(mem_x, mem_y, te_gp_fold, k=25, temp=12.0).cpu().numpy()
    th_knn = find_optimal_thresholds(Y_val, knn_val_probs)
    results["Phys-kNN"] = (compute_multitask_metrics(Y_te, knn_te_probs, task_cols, th_knn), knn_te_probs, knn_val_probs)

    # 0b. Standalone Evolutionary ESM-2 kNN (ESM2-kNN)
    mem_esm = gpu_cache.tr_esm2[tr_idx_t]
    eknn_val_probs = compute_knn_memory_probs(mem_esm, mem_y, gpu_cache.tr_esm2[val_idx_t], k=25, temp=24.0).cpu().numpy()
    eknn_te_probs = compute_knn_memory_probs(mem_esm, mem_y, gpu_cache.te_esm2, k=25, temp=24.0).cpu().numpy()
    th_eknn = find_optimal_thresholds(Y_val, eknn_val_probs)
    results["ESM2-kNN"] = (compute_multitask_metrics(Y_te, eknn_te_probs, task_cols, th_eknn), eknn_te_probs, eknn_val_probs)

    # 1. RF-STL (Full 288-D)
    rf_val_probs = np.zeros_like(Y_val)
    rf_te_probs = np.zeros_like(Y_te)
    for t in range(num_tasks):
        clf = RandomForestClassifier(n_estimators=120, max_depth=14, class_weight="balanced",
                                     random_state=seed, n_jobs=-1)
        clf.fit(X_tr, Y_tr[:, t])
        rf_val_probs[:, t] = clf.predict_proba(X_val)[:, 1]
        rf_te_probs[:, t] = clf.predict_proba(X_te)[:, 1]
    th_rf = find_optimal_thresholds(Y_val, rf_val_probs)
    results["RF-STL"] = (compute_multitask_metrics(Y_te, rf_te_probs, task_cols, th_rf), rf_te_probs, rf_val_probs)

    # 1b. RF-STL + Phys-kNN (Controlled Tree-Retrieval Hybrid Baseline)
    beta_rf = select_best_beta_on_val(Y_val, rf_val_probs, knn_val_probs, task_cols)
    rf_knn_val = fuse_probs_in_logit_space(rf_val_probs, knn_val_probs, beta_rf)
    rf_knn_te = fuse_probs_in_logit_space(rf_te_probs, knn_te_probs, beta_rf)
    th_rf_knn = find_optimal_thresholds(Y_val, rf_knn_val)
    results["RF-STL + Phys-kNN"] = (compute_multitask_metrics(Y_te, rf_knn_te, task_cols, th_rf_knn), rf_knn_te, rf_knn_val)

    if include_boosted_trees:
        # 2. XGB-STL (Full 288-D)
        xgb_val_probs = np.zeros_like(Y_val)
        xgb_te_probs = np.zeros_like(Y_te)
        for t in range(num_tasks):
            pos = max(1.0, Y_tr[:, t].sum())
            neg = len(Y_tr) - pos
            clf = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.07,
                                scale_pos_weight=float(np.sqrt(neg / pos)),
                                tree_method="hist", device="cpu", n_jobs=-1,
                                random_state=seed, eval_metric="logloss")
            clf.fit(X_tr, Y_tr[:, t])
            xgb_val_probs[:, t] = clf.predict_proba(X_val)[:, 1]
            xgb_te_probs[:, t] = clf.predict_proba(X_te)[:, 1]
        th_xgb = find_optimal_thresholds(Y_val, xgb_val_probs)
        results["XGB-STL"] = (compute_multitask_metrics(Y_te, xgb_te_probs, task_cols, th_xgb), xgb_te_probs, xgb_val_probs)

        # 3. LGBM-CC (Full 288-D Classifier Chain)
        base_lgb = LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.07,
                                  class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1)
        cc = ClassifierChain(base_lgb, order='random', random_state=seed)
        cc.fit(X_tr, Y_tr)
        cc_val_probs = cc.predict_proba(X_val)
        cc_te_probs = cc.predict_proba(X_te)
        th_cc = find_optimal_thresholds(Y_val, cc_val_probs)
        results["LGBM-CC"] = (compute_multitask_metrics(Y_te, cc_te_probs, task_cols, th_cc), cc_te_probs, cc_val_probs)

    return results


def summarize_seed_runs(runs_list: list, task_cols: list, n_params: int = None) -> dict:
    keys = [
        "Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC",
        "Macro_Sensitivity", "Macro_Specificity",
        "Micro_ROC_AUC", "Micro_PR_AUC", "Micro_F1", "Hamming_Loss", "LRAP"
    ]
    summary = {}
    if n_params is not None:
        summary["n_params"] = int(n_params)
        summary["params_K"] = round(n_params / 1e3, 2)
    for k in keys:
        vals = [r[k] for r in runs_list]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}

    summary["per_task"] = {}
    for t in task_cols:
        summary["per_task"][t] = {}
        for tk in ["ROC_AUC", "PR_AUC", "F1", "MCC", "Sensitivity", "Specificity"]:
            vals = [r["per_task"][t][tk] for r in runs_list]
            summary["per_task"][t][tk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    if "Antiparasitic" in task_cols and len(task_cols) == 6:
        maj5 = [t for t in task_cols if t != "Antiparasitic"]
        auc5_runs = [float(np.mean([r["per_task"][t]["ROC_AUC"] for t in maj5])) for r in runs_list]
        ap5_runs = [float(np.mean([r["per_task"][t]["PR_AUC"] for t in maj5])) for r in runs_list]
        summary["Major5_Macro_ROC_AUC"] = {"mean": float(np.mean(auc5_runs)), "std": float(np.std(auc5_runs)), "values": auc5_runs}
        summary["Major5_Macro_PR_AUC"] = {"mean": float(np.mean(ap5_runs)), "std": float(np.std(ap5_runs)), "values": ap5_runs}

    return summary


def run_homology_partition_evaluation(ds_name: str, data: dict, device: torch.device, seeds: list):
    """
    Homology-isolated evaluation across strict connected-component 80% and 60% identity cluster splits (5 seeds).
    Compares RF-STL, RF-STL + Phys-kNN, TransImb-MTL, ESM2-650M-MTL, PLM-Phys-CrossAttn, HADR-AMP (w/o ICR), and HADR-AMP (Full).
    """
    all_tok = np.vstack([data["tr_tokens"], data["te_tokens"]])
    all_rp = np.vstack([data["tr_res_phys"], data["te_res_phys"]])
    has_raw = ("tr_glob_raw" in data and "te_glob_raw" in data)
    all_gp_raw = np.vstack([data["tr_glob_raw"], data["te_glob_raw"]]) if has_raw else np.vstack([data["tr_glob_phys"], data["te_glob_phys"]])
    all_esm = np.vstack([data["tr_esm2"], data["te_esm2"]])
    all_y = np.vstack([data["tr_labels"], data["te_labels"]])
    task_cols = [str(x) for x in data["task_cols"]]
    num_tasks = len(task_cols)

    hom_results = {}
    for split_tag, tr_key, te_key in [("Homology_80", "hom80_tr_idx", "hom80_te_idx"),
                                      ("Homology_60", "hom60_tr_idx", "hom60_te_idx")]:
        tr_idx_all = data[tr_key]
        te_idx_all = data[te_key]

        # Re-fit StandardScaler strictly on each homology partition's training split
        if has_raw:
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler()
            tr_gp_part = sc.fit_transform(all_gp_raw[tr_idx_all]).astype(np.float32)
            te_gp_part = sc.transform(all_gp_raw[te_idx_all]).astype(np.float32)
        else:
            tr_gp_part = all_gp_raw[tr_idx_all]
            te_gp_part = all_gp_raw[te_idx_all]

        tr_labels = all_y[tr_idx_all]
        co_mat = np.zeros((num_tasks, num_tasks), dtype=np.float32)
        for i in range(num_tasks):
            denom = tr_labels[:, i].sum() + 1e-6
            for j in range(num_tasks):
                co_mat[i, j] = (tr_labels[:, i] * tr_labels[:, j]).sum() / denom

        sub_data = {
            "tr_tokens": all_tok[tr_idx_all],
            "tr_res_phys": all_rp[tr_idx_all],
            "tr_glob_phys": tr_gp_part,
            "tr_glob_raw": all_gp_raw[tr_idx_all],
            "tr_esm2": all_esm[tr_idx_all],
            "tr_labels": tr_labels,
            "te_tokens": all_tok[te_idx_all],
            "te_res_phys": all_rp[te_idx_all],
            "te_glob_phys": te_gp_part,
            "te_glob_raw": all_gp_raw[te_idx_all],
            "te_esm2": all_esm[te_idx_all],
            "te_labels": all_y[te_idx_all],
            "co_mat": co_mat,
            "task_cols": data["task_cols"]
        }
        sub_cache = GPUDataCache(sub_data, device)

        ml_runs = {"RF-STL": [], "RF-STL + Phys-kNN": []}
        for s in seeds:
            ml_r = run_classical_and_knn_baselines(sub_data, sub_cache, seed=s, include_boosted_trees=False)
            for mk in ml_runs:
                ml_runs[mk].append(ml_r[mk][0])

        dl_configs = {
            "TransImb-MTL": (
                lambda: Transformer_MTL_Baseline(num_tasks=num_tasks, d_model=192),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=True),
                1.6e-3, 1
            ),
            "ESM2-650M-MTL": (
                lambda: ESM2_MTL_Baseline(num_tasks=num_tasks, esm_dim=1280, d_model=256),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=True),
                1.2e-3, 3
            ),
            "PLM-Phys-CrossAttn": (
                lambda: PLM_Phys_CrossAttn_Baseline(num_tasks=num_tasks, phys_dim=288, esm_dim=1280, d_model=256),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=True, use_asymmetric_focal=True),
                1.4e-3, 3
            ),
            "HADR-AMP (w/o ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=288, esm_dim=1280, retrieval_mode="none"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=True, use_asymmetric_focal=True),
                1.5e-3, 3
            ),
            "HADR-AMP (Full)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=288, esm_dim=1280, retrieval_mode="dual_manifold", gate_mode="prior_anchored_hd"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=True, use_asymmetric_focal=True),
                1.5e-3, 3
            )
        }
        dl_jobs = []
        for m_k, (m_fn, l_fn, lr_v, tk) in dl_configs.items():
            for s_idx, s in enumerate(seeds):
                dl_jobs.append(prepare_dl_job(
                    tag=f"{m_k}_s{s_idx}", model_fn=m_fn, loss_fn_builder=l_fn,
                    gpu_cache=sub_cache, epochs=28, batch_size=192, lr=lr_v, seed=s, top_k_avg=tk
                ))
        dl_res = run_parallel_gpu_jobs(dl_jobs, device, max_workers=2)

        split_summary = {
            "n_train": int(len(tr_idx_all)),
            "n_test": int(len(te_idx_all)),
            "models": {}
        }
        for m_k in ["RF-STL", "RF-STL + Phys-kNN"]:
            sum_m = summarize_seed_runs(ml_runs[m_k], task_cols)
            split_summary["models"][m_k] = {
                k: round(sum_m[k]["mean"], 4) for k in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC", "Micro_PR_AUC"]
            }
            split_summary["models"][m_k].update({
                k + "_std": round(sum_m[k]["std"], 4) for k in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC"]
            })
        for m_k in dl_configs.keys():
            runs_m = [dl_res[f"{m_k}_s{s_idx}"]["test_metrics"] for s_idx in range(len(seeds))]
            sum_m = summarize_seed_runs(runs_m, task_cols)
            split_summary["models"][m_k] = {
                k: round(sum_m[k]["mean"], 4) for k in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC", "Micro_PR_AUC"]
            }
            split_summary["models"][m_k].update({
                k + "_std": round(sum_m[k]["std"], 4) for k in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC"]
            })

        print(f"  [{split_tag}] RF={split_summary['models']['RF-STL']['Macro_PR_AUC']:.4f} | RF+kNN={split_summary['models']['RF-STL + Phys-kNN']['Macro_PR_AUC']:.4f} | PLM-CrossAttn={split_summary['models']['PLM-Phys-CrossAttn']['Macro_PR_AUC']:.4f} | HADR(Full)={split_summary['models']['HADR-AMP (Full)']['Macro_PR_AUC']:.4f} (ROC={split_summary['models']['HADR-AMP (Full)']['Macro_ROC_AUC']:.4f})", flush=True)
        hom_results[split_tag] = split_summary
        del sub_cache
        torch.cuda.empty_cache()

    return hom_results


def run_homology_regime_stratification(max_id_cov: np.ndarray, te_labels: np.ndarray, mean_probs_map: dict, task_cols: list):
    """
    Stratifies the independent test set into 4 sequence-identity density regimes relative to the training set:
      - Remote Homology (< 50% identity)
      - Moderate Homology (50% - 70% identity)
      - High Homology (70% - 85% identity)
      - Near-Identical Subfamily (> 85% identity)
    """
    regimes = {
        "Remote (<50% ID)": (max_id_cov < 0.50),
        "Moderate (50-70% ID)": ((max_id_cov >= 0.50) & (max_id_cov < 0.70)),
        "High (70-85% ID)": ((max_id_cov >= 0.70) & (max_id_cov < 0.85)),
        "Subfamily (>=85% ID)": (max_id_cov >= 0.85)
    }
    out = {}
    for r_name, mask in regimes.items():
        n_r = int(mask.sum())
        if n_r < 15:
            continue
        out[r_name] = {"count": n_r, "models": {}}
        for m_name in ["RF-STL", "Phys-kNN", "RF-STL + Phys-kNN", "ESM2-650M-MTL", "PLM-Phys-CrossAttn", "HADR-AMP (w/o ICR)", "HADR-AMP"]:
            if m_name in mean_probs_map:
                m_res = compute_multitask_metrics(te_labels[mask], mean_probs_map[m_name][mask], task_cols)
                out[r_name]["models"][m_name] = {
                    "Macro_ROC_AUC": round(m_res["Macro_ROC_AUC"], 4),
                    "Macro_PR_AUC": round(m_res["Macro_PR_AUC"], 4),
                    "Macro_MCC": round(m_res["Macro_MCC"], 4)
                }
    return out


def run_biophysical_domain_ablation(gpu_cache: GPUDataCache):
    """Leave-One-Domain-Out sensitivity analysis across the 5 biophysical semantic domains for HADR-AMP."""
    domains = {
        "w/o AAC (20-D)": (0, 20),
        "w/o CKSAAGP (75-D)": (20, 95),
        "w/o Autocorr (32-D)": (95, 127),
        "w/o CTD (147-D)": (127, 274),
        "w/o Macroscopic Indices (14-D)": (274, 288)
    }
    results = {}
    num_tasks = len(gpu_cache.task_cols)
    phys_dim = gpu_cache.tr_glob_phys.size(1)

    for d_name, (st, en) in domains.items():
        job = prepare_dl_job(
            tag=d_name,
            model_fn=lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="none"),
            loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw),
            gpu_cache=gpu_cache, epochs=28, batch_size=192, lr=1.5e-3, seed=42, top_k_avg=3,
            zero_phys_slice=(st, en)
        )
        res = run_parallel_gpu_jobs([job], gpu_cache.device, max_workers=1)[d_name]
        tm = res["test_metrics"]
        results[d_name] = {
            "Macro_ROC_AUC": tm["Macro_ROC_AUC"],
            "Macro_PR_AUC": tm["Macro_PR_AUC"],
            "Macro_F1": tm["Macro_F1"],
            "Macro_MCC": tm["Macro_MCC"]
        }
        print(f"  [Domain LODO] {d_name:30s} | Macro-AUC={tm['Macro_ROC_AUC']:.4f} | Macro-AUPRC={tm['Macro_PR_AUC']:.4f} | Macro-MCC={tm['Macro_MCC']:.4f}", flush=True)

    return results


def run_length_stratified_analysis(ds_name: str, te_labels: np.ndarray,
                                   mean_probs_map: dict, task_cols: list):
    if ds_name == "transimbamp":
        df_te = pd.read_csv("data/raw/transimbamp/test_mtl.csv")
        seqs = df_te["Sequence"].astype(str).tolist()
    else:
        df_te = pd.read_csv("data/raw/multiamp/multiAMP_test.csv")
        seqs = df_te["sequence"].astype(str).tolist()

    lens = np.array([len(s.strip()) for s in seqs])
    strata = {
        "Short (L <= 20 aa)": (lens <= 20),
        "Medium (21 <= L <= 40 aa)": ((lens >= 21) & (lens <= 40)),
        "Long (L > 40 aa)": (lens > 40)
    }
    out = {}
    for s_name, mask in strata.items():
        n_s = int(mask.sum())
        if n_s < 20:
            continue
        out[s_name] = {"count": n_s, "models": {}}
        for m_name in ["RF-STL", "RF-STL + Phys-kNN", "MultiAMP-CNN", "TransImb-MTL", "ESM2-650M-MTL", "PLM-Phys-CrossAttn", "HADR-AMP (w/o ICR)", "HADR-AMP"]:
            if m_name in mean_probs_map:
                m_res = compute_multitask_metrics(te_labels[mask], mean_probs_map[m_name][mask], task_cols)
                out[s_name]["models"][m_name] = {
                    "Macro_ROC_AUC": m_res["Macro_ROC_AUC"],
                    "Macro_PR_AUC": m_res["Macro_PR_AUC"],
                    "Macro_F1": m_res["Macro_F1"],
                    "Macro_MCC": m_res["Macro_MCC"],
                    "Micro_PR_AUC": m_res["Micro_PR_AUC"]
                }
    return out


def run_efficiency_and_consistency_benchmark(gpu_cache: GPUDataCache):
    device = gpu_cache.device
    num_tasks = len(gpu_cache.task_cols)
    phys_dim = gpu_cache.tr_glob_phys.size(1)

    m_check = HADR_AMP(num_tasks, phys_dim=phys_dim, esm_dim=1280).to(device)
    m_check.build_support_memory(gpu_cache.tr_glob_phys, gpu_cache.tr_esm2, gpu_cache.tr_labels_gpu)
    m_check.eval()
    with torch.no_grad():
        full_l, _ = m_check(glob_phys=gpu_cache.te_glob_phys[:16], esm_emb=gpu_cache.te_esm2[:16])
        full_out = torch.sigmoid(full_l)
        single_outs = []
        for i in range(16):
            sl, _ = m_check(glob_phys=gpu_cache.te_glob_phys[i:i+1], esm_emb=gpu_cache.te_esm2[i:i+1])
            single_outs.append(torch.sigmoid(sl))
        single_cat = torch.cat(single_outs, dim=0)
        max_batch_diff = float((full_out - single_cat).abs().max().item())
    del m_check

    df_te = pd.read_csv("data/raw/transimbamp/test_mtl.csv")
    sample_seqs = df_te["Sequence"].astype(str).tolist()[:500]
    t_f0 = time.time()
    for s in sample_seqs:
        _ = encode_sequence_and_biophysics(s, max_len=100)
    t_feat_elapsed = time.time() - t_f0
    feat_ms_per_seq = (t_feat_elapsed / len(sample_seqs)) * 1000.0
    feat_seq_per_sec_1core = len(sample_seqs) / max(t_feat_elapsed, 1e-6)

    cpu_gp = gpu_cache.te_glob_phys.cpu()
    cpu_esm = gpu_cache.te_esm2.cpu()
    torch.cuda.synchronize()
    t_x0 = time.time()
    for _ in range(50):
        _ = cpu_gp.to(device, non_blocking=True)
        _ = cpu_esm.to(device, non_blocking=True)
    torch.cuda.synchronize()
    pcie_transfer_ms = ((time.time() - t_x0) / 50.0) * 1000.0

    def build_full_hadr():
        m = HADR_AMP(num_tasks, phys_dim=phys_dim, esm_dim=1280).to(device)
        m.build_support_memory(gpu_cache.tr_glob_phys, gpu_cache.tr_esm2, gpu_cache.tr_labels_gpu)
        return m

    models_to_bench = {
        "MLP-Phys-MTL": lambda: MLP_Phys_MTL_Baseline(num_tasks, phys_dim=phys_dim, d_model=192),
        "MultiAMP-CNN": lambda: MultiAMP_CNN_Baseline(num_tasks, d_model=192),
        "BiLSTM-Att-MTL": lambda: BiLSTM_MTL_Baseline(num_tasks, d_model=192),
        "TransImb-MTL": lambda: Transformer_MTL_Baseline(num_tasks, d_model=192),
        "ESM2-650M-MTL (Head Only)": lambda: ESM2_MTL_Baseline(num_tasks, esm_dim=1280, d_model=256),
        "PLM-Phys-CrossAttn": lambda: PLM_Phys_CrossAttn_Baseline(num_tasks, phys_dim=phys_dim, esm_dim=1280, d_model=256),
        "HADR-AMP (w/o ICR)": lambda: HADR_AMP(num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="none"),
        "HADR-AMP (Full w/ DM-ICR)": build_full_hadr
    }
    bench_out = {
        "_stage_breakdown": {
            "batch_vs_single_max_abs_diff": max_batch_diff,
            "cpu_feature_extract_ms_per_seq_1core": round(feat_ms_per_seq, 4),
            "cpu_feature_extract_seq_per_sec_1core": round(feat_seq_per_sec_1core, 1),
            "cpu_feature_extract_seq_per_sec_16threads_est": round(feat_seq_per_sec_1core * 12.0, 1),
            "pcie_transfer_batch1923_ms": round(pcie_transfer_ms, 3)
        }
    }
    B_test = len(gpu_cache.te_labels_cpu)
    for m_name, fn in models_to_bench.items():
        m = fn().to(device)
        n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        m.eval()
        is_h = isinstance(m, HADR_AMP)
        is_e = isinstance(m, (ESM2_MTL_Baseline, PLM_Phys_CrossAttn_Baseline))
        with torch.no_grad():
            for _ in range(5):
                if is_h or is_e:
                    _ = m(gpu_cache.te_tokens, gpu_cache.te_res_phys, gpu_cache.te_glob_phys, esm_emb=gpu_cache.te_esm2)
                else:
                    _ = m(gpu_cache.te_tokens, gpu_cache.te_res_phys, gpu_cache.te_glob_phys)
            torch.cuda.synchronize()
            t0 = time.time()
            n_iters = 50
            for _ in range(n_iters):
                if is_h or is_e:
                    _ = m(gpu_cache.te_tokens, gpu_cache.te_res_phys, gpu_cache.te_glob_phys, esm_emb=gpu_cache.te_esm2)
                else:
                    _ = m(gpu_cache.te_tokens, gpu_cache.te_res_phys, gpu_cache.te_glob_phys)
            torch.cuda.synchronize()
            elapsed = time.time() - t0
        throughput = (B_test * n_iters) / max(elapsed, 1e-6)
        bench_out[m_name] = {
            "params_K": round(n_params / 1e3, 2),
            "params_M": round(n_params / 1e6, 3),
            "infer_ms_per_batch": round((elapsed / n_iters) * 1000.0, 2),
            "throughput_peptides_per_sec": round(throughput, 1)
        }
        del m
    torch.cuda.empty_cache()
    return bench_out


@torch.no_grad()
def evaluate_de_novo_mutagenesis(ds_name: str, trained_hadr_model: HADR_AMP, device: torch.device,
                                 fold_scaler: StandardScaler = None, full_train_raw: np.ndarray = None):
    """
    Evaluates the trained HADR-AMP model on the de novo single-point saturation mutagenesis library
    (encoded with real ESM-2 650M embeddings and 288-D biophysical descriptors) to discover
    mutations that maintain high antibacterial activity while significantly reducing mammalian-cell activity.
    """
    mut_lib = np.load("data/processed/mutagenesis_library.npz", allow_pickle=True)
    with open("data/processed/mutagenesis_parents.json", "r", encoding="utf-8") as f:
        parents_meta = json.load(f)

    prefix = "trans" if ds_name == "transimbamp" else "multi"
    records = mut_lib[f"{prefix}_records"]  # (N_mut, 6): (parent_id, te_idx, pos, wt_aa, mut_aa, seq)
    x_esm = torch.tensor(mut_lib[f"{prefix}_esm2"], dtype=torch.float32, device=device)
    mut_phys_np = mut_lib[f"{prefix}_glob_phys"].astype(np.float32)
    if fold_scaler is not None and full_train_raw is not None:
        # Recover exact raw 288-D features from full-train scaling and apply strict in-fold seed-0 scaler
        full_sc = StandardScaler().fit(full_train_raw.astype(np.float32))
        mut_raw = full_sc.inverse_transform(mut_phys_np)
        mut_phys_np = fold_scaler.transform(mut_raw).astype(np.float32)
    x_phys = torch.tensor(mut_phys_np, dtype=torch.float32, device=device)
    macro = mut_lib[f"{prefix}_macro"]      # (N_mut, 3): (mu_H, net_Q, gravy)

    trained_hadr_model.eval()
    logits, _, gate_w, dens_s = trained_hadr_model(glob_phys=x_phys, esm_emb=x_esm, return_extras=True)
    probs = torch.sigmoid(logits).cpu().numpy()

    if ds_name == "transimbamp":
        # AntiGramp (0), AntiGramn (1), Antimammal (5)
        p_ab = 0.5 * (probs[:, 0] + probs[:, 1])
        p_mc = probs[:, 5]
    else:
        # Antibacterial (0), MammalianCells (1)
        p_ab = probs[:, 0]
        p_mc = probs[:, 1]

    parents_list = parents_meta[f"{ds_name}_parents"]
    parent_summaries = []
    best_heatmap = None
    best_reduction = -1.0

    for p_info in parents_list:
        pid = p_info["parent_id"]
        wt_seq = p_info["wt_sequence"]
        L = len(wt_seq)
        p_mask = (records[:, 0] == pid)
        p_recs = records[p_mask]
        p_ab_sub = p_ab[p_mask]
        p_mc_sub = p_mc[p_mask]
        p_mac_sub = macro[p_mask]

        wt_row = np.where(p_recs[:, 2] == -1)[0][0]
        wt_ab = float(p_ab_sub[wt_row])
        wt_mc = float(p_mc_sub[wt_row])

        mat_ab = np.full((L, 20), wt_ab, dtype=np.float32)
        mat_mc = np.full((L, 20), wt_mc, dtype=np.float32)

        top_mutants = []
        for r_i in range(len(p_recs)):
            pos = int(p_recs[r_i, 2])
            if pos < 0:
                continue
            wt_aa = str(p_recs[r_i, 3])
            mut_aa = str(p_recs[r_i, 4])
            m_seq = str(p_recs[r_i, 5])
            aa_idx = AA_LIST.index(mut_aa)
            ab_v = float(p_ab_sub[r_i])
            mc_v = float(p_mc_sub[r_i])
            mat_ab[pos, aa_idx] = ab_v
            mat_mc[pos, aa_idx] = mc_v

            d_ab = ab_v - wt_ab
            d_mc = mc_v - wt_mc
            # Score mutations that preserve high antibacterial probability (d_ab >= -0.04) while maximally dropping p_mc
            if ab_v >= max(0.75, wt_ab - 0.04):
                sel_gain = (ab_v - mc_v) - (wt_ab - wt_mc)
                top_mutants.append({
                    "mutation": f"{wt_aa}{pos+1}{mut_aa}",
                    "pos_1based": pos + 1,
                    "wt_aa": wt_aa,
                    "mut_aa": mut_aa,
                    "mutant_seq": m_seq,
                    "p_AB": round(ab_v, 4),
                    "delta_AB": round(d_ab, 4),
                    "p_MC": round(mc_v, 4),
                    "delta_MC": round(d_mc, 4),
                    "selectivity_gain": round(float(sel_gain), 4),
                    "mu_H": round(float(p_mac_sub[r_i, 0]), 4),
                    "net_Q": round(float(p_mac_sub[r_i, 1]), 2),
                    "gravy": round(float(p_mac_sub[r_i, 2]), 4)
                })

        top_mutants.sort(key=lambda x: x["delta_MC"])
        best_mut = top_mutants[0] if top_mutants else None
        max_mc_drop = (wt_mc - best_mut["p_MC"]) if best_mut else 0.0

        p_summary = dict(p_info)
        p_summary["wt_p_AB"] = round(wt_ab, 4)
        p_summary["wt_p_MC"] = round(wt_mc, 4)
        p_summary["top_detox_mutants"] = top_mutants[:5]
        parent_summaries.append(p_summary)

        if max_mc_drop > best_reduction and best_mut is not None:
            best_reduction = max_mc_drop
            best_heatmap = {
                "parent_id": pid,
                "wt_seq": wt_seq,
                "wt_p_AB": wt_ab,
                "wt_p_MC": wt_mc,
                "mat_ab": mat_ab,
                "mat_mc": mat_mc,
                "best_mutant": best_mut
            }

    return parent_summaries, best_heatmap


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Running Full 5-Seed HADR-AMP SCI Experimental Suite on: {device} ({gpu_name}) ===", flush=True)

    with open("data/processed/homology_and_esm2_stats.json", "r", encoding="utf-8") as f:
        hom_meta = json.load(f)

    seeds = [42, 1024, 2024, 2025, 2026]
    all_output = {
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "num_seeds": len(seeds),
        "seeds": seeds,
        "homology_and_esm2_meta": hom_meta,
        "datasets": {}
    }

    for ds_name in ["transimbamp", "multiamp"]:
        print(f"\n==========================================", flush=True)
        print(f"  DATASET: {ds_name.upper()} [5 Seeds | Elapsed: {time.time()-t_start:.1f}s]", flush=True)
        print(f"==========================================", flush=True)
        raw = np.load(f"data/processed/{ds_name}.npz", allow_pickle=True)
        data = {k: raw[k] for k in raw.files}
        gpu_cache = GPUDataCache(data, device)
        task_cols = gpu_cache.task_cols
        num_tasks = len(task_cols)
        phys_dim = gpu_cache.tr_glob_phys.size(1)
        co_mat = gpu_cache.co_mat

        ds_res = {
            "task_cols": task_cols,
            "baselines": {},
            "phys_encoding_study": {},
            "retrieval_manifold_study": {},
            "gate_arbitration_study": {},
            "ablations": {},
            "homology_eval": {},
            "homology_regime_stratified": {},
            "cv_5fold": {},
            "sensitivity": {},
            "domain_ablation": {},
            "length_stratified": {},
            "efficiency": {},
            "mutagenesis_study": {},
            "bootstrap_stats_vs_hadr": {},
            "bootstrap_stats_vs_hadr_no_icr": {}
        }

        # 1. 5-Fold Cross-Validation on Training Set
        print(f"\n--- 1. Running 5-Fold Cross-Validation for HADR-AMP on {ds_name} ---", flush=True)
        ds_res["cv_5fold"] = run_5fold_cv_hadr(gpu_cache, epochs=28, batch_size=192)

        # 2. 5-Seed Main Benchmark Comparison
        method_runs = {
            "Phys-kNN": [],
            "ESM2-kNN": [],
            "RF-STL": [],
            "RF-STL + Phys-kNN": [],
            "XGB-STL": [],
            "LGBM-CC": [],
            "MLP-Phys-MTL": [],
            "MultiAMP-CNN": [],
            "BiLSTM-Att-MTL": [],
            "TransImb-MTL": [],
            "ESM2-650M-MTL": [],
            "PLM-Phys-CrossAttn": [],
            "HADR-AMP (w/o ICR)": [],
            "HADR-AMP": []
        }
        probs_per_method = {m: [] for m in method_runs}
        val_probs_per_method = {m: [] for m in method_runs}

        print(f"\n--- 2. Training 5-Seed Main Deep Learning, Pretrained PLM & HADR-AMP Models on {gpu_name} [{ds_name}] ---", flush=True)
        dl_jobs = []
        dl_configs = {
            "MLP-Phys-MTL": (
                lambda: MLP_Phys_MTL_Baseline(num_tasks=num_tasks, phys_dim=phys_dim, d_model=192),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=False),
                1.6e-3, 1
            ),
            "MultiAMP-CNN": (
                lambda: MultiAMP_CNN_Baseline(num_tasks=num_tasks, d_model=192),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=False),
                1.6e-3, 1
            ),
            "BiLSTM-Att-MTL": (
                lambda: BiLSTM_MTL_Baseline(num_tasks=num_tasks, d_model=192),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=False),
                1.6e-3, 1
            ),
            "TransImb-MTL": (
                lambda: Transformer_MTL_Baseline(num_tasks=num_tasks, d_model=192),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=True),
                1.6e-3, 1
            ),
            "ESM2-650M-MTL": (
                lambda: ESM2_MTL_Baseline(num_tasks=num_tasks, esm_dim=1280, d_model=256),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=True),
                1.2e-3, 3
            ),
            "PLM-Phys-CrossAttn": (
                lambda: PLM_Phys_CrossAttn_Baseline(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, d_model=256),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=True, use_asymmetric_focal=True),
                1.4e-3, 3
            ),
            "HADR-AMP (w/o ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="none"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=True, use_asymmetric_focal=True),
                1.5e-3, 3
            ),
            "HADR-AMP": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="dual_manifold", gate_mode="prior_anchored_hd"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw, use_uncertainty=True, use_asymmetric_focal=True),
                1.5e-3, 3
            )
        }
        for s_idx, seed in enumerate(seeds):
            for m_name, (m_fn, l_fn, lr_v, top_k) in dl_configs.items():
                need_model = (m_name == "HADR-AMP" and s_idx == 0)
                dl_jobs.append(prepare_dl_job(
                    tag=f"{m_name}_s{s_idx}",
                    model_fn=m_fn, loss_fn_builder=l_fn, gpu_cache=gpu_cache,
                    epochs=28, batch_size=192, lr=lr_v,
                    seed=seed, return_model=need_model, top_k_avg=top_k
                ))

        dl_res_map = run_parallel_gpu_jobs(dl_jobs, device, max_workers=2)

        for s_idx, seed in enumerate(seeds):
            ml_res = run_classical_and_knn_baselines(data, gpu_cache, seed=seed)
            for m_name, (m_metrics, m_probs, m_val_probs) in ml_res.items():
                method_runs[m_name].append(m_metrics)
                probs_per_method[m_name].append(m_probs)
                val_probs_per_method[m_name].append(m_val_probs)

            for m_name in dl_configs.keys():
                r = dl_res_map[f"{m_name}_s{s_idx}"]
                m_metrics = r["test_metrics"]
                method_runs[m_name].append(m_metrics)
                probs_per_method[m_name].append(r["te_probs"])
                val_probs_per_method[m_name].append(r["val_probs"])

        mean_probs_map = {m: np.mean(probs_per_method[m], axis=0) for m in method_runs}

        # Extract Interpretability & Run De Novo Saturation Mutagenesis on Seed-0 HADR-AMP Model (strict in-fold scaling)
        best_hadr = dl_res_map["HADR-AMP_s0"]["model"]
        s0_tr_idx = dl_res_map["HADR-AMP_s0"]["train_idx_np"]
        _, te_gp_s0, _, sc_s0 = gpu_cache.get_fold_phys_and_comat(s0_tr_idx)
        ds_res["training_history"] = dl_res_map["HADR-AMP_s0"]["history"]
        best_hadr.eval()
        with torch.no_grad():
            _, _, branch_w, dens_stats = best_hadr(
                glob_phys=te_gp_s0, esm_emb=gpu_cache.te_esm2, return_extras=True
            )
            _, _, z_param_te = best_hadr.encode_modalities(te_gp_s0, gpu_cache.te_esm2)

        mut_summaries, best_mut_heatmap = evaluate_de_novo_mutagenesis(
            ds_name, best_hadr, device, fold_scaler=sc_s0, full_train_raw=gpu_cache.tr_glob_raw
        )
        ds_res["mutagenesis_study"] = {
            "parents": mut_summaries,
            "best_parent_id": best_mut_heatmap["parent_id"] if best_mut_heatmap else None
        }

        np.savez_compressed(
            f"results/interpretability_{ds_name}.npz",
            z_param=z_param_te.float().cpu().numpy(),
            branch_weights=branch_w.float().cpu().numpy(),
            density_stats=dens_stats.float().cpu().numpy(),
            qple_bin_low=best_hadr.ple.bin_low.float().cpu().numpy(),
            qple_bin_width=best_hadr.ple.bin_width.float().cpu().numpy(),
            orig_te_max_id_cov80=data["orig_te_max_id_cov80"],
            te_labels=data["te_labels"],
            te_probs_hadr=mean_probs_map["HADR-AMP"],
            te_probs_hadr_noicr=mean_probs_map["HADR-AMP (w/o ICR)"],
            te_probs_plm_cross=mean_probs_map["PLM-Phys-CrossAttn"],
            te_probs_esm2=mean_probs_map["ESM2-650M-MTL"],
            te_probs_rf_knn=mean_probs_map["RF-STL + Phys-kNN"],
            te_probs_rf=mean_probs_map["RF-STL"],
            te_probs_transimb=mean_probs_map["TransImb-MTL"],
            te_probs_cnn=mean_probs_map["MultiAMP-CNN"],
            task_cols=np.array(task_cols),
            mut_parent_id=np.array([best_mut_heatmap["parent_id"]]) if best_mut_heatmap else np.array([""]),
            mut_wt_seq=np.array([best_mut_heatmap["wt_seq"]]) if best_mut_heatmap else np.array([""]),
            mut_wt_ab=np.array([best_mut_heatmap["wt_p_AB"]]) if best_mut_heatmap else np.array([0.0]),
            mut_wt_mc=np.array([best_mut_heatmap["wt_p_MC"]]) if best_mut_heatmap else np.array([0.0]),
            mut_mat_ab=best_mut_heatmap["mat_ab"] if best_mut_heatmap else np.zeros((10, 20)),
            mut_mat_mc=best_mut_heatmap["mat_mc"] if best_mut_heatmap else np.zeros((10, 20))
        )
        dl_res_map["HADR-AMP_s0"]["model"] = None
        del best_hadr
        gc.collect()
        torch.cuda.empty_cache()

        print(f"\n  --- 5-Seed Benchmark Summary [{ds_name.upper()}] ---", flush=True)
        for m_name, runs in method_runs.items():
            np_cnt = dl_res_map[f"{m_name}_s0"]["n_params"] if f"{m_name}_s0" in dl_res_map else None
            ds_res["baselines"][m_name] = summarize_seed_runs(runs, task_cols, n_params=np_cnt)
            s_m = ds_res["baselines"][m_name]
            print(f"    {m_name:22s} | PR-AUC={s_m['Macro_PR_AUC']['mean']:.4f}±{s_m['Macro_PR_AUC']['std']:.4f} | ROC-AUC={s_m['Macro_ROC_AUC']['mean']:.4f}±{s_m['Macro_ROC_AUC']['std']:.4f} | MCC={s_m['Macro_MCC']['mean']:.4f}±{s_m['Macro_MCC']['std']:.4f}", flush=True)

        # Official 245-D Full-Train Random Forest on MultiAMP for Chung et al. (2023) Alignment
        if ds_name == "multiamp" and "tr_orig245" in data:
            X245_tr, X245_te = data["tr_orig245"], data["te_orig245"]
            Y_tr_full, Y_te_full = data["tr_labels"], data["te_labels"]
            rf245_runs = []
            for seed in seeds:
                p_te = np.zeros_like(Y_te_full)
                for t in range(num_tasks):
                    clf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
                    clf.fit(X245_tr, Y_tr_full[:, t])
                    p_te[:, t] = clf.predict_proba(X245_te)[:, 1]
                rf245_runs.append(compute_multitask_metrics(Y_te_full, p_te, task_cols))
            ds_res["baselines"]["RF-Orig245 (Full-Train)"] = summarize_seed_runs(rf245_runs, task_cols)
            print(f"    [MultiAMP Official 245-D Alignment] RF-Orig245 6-Task Macro-AUC={ds_res['baselines']['RF-Orig245 (Full-Train)']['Macro_ROC_AUC']['mean']:.4f} | Major-5 Macro-AUC={ds_res['baselines']['RF-Orig245 (Full-Train)']['Major5_Macro_ROC_AUC']['mean']:.4f} | HADR-AMP Major-5 Macro-AUC={ds_res['baselines']['HADR-AMP']['Major5_Macro_ROC_AUC']['mean']:.4f}", flush=True)

        # Paired Sample-Level Bootstrap Statistical Tests (B=2,000 + Holm-Bonferroni, GPU-vectorized)
        ds_res["bootstrap_stats_vs_hadr"] = run_all_paired_bootstraps_gpu(
            data["te_labels"], mean_probs_map, ref_key="HADR-AMP", exclude_keys=(), n_boot=2000, seed=42, device=device
        )
        ds_res["bootstrap_stats_vs_hadr_no_icr"] = run_all_paired_bootstraps_gpu(
            data["te_labels"], mean_probs_map, ref_key="HADR-AMP (w/o ICR)", exclude_keys=("HADR-AMP",), n_boot=2000, seed=42, device=device
        )

        # 3. Controlled Architectural Verification Studies & 8-Level Decoupled Ablations (5 Seeds)
        print(f"\n--- 3. Running Controlled Numerical Encoding (Q-PLE), Retrieval Manifold, Gate & 8-Step Ablation Studies (5 Seeds) on {ds_name} ---", flush=True)
        controlled_configs = {
            # Study 1: Continuous Biophysical Encoding (evaluated both w/o ICR and w/ DM-ICR)
            "enc_Linear-288 (w/o ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="linear", retrieval_mode="none"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "enc_Domain-5 (w/o ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="domain5", retrieval_mode="none"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "enc_Periodic-Fourier (w/o ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="periodic", retrieval_mode="none"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "enc_Uniform-PLE (w/o ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="uniform_ple", retrieval_mode="none"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "enc_Linear-288 (w/ DM-ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="linear", retrieval_mode="dual_manifold"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "enc_Domain-5 (w/ DM-ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="domain5", retrieval_mode="dual_manifold"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "enc_Periodic-Fourier (w/ DM-ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="periodic", retrieval_mode="dual_manifold"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "enc_Uniform-PLE (w/ DM-ICR)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, phys_encoding_mode="uniform_ple", retrieval_mode="dual_manifold"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),

            # Study 2: Retrieval Manifold & Multi-Label Context Propagation
            "ret_Static-Label-GCN": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="static_gcn", co_mat=co_mat),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "ret_Posthoc-Phys-kNN": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="posthoc_knn"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "ret_Single-Manifold-Phys-ICR": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="single_phys"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "ret_Single-Manifold-ESM2-ICR": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="single_esm"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "ret_DM-ICR (w/o Label-Context Emb)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="dual_manifold", use_label_ctx=False),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),

            # Study 3: Homology-Density Gate Arbitration & Curriculum
            "gate_Unweighted-Average (w/o PA-HD-Gate)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, gate_mode="fixed"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "gate_Unconstrained-MLP-Gate": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, gate_mode="unconstrained_mlp"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "gate_Static-Prior (w/o Density Mod)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, gate_mode="static_prior"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "gate_PA-HD-Gate (w/o Hom-Dropout)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, gate_mode="no_hom_dropout"),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),

            # Remaining Stream & Loss Ablations
            "ab_w/o ESM-2 Stream (Phys-Only)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="single_phys", use_esm2=False, use_phys=True),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "ab_w/o Biophysical Stream (ESM-Only)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, retrieval_mode="single_esm", use_esm2=True, use_phys=False),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw)
            ),
            "ab_w/o UW-AFL (Standard BCE)": (
                lambda: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280),
                lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=None, rank_weight=0.0, use_uncertainty=False, use_asymmetric_focal=False)
            )
        }

        ctrl_jobs = []
        for c_name, (c_m_fn, c_l_fn) in controlled_configs.items():
            for s_idx, seed in enumerate(seeds):
                ctrl_jobs.append(prepare_dl_job(
                    tag=f"{c_name}_s{s_idx}", model_fn=c_m_fn, loss_fn_builder=c_l_fn,
                    gpu_cache=gpu_cache, epochs=28, batch_size=192, lr=1.5e-3, seed=seed, top_k_avg=3
                ))
        ctrl_res_map = run_parallel_gpu_jobs(ctrl_jobs, device, max_workers=2)

        def get_ctrl_summary(prefix_key):
            runs = [ctrl_res_map[f"{prefix_key}_s{s_idx}"]["test_metrics"] for s_idx in range(len(seeds))]
            n_p = ctrl_res_map[f"{prefix_key}_s0"]["n_params"]
            return summarize_seed_runs(runs, task_cols, n_params=n_p)

        # Populate Table 4: Continuous Biophysical Encoding Study
        ds_res["phys_encoding_study"]["Linear-288 (w/o ICR)"] = get_ctrl_summary("enc_Linear-288 (w/o ICR)")
        ds_res["phys_encoding_study"]["Domain-5 (w/o ICR)"] = get_ctrl_summary("enc_Domain-5 (w/o ICR)")
        ds_res["phys_encoding_study"]["Periodic-Fourier (w/o ICR)"] = get_ctrl_summary("enc_Periodic-Fourier (w/o ICR)")
        ds_res["phys_encoding_study"]["Uniform-PLE (w/o ICR)"] = get_ctrl_summary("enc_Uniform-PLE (w/o ICR)")
        ds_res["phys_encoding_study"]["Quantile-PLE (Ours, w/o ICR)"] = ds_res["baselines"]["HADR-AMP (w/o ICR)"]

        ds_res["phys_encoding_study"]["Linear-288 (w/ DM-ICR)"] = get_ctrl_summary("enc_Linear-288 (w/ DM-ICR)")
        ds_res["phys_encoding_study"]["Domain-5 (w/ DM-ICR)"] = get_ctrl_summary("enc_Domain-5 (w/ DM-ICR)")
        ds_res["phys_encoding_study"]["Periodic-Fourier (w/ DM-ICR)"] = get_ctrl_summary("enc_Periodic-Fourier (w/ DM-ICR)")
        ds_res["phys_encoding_study"]["Uniform-PLE (w/ DM-ICR)"] = get_ctrl_summary("enc_Uniform-PLE (w/ DM-ICR)")
        ds_res["phys_encoding_study"]["Quantile-PLE (Ours, w/ DM-ICR)"] = ds_res["baselines"]["HADR-AMP"]

        # Populate Table 5: Retrieval Manifold & Multi-Label Propagation Study
        ds_res["retrieval_manifold_study"]["Phys-kNN (Standalone)"] = ds_res["baselines"]["Phys-kNN"]
        ds_res["retrieval_manifold_study"]["ESM2-kNN (Standalone)"] = ds_res["baselines"]["ESM2-kNN"]
        ds_res["retrieval_manifold_study"]["RF-STL + Phys-kNN"] = ds_res["baselines"]["RF-STL + Phys-kNN"]
        ds_res["retrieval_manifold_study"]["Parametric-Only (w/o Retrieval)"] = ds_res["baselines"]["HADR-AMP (w/o ICR)"]
        ds_res["retrieval_manifold_study"]["Static-Label-GCN (LCGR-style)"] = get_ctrl_summary("ret_Static-Label-GCN")
        ds_res["retrieval_manifold_study"]["Post-hoc Fixed Phys-kNN"] = get_ctrl_summary("ret_Posthoc-Phys-kNN")
        ds_res["retrieval_manifold_study"]["Single-Manifold Biophysical ICR"] = get_ctrl_summary("ret_Single-Manifold-Phys-ICR")
        ds_res["retrieval_manifold_study"]["Single-Manifold Evolutionary ESM-2 ICR"] = get_ctrl_summary("ret_Single-Manifold-ESM2-ICR")
        ds_res["retrieval_manifold_study"]["DM-ICR (w/o Label-Context Emb)"] = get_ctrl_summary("ret_DM-ICR (w/o Label-Context Emb)")
        ds_res["retrieval_manifold_study"]["Dual-Manifold ICR + Label-Context (Ours)"] = ds_res["baselines"]["HADR-AMP"]

        # Populate Table 6: Homology-Density Gate Arbitration Study
        ds_res["gate_arbitration_study"]["Unweighted Naive Average (w/o PA-HD-Gate)"] = get_ctrl_summary("gate_Unweighted-Average (w/o PA-HD-Gate)")
        ds_res["gate_arbitration_study"]["Unconstrained MLP Gate (w/o Prior Anchor)"] = get_ctrl_summary("gate_Unconstrained-MLP-Gate")
        ds_res["gate_arbitration_study"]["Static Prior Anchor (w/o Density Mod)"] = get_ctrl_summary("gate_Static-Prior (w/o Density Mod)")
        ds_res["gate_arbitration_study"]["PA-HD-Gate (w/o Homology-Dropout)"] = get_ctrl_summary("gate_PA-HD-Gate (w/o Hom-Dropout)")
        ds_res["gate_arbitration_study"]["PA-HD-Gate + Homology-Dropout (Ours)"] = ds_res["baselines"]["HADR-AMP"]

        # Populate Table 7: Clean Decoupled 8-Step Ablation Table
        ds_res["ablations"]["HADR-AMP (Full)"] = ds_res["baselines"]["HADR-AMP"]
        ds_res["ablations"]["w/o PA-HD-Gate (Unweighted Average)"] = ds_res["gate_arbitration_study"]["Unweighted Naive Average (w/o PA-HD-Gate)"]
        ds_res["ablations"]["w/o Label-Context Value Embedding"] = ds_res["retrieval_manifold_study"]["DM-ICR (w/o Label-Context Emb)"]
        ds_res["ablations"]["w/o UW-AFL (Standard BCE Loss)"] = get_ctrl_summary("ab_w/o UW-AFL (Standard BCE)")
        ds_res["ablations"]["w/o ESM-2 Stream (Biophysical-Only)"] = get_ctrl_summary("ab_w/o ESM-2 Stream (Phys-Only)")
        ds_res["ablations"]["w/o Q-PLE (Linear Biophysical Encoder)"] = ds_res["phys_encoding_study"]["Linear-288 (w/ DM-ICR)"]
        ds_res["ablations"]["w/o Biophysical Stream (ESM2-Only)"] = get_ctrl_summary("ab_w/o Biophysical Stream (ESM-Only)")
        ds_res["ablations"]["w/o Dual-Manifold ICR (Parametric-Only)"] = ds_res["baselines"]["HADR-AMP (w/o ICR)"]

        print(f"\n  --- Summary of 5-Seed Decoupled Ablations [{ds_name.upper()}] ---", flush=True)
        for ab_k, ab_v in ds_res["ablations"].items():
            print(f"    {ab_k:40s} | PR-AUC={ab_v['Macro_PR_AUC']['mean']:.4f}±{ab_v['Macro_PR_AUC']['std']:.4f} | ROC-AUC={ab_v['Macro_ROC_AUC']['mean']:.4f}±{ab_v['Macro_ROC_AUC']['std']:.4f} | MCC={ab_v['Macro_MCC']['mean']:.4f}±{ab_v['Macro_MCC']['std']:.4f}", flush=True)

        # 4. Homology-Isolated Generalization (Homology-80% & Homology-60% across 5 seeds) & Regime Stratification
        print(f"\n--- 4. Running 5-Seed Homology-Isolated Generalization (80% & 60% Identity) & Regime Stratification on {ds_name} ---", flush=True)
        ds_res["homology_eval"] = run_homology_partition_evaluation(ds_name, data, device, seeds)
        ds_res["homology_regime_stratified"] = run_homology_regime_stratification(
            data["orig_te_max_id_cov80"], data["te_labels"], mean_probs_map, task_cols
        )

        # 5. Peptide Length Stratification, 5-Domain LODO, Hyperparameter Sensitivity & RTX 5070 Efficiency
        print(f"\n--- 5. Running Peptide Length Stratification Analysis on {ds_name} ---", flush=True)
        ds_res["length_stratified"] = run_length_stratified_analysis(ds_name, data["te_labels"], mean_probs_map, task_cols)

        if ds_name == "transimbamp":
            print(f"\n--- Running 5-Domain Leave-One-Domain-Out Analysis on transimbamp ---", flush=True)
            ds_res["domain_ablation"] = run_biophysical_domain_ablation(gpu_cache)

            print(f"\n--- Running Stage-by-Stage Efficiency & Batch-Consistency Benchmark on {gpu_name} ---", flush=True)
            ds_res["efficiency"] = run_efficiency_and_consistency_benchmark(gpu_cache)
            print("  [Stage Breakdown]", ds_res["efficiency"]["_stage_breakdown"], flush=True)

            print(f"\n--- Running Hyperparameter Sensitivity Analysis (Q-PLE Bins B & Retrieval Top-K) on transimbamp ---", flush=True)
            sens_jobs = []
            for b_bins in [4, 8, 12, 16]:
                sens_jobs.append(prepare_dl_job(
                    tag=f"bins_{b_bins}",
                    model_fn=lambda b=b_bins: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, num_bins=b),
                    loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw),
                    gpu_cache=gpu_cache, epochs=28, batch_size=192, lr=1.5e-3, seed=42, top_k_avg=3
                ))
            for k_ret in [10, 20, 32, 50]:
                sens_jobs.append(prepare_dl_job(
                    tag=f"topk_{k_ret}",
                    model_fn=lambda k=k_ret: HADR_AMP(num_tasks=num_tasks, phys_dim=phys_dim, esm_dim=1280, top_k=k),
                    loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(num_tasks, pos_weights=pw),
                    gpu_cache=gpu_cache, epochs=28, batch_size=192, lr=1.5e-3, seed=42, top_k_avg=3
                ))
            sens_res_map = run_parallel_gpu_jobs(sens_jobs, device, max_workers=2)
            ds_res["sensitivity"]["num_bins"] = {
                str(b_bins): {m: sens_res_map[f"bins_{b_bins}"]["test_metrics"][m] for m in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC"]}
                for b_bins in [4, 8, 12, 16]
            }
            ds_res["sensitivity"]["top_k"] = {
                str(k_ret): {m: sens_res_map[f"topk_{k_ret}"]["test_metrics"][m] for m in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC"]}
                for k_ret in [10, 20, 32, 50]
            }

        all_output["datasets"][ds_name] = ds_res
        with open("results/all_experiments.json", "w", encoding="utf-8") as f:
            json.dump(all_output, f, indent=2, ensure_ascii=False)
        del gpu_cache
        gc.collect()
        torch.cuda.empty_cache()

    with open("results/all_experiments.json", "w", encoding="utf-8") as f:
        json.dump(all_output, f, indent=2, ensure_ascii=False)
    print(f"\n=== All 5-Seed HADR-AMP SCI Experiments Completed in {time.time()-t_start:.1f}s and Saved to results/all_experiments.json ===", flush=True)


if __name__ == "__main__":
    main()
