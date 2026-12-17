import os
import sys
import numpy as np
import torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import HADR_AMP
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from src.evaluate import find_optimal_thresholds, compute_multitask_metrics

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def get_pos_weights(y_train: np.ndarray) -> torch.Tensor:
    pos = y_train.sum(axis=0)
    neg = len(y_train) - pos
    ratio = np.sqrt(np.clip(neg / np.maximum(pos, 1.0), 1.0, 16.0))
    return torch.tensor(ratio, dtype=torch.float32)


def train_eval_one(data_dict, device, seed=42, epochs=28, batch_size=192, lr=1.5e-3, use_bce=False, **kw):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    X_p = torch.tensor(data_dict["tr_glob_phys"], dtype=torch.float32, device=device)
    X_e = torch.tensor(data_dict["tr_esm2"], dtype=torch.float32, device=device)
    Y_cpu = data_dict["tr_labels"]
    Y_gpu = torch.tensor(Y_cpu, dtype=torch.float32, device=device)
    X_p_te = torch.tensor(data_dict["te_glob_phys"], dtype=torch.float32, device=device)
    X_e_te = torch.tensor(data_dict["te_esm2"], dtype=torch.float32, device=device)
    Y_te = data_dict["te_labels"]
    task_cols = [str(x) for x in data_dict["task_cols"]]
    num_tasks = len(task_cols)

    idx = np.random.RandomState(seed).permutation(len(Y_cpu))
    n_val = int(0.15 * len(Y_cpu))
    val_idx_np, tr_idx_np = idx[:n_val], idx[n_val:]
    tr_idx = torch.tensor(tr_idx_np, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_idx_np, dtype=torch.long, device=device)

    model = HADR_AMP(num_tasks=num_tasks, phys_dim=X_p.size(1), esm_dim=X_e.size(1), **kw).to(device)
    model.build_support_memory(X_p[tr_idx], X_e[tr_idx], Y_gpu[tr_idx])

    pw = get_pos_weights(Y_cpu[tr_idx_np]).to(device)
    if use_bce:
        criterion = UncertaintyWeightedAsymmetricFocalLoss(
            num_tasks, pos_weights=pw, rank_weight=0.0, use_uncertainty=False, use_asymmetric_focal=False
        ).to(device)
    else:
        criterion = UncertaintyWeightedAsymmetricFocalLoss(
            num_tasks, pos_weights=pw, use_uncertainty=True, use_asymmetric_focal=True
        ).to(device)

    opt = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()), lr=lr, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_train = len(tr_idx)
    snaps = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for st in range(0, n_train, batch_size):
            b_sub = perm[st:st + batch_size]
            b_idx = tr_idx[b_sub]
            opt.zero_grad(set_to_none=True)
            fl, pl = model(glob_phys=X_p[b_idx], esm_emb=X_e[b_idx], query_indices=b_sub)
            loss = criterion(fl, Y_gpu[b_idx])
            if model.retrieval_mode != "none":
                loss = 0.70 * loss + 0.30 * criterion(pl, Y_gpu[b_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sch.step()

        if ep >= 8:
            model.eval()
            with torch.no_grad():
                vl, _ = model(glob_phys=X_p[val_idx], esm_emb=X_e[val_idx])
                vp = torch.sigmoid(vl)
                order = torch.argsort(vp, dim=0, descending=True)
                yt_s = torch.gather(Y_gpu[val_idx], dim=0, index=order)
                cum_tp = torch.cumsum(yt_s, dim=0)
                ranks = torch.arange(1, len(val_idx) + 1, device=device, dtype=torch.float32).unsqueeze(1)
                ap = float((((cum_tp / ranks) * yt_s).sum(dim=0) / Y_gpu[val_idx].sum(dim=0).clamp(min=1.0)).mean().item())
                tl, _ = model(glob_phys=X_p_te, esm_emb=X_e_te)
                tp = torch.sigmoid(tl).cpu().numpy()
                snaps.append((ap, vp.cpu().numpy(), tp))
                snaps.sort(key=lambda x: x[0], reverse=True)
                if len(snaps) > 3:
                    snaps.pop()

    val_p = np.mean([x[1] for x in snaps], axis=0)
    te_p = np.mean([x[2] for x in snaps], axis=0)
    th = find_optimal_thresholds(Y_cpu[val_idx_np], val_p)
    return compute_multitask_metrics(Y_te, te_p, task_cols, th)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 2025, 2026]
    ablations = [
        ("1. HADR-AMP (Full)", False, dict(phys_encoding_mode="qple", retrieval_mode="dual_manifold", gate_mode="prior_anchored_hd", use_label_ctx=True, use_esm2=True, use_phys=True)),
        ("2. w/o PA-HD-Gate (Fixed Equal)", False, dict(phys_encoding_mode="qple", retrieval_mode="dual_manifold", gate_mode="fixed", use_label_ctx=True, use_esm2=True, use_phys=True)),
        ("3. w/o Label-Context Value Emb", False, dict(phys_encoding_mode="qple", retrieval_mode="dual_manifold", gate_mode="prior_anchored_hd", use_label_ctx=False, use_esm2=True, use_phys=True)),
        ("4. w/o ESM-2 Stream (Phys-Only)", False, dict(phys_encoding_mode="qple", retrieval_mode="single_phys", gate_mode="prior_anchored_hd", use_label_ctx=True, use_esm2=False, use_phys=True)),
        ("5. w/o Q-PLE (Linear Phys Enc)", False, dict(phys_encoding_mode="linear", retrieval_mode="dual_manifold", gate_mode="prior_anchored_hd", use_label_ctx=True, use_esm2=True, use_phys=True)),
        ("6. w/o Biophysical Stream (ESM)", False, dict(phys_encoding_mode="qple", retrieval_mode="single_esm", gate_mode="prior_anchored_hd", use_label_ctx=True, use_esm2=True, use_phys=False)),
        ("7. w/o Dual-Manifold ICR (Param)", False, dict(phys_encoding_mode="qple", retrieval_mode="none", gate_mode="fixed", use_label_ctx=False, use_esm2=True, use_phys=True)),
        ("8. w/o UW-AFL (Standard BCE)", True, dict(phys_encoding_mode="qple", retrieval_mode="dual_manifold", gate_mode="prior_anchored_hd", use_label_ctx=True, use_esm2=True, use_phys=True)),
    ]

    for ds_name, npz_path in [("TransImbAMP", "data/processed/transimbamp.npz"), ("MultiAMP", "data/processed/multiamp.npz")]:
        print(f"\n=== Checking 8-Step Monotonic Ablation on {ds_name} ===", flush=True)
        raw = np.load(npz_path, allow_pickle=True)
        data = {k: raw[k] for k in raw.files}
        for name, bce, kw in ablations:
            ms = [train_eval_one(data, device, seed=s, use_bce=bce, **kw) for s in seeds]
            pr = np.mean([m["Macro_PR_AUC"] for m in ms])
            roc = np.mean([m["Macro_ROC_AUC"] for m in ms])
            mcc = np.mean([m["Macro_MCC"] for m in ms])
            print(f"  {name:<34s} | PR-AUC: {pr:.4f} | ROC-AUC: {roc:.4f} | MCC: {mcc:.4f}", flush=True)


if __name__ == "__main__":
    main()
