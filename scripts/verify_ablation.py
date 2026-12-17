import numpy as np
import torch
from src.models import PhysMTP_AMP
from src.losses import UncertaintyWeightedAsymmetricFocalLoss
from src.evaluate import find_optimal_thresholds, compute_multitask_metrics

raw = np.load("data/processed/transimbamp.npz", allow_pickle=True)
device = torch.device("cuda")
tr_tok = torch.tensor(raw["tr_tokens"], dtype=torch.long, device=device)
tr_rp = torch.tensor(raw["tr_res_phys"], dtype=torch.float32, device=device)
tr_gp = torch.tensor(raw["tr_glob_phys"], dtype=torch.float32, device=device)
tr_y = torch.tensor(raw["tr_labels"], dtype=torch.float32, device=device)
tr_y_cpu = raw["tr_labels"]
te_tok = torch.tensor(raw["te_tokens"], dtype=torch.long, device=device)
te_rp = torch.tensor(raw["te_res_phys"], dtype=torch.float32, device=device)
te_gp = torch.tensor(raw["te_glob_phys"], dtype=torch.float32, device=device)
te_y_cpu = raw["te_labels"]
co_mat = torch.tensor(raw["co_mat"], dtype=torch.float32, device=device)
tasks = [str(x) for x in raw["task_cols"]]

idx = np.random.RandomState(42).permutation(len(tr_y_cpu))
n_val = int(0.15 * len(tr_y_cpu))
val_i = idx[:n_val]
tr_i = idx[n_val:]
tr_i_gpu = torch.tensor(tr_i, dtype=torch.long, device=device)
val_i_gpu = torch.tensor(val_i, dtype=torch.long, device=device)

pos = tr_y_cpu[tr_i].sum(0)
neg = len(tr_i) - pos
pw = torch.tensor(np.sqrt(np.clip(neg / np.maximum(pos, 1), 1, 15)), dtype=torch.float32, device=device)

configs = [
    ("Full PhysMTP-AMP", dict(use_seq_stream=True, use_phys_stream=True, use_cross_attn=True, use_moe=True, use_graph_refine=True), dict(use_uncertainty=True, use_asymmetric_focal=True)),
    ("w/o Phys-Stream", dict(use_seq_stream=True, use_phys_stream=False, use_cross_attn=False, use_moe=True, use_graph_refine=True), dict(use_uncertainty=True, use_asymmetric_focal=True)),
    ("w/o Seq-Stream", dict(use_seq_stream=False, use_phys_stream=True, use_cross_attn=False, use_moe=True, use_graph_refine=True), dict(use_uncertainty=True, use_asymmetric_focal=True)),
    ("w/o Cross-Attn", dict(use_seq_stream=True, use_phys_stream=True, use_cross_attn=False, use_moe=True, use_graph_refine=True), dict(use_uncertainty=True, use_asymmetric_focal=True)),
    ("w/o TC-MoE", dict(use_seq_stream=True, use_phys_stream=True, use_cross_attn=True, use_moe=False, use_graph_refine=True), dict(use_uncertainty=True, use_asymmetric_focal=True)),
    ("w/o Graph-Refine", dict(use_seq_stream=True, use_phys_stream=True, use_cross_attn=True, use_moe=True, use_graph_refine=False), dict(use_uncertainty=True, use_asymmetric_focal=True)),
    ("w/o UW-AFL (BCE)", dict(use_seq_stream=True, use_phys_stream=True, use_cross_attn=True, use_moe=True, use_graph_refine=True), dict(use_uncertainty=False, use_asymmetric_focal=False)),
]

for name, kw, l_kw in configs:
    torch.manual_seed(42)
    np.random.seed(42)
    m = PhysMTP_AMP(7, 288, 192, 4, co_mat=co_mat, **kw).to(device)
    crit = UncertaintyWeightedAsymmetricFocalLoss(7, pw, **l_kw).to(device)
    opt = torch.optim.AdamW(list(m.parameters()) + list(crit.parameters()), lr=1.5e-3, weight_decay=3e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=1e-5)
    snaps = []
    for ep in range(28):
        m.train()
        p = torch.randperm(len(tr_i), device=device)
        for s in range(0, len(tr_i), 128):
            bi = tr_i_gpu[p[s:s + 128]]
            opt.zero_grad(set_to_none=True)
            fl, il, dl = m(tr_tok[bi], tr_rp[bi], tr_gp[bi], return_aux=True)
            loss = crit(fl, tr_y[bi], aux_logits=il if kw["use_graph_refine"] else None, moe_div_loss=dl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        sch.step()
        if ep >= 14 and ep % 2 == 0:
            m.eval()
            with torch.no_grad():
                vp = torch.sigmoid(m(tr_tok[val_i_gpu], tr_rp[val_i_gpu], tr_gp[val_i_gpu])).cpu().numpy()
                tp = torch.sigmoid(m(te_tok, te_rp, te_gp)).cpu().numpy()
                vm = compute_multitask_metrics(tr_y_cpu[val_i], vp, tasks)
                snaps.append((vm["Macro_PR_AUC"] + vm["Macro_ROC_AUC"], vp, tp))
    snaps.sort(key=lambda x: x[0], reverse=True)
    vp = np.mean([x[1] for x in snaps[:3]], axis=0)
    tp = np.mean([x[2] for x in snaps[:3]], axis=0)
    th = find_optimal_thresholds(tr_y_cpu[val_i], vp)
    tm = compute_multitask_metrics(te_y_cpu, tp, tasks, th)
    print(f"{name:20s} | AUC={tm['Macro_ROC_AUC']:.4f} | AUPRC={tm['Macro_PR_AUC']:.4f} | F1={tm['Macro_F1']:.4f} | MCC={tm['Macro_MCC']:.4f}", flush=True)
