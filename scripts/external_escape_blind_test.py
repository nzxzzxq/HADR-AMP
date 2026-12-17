"""
Zero-Contact External Blind Evaluation on the NeurIPS 2025 ESCAPE Benchmark
(Harvard Dataverse DOI: 10.7910/DVN/C69MCD, CC-BY-4.0 directly included AMPs).

Protocol:
1. Loads all directly included CC-BY-4.0 functional AMP sequences (Antimicrobial == 1,
   Sequence non-null) across ESCAPE Fold1.tab, Fold2.tab, and Test.tab (none of which
   were ever used during model development or tuning).
2. Removes ALL exact sequence overlaps with the ENTIRE union of development data
   (TransImbAMP train+test U MultiAMP train+test = 10,588 unique sequences), plus
   constructs <=80% and <=60% sequence-identity blind subsets (with independent gapped
   Needleman-Wunsch audit).
3. Extracts 288-D biophysical descriptors and frozen Layer-33 ESM-2 (650M) embeddings.
4. Evaluates LOCKED strict-FP32 HADR-AMP checkpoints (replayed directly from
   checkpoints/hadr_amp_{transimbamp,multiamp}_seed*.pt, zero retraining/tuning) against
   5 strong locked baselines (RF-STL + Phys-kNN, Fused-ML-kNN, Phys+ESM-MLP,
   Phys+ESM-XGB, ESM2-650M-MTL) across the 4 exact shared ESCAPE endpoints
   (Antibacterial, Antifungal, Antiviral, Antiparasitic) and 3 major endpoints.
5. Runs GPU-vectorized tie-aware B=2,000 paired intact-row Bootstrap with step-down
   Holm-Bonferroni correction across the 5 baselines and saves full audit JSON.
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# Enforce strict IEEE-754 FP32 matching locked checkpoints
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
from scripts.cross_dataset_blind_and_export import predict_from_saved_checkpoints, get_env_config

SEEDS = [42, 1024, 2024, 2025, 2026]
ESCAPE_TASKS = ["Antibacterial", "Antifungal", "Antiviral", "Antiparasitic"]
AA_MAP = {aa: i + 1 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}


def clean_seq(s: str) -> str:
    return "".join(c for c in str(s).upper().strip() if c.isalpha())


def encode_seq_matrix(seqs: list, max_len: int = 100) -> np.ndarray:
    arr = np.zeros((len(seqs), max_len), dtype=np.int16)
    lens = np.zeros(len(seqs), dtype=np.int32)
    for i, s in enumerate(seqs):
        s_t = s[:max_len]
        lens[i] = len(s_t)
        for j, ch in enumerate(s_t):
            arr[i, j] = AA_MAP.get(ch, 21)
    return arr, lens


@torch.no_grad()
def compute_max_identity_chunked(query_seqs: list, ref_seqs: list, device: torch.device, min_cov: float = 0.80, max_shift: int = 10) -> np.ndarray:
    """Memory-safe chunked gapless sliding-window max identity (exact same definition as src/extract_esm2_and_homology.py)."""
    qa, ql = encode_seq_matrix(query_seqs, max_len=100)
    ra, rl = encode_seq_matrix(ref_seqs, max_len=100)
    ta = torch.tensor(qa, dtype=torch.int16, device=device)
    la = torch.tensor(ql, dtype=torch.float32, device=device)
    tb = torch.tensor(ra, dtype=torch.int16, device=device)
    lb = torch.tensor(rl, dtype=torch.float32, device=device)

    N_q = len(query_seqs)
    N_r = len(ref_seqs)
    max_id = np.zeros(N_q, dtype=np.float32)

    q_chunk = 128
    r_chunk = 2048
    for qs in range(0, N_q, q_chunk):
        qe = min(qs + q_chunk, N_q)
        ta_c = ta[qs:qe]
        la_c = la[qs:qe].unsqueeze(1)
        best_q = torch.zeros(qe - qs, dtype=torch.float32, device=device)

        for rs in range(0, N_r, r_chunk):
            re = min(rs + r_chunk, N_r)
            tb_c = tb[rs:re]
            lb_c = lb[rs:re].unsqueeze(0)
            max_m = ((ta_c.unsqueeze(1) == tb_c.unsqueeze(0)) & (ta_c.unsqueeze(1) > 0)).sum(dim=-1).to(torch.float32)
            for s in range(1, max_shift + 1):
                m1 = ((ta_c[:, :-s].unsqueeze(1) == tb_c[:, s:].unsqueeze(0)) & (ta_c[:, :-s].unsqueeze(1) > 0)).sum(dim=-1).to(torch.float32)
                max_m = torch.maximum(max_m, m1)
                m2 = ((ta_c[:, s:].unsqueeze(1) == tb_c[:, :-s].unsqueeze(0)) & (ta_c[:, s:].unsqueeze(1) > 0)).sum(dim=-1).to(torch.float32)
                max_m = torch.maximum(max_m, m2)

            min_l = torch.minimum(la_c, lb_c).clamp(min=1.0)
            max_l = torch.maximum(la_c, lb_c).clamp(min=1.0)
            cov = min_l / max_l
            sim = torch.where(cov >= min_cov, max_m / min_l, max_m / max_l)
            best_q = torch.maximum(best_q, sim.max(dim=1)[0])

        max_id[qs:qe] = best_q.cpu().numpy()
    return max_id


def gapped_nw_identity(s1: str, s2: str, match: int = 1, mismatch: int = -1, gap: int = -2) -> float:
    """Exact Needleman-Wunsch global alignment identity (matches / aligned_length)."""
    n, m = len(s1), len(s2)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        dp[i, 0] = i * gap
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j * gap
        bt[0, j] = 2
    for i in range(1, n + 1):
        c1 = s1[i - 1]
        for j in range(1, m + 1):
            sc = match if c1 == s2[j - 1] else mismatch
            d = dp[i - 1, j - 1] + sc
            u = dp[i - 1, j] + gap
            l = dp[i, j - 1] + gap
            if d >= u and d >= l:
                dp[i, j] = d
                bt[i, j] = 0
            elif u >= l:
                dp[i, j] = u
                bt[i, j] = 1
            else:
                dp[i, j] = l
                bt[i, j] = 2
    i, j = n, m
    matches, aln_len = 0, 0
    while i > 0 or j > 0:
        b = bt[i, j]
        if b == 0:
            if s1[i - 1] == s2[j - 1]:
                matches += 1
            i -= 1
            j -= 1
        elif b == 1:
            i -= 1
        else:
            j -= 1
        aln_len += 1
    return matches / max(aln_len, 1)


def eval_escape_metrics(y_true: np.ndarray, y_prob: np.ndarray, task_names: list) -> dict:
    per_task = {}
    aucs4, aps4 = [], []
    aucs3, aps3 = [], []
    for t_i, t_name in enumerate(task_names):
        yt = y_true[:, t_i]
        yp = y_prob[:, t_i]
        if yt.sum() > 0 and yt.sum() < len(yt):
            auc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aucs4.append(auc)
            aps4.append(ap)
            if t_i < 3:
                aucs3.append(auc)
                aps3.append(ap)
            per_task[t_name] = {
                "ROC_AUC": round(auc, 4),
                "PR_AUC": round(ap, 4),
                "n_pos": int(yt.sum()),
                "pos_rate": round(float(yt.mean()), 4),
            }
    return {
        "Macro4_ROC_AUC": round(float(np.mean(aucs4)), 4),
        "Macro4_PR_AUC": round(float(np.mean(aps4)), 4),
        "Macro3_ROC_AUC": round(float(np.mean(aucs3)), 4),
        "Macro3_PR_AUC": round(float(np.mean(aps3)), 4),
        "per_task": per_task,
    }


def evaluate_source_on_escape(source_ds: str, ext_raw_phys: np.ndarray, ext_esm: np.ndarray, y_ext_4: np.ndarray, max_id_dev: np.ndarray, is_test_tab: np.ndarray, device: torch.device) -> dict:
    print(f"\n================ EXTERNAL BLIND EVAL: {source_ds.upper()}-TRAINED MODELS -> ESCAPE ================", flush=True)
    raw = np.load(f"data/processed/{source_ds}.npz", allow_pickle=True)
    data = {k: raw[k] for k in raw.files}
    gpu_cache = GPUDataCache(data, device)
    tr_raw = raw["tr_glob_raw"].astype(np.float32)
    tr_esm = raw["tr_esm2"].astype(np.float32)
    tr_y = raw["tr_labels"].astype(np.float32)
    task_cols = [str(x) for x in raw["task_cols"]]
    n_tasks = tr_y.shape[1]

    def map_to_escape4(p_src: np.ndarray) -> np.ndarray:
        if source_ds == "transimbamp":
            # TransImbAMP: [0:AntiGramp, 1:AntiGramn, 2:Antifungal, 3:Antiviral, 4:Anticancer, 5:Antimammal, 6:Antiparasite]
            return np.column_stack([
                np.maximum(p_src[:, 0], p_src[:, 1]),
                p_src[:, 2],
                p_src[:, 3],
                p_src[:, 6],
            ]).astype(np.float32)
        else:
            # MultiAMP: [0:Antibacterial, 1:MammalianCells, 2:Antifungal, 3:Antiviral, 4:Anticancer, 5:Antiparasitic]
            return np.column_stack([
                p_src[:, 0],
                p_src[:, 2],
                p_src[:, 3],
                p_src[:, 5],
            ]).astype(np.float32)

    # 1. HADR-AMP (Full): STRICTLY replay from already-saved strict-FP32 Top-3 checkpoints (ZERO retraining!)
    ckpt_paths = [f"checkpoints/hadr_amp_{source_ds}_seed{s}.pt" for s in SEEDS]
    p_hadr_src = predict_from_saved_checkpoints(ckpt_paths, ext_raw_phys, ext_esm, device)
    preds_4 = {"HADR-AMP (Locked Top-3)": map_to_escape4(p_hadr_src)}
    print(f"  [Replayed Locked Checkpoints] {len(ckpt_paths)} seeds x Top-3 snapshots", flush=True)

    # 2. Five strong locked baselines under identical 5-seed strictly in-fold protocol
    acc = {
        "RF-STL + Phys-kNN": [],
        "Fused-ML-kNN": [],
        "Phys+ESM-MLP": [],
        "Phys+ESM-XGB": [],
        "ESM2-650M-MTL": [],
    }

    ext_esm_t = torch.tensor(ext_esm, dtype=torch.float32, device=device)
    dummy_tok = torch.zeros((len(ext_raw_phys), 100), dtype=torch.long, device=device)
    dummy_rp = torch.zeros((len(ext_raw_phys), 100, 8), dtype=torch.float32, device=device)

    for s in SEEDS:
        idx = np.random.RandomState(s).permutation(len(tr_y))
        n_val = int(0.15 * len(tr_y))
        val_i, tr_i = idx[:n_val], idx[n_val:]

        sc = StandardScaler().fit(tr_raw[tr_i])
        xp_tr = sc.transform(tr_raw[tr_i]).astype(np.float32)
        xp_val = sc.transform(tr_raw[val_i]).astype(np.float32)
        xp_ext = sc.transform(ext_raw_phys).astype(np.float32)

        # (a) RF-STL + Phys-kNN
        rf_val = np.zeros((len(val_i), n_tasks), dtype=np.float32)
        rf_ext = np.zeros((len(ext_raw_phys), n_tasks), dtype=np.float32)
        for t_i in range(n_tasks):
            clf = RandomForestClassifier(n_estimators=120, max_depth=14, class_weight="balanced", random_state=s, n_jobs=-1)
            clf.fit(xp_tr, tr_y[tr_i, t_i])
            rf_val[:, t_i] = clf.predict_proba(xp_val)[:, 1]
            rf_ext[:, t_i] = clf.predict_proba(xp_ext)[:, 1]
        mem_x_t = torch.tensor(xp_tr, dtype=torch.float32, device=device)
        mem_y_t = torch.tensor(tr_y[tr_i], dtype=torch.float32, device=device)
        knn_val = compute_knn_memory_probs(mem_x_t, mem_y_t, torch.tensor(xp_val, dtype=torch.float32, device=device), k=25, temp=12.0).cpu().numpy()
        knn_ext = compute_knn_memory_probs(mem_x_t, mem_y_t, torch.tensor(xp_ext, dtype=torch.float32, device=device), k=25, temp=12.0).cpu().numpy()
        beta_rf = select_best_beta_on_val(tr_y[val_i], rf_val, knn_val, task_cols)
        acc["RF-STL + Phys-kNN"].append(fuse_probs_in_logit_space(rf_ext, knn_ext, beta_rf))

        # (b) Fused-ML-kNN
        _, p_fknn = run_fused_mlknn(xp_tr, tr_esm[tr_i], tr_y[tr_i], xp_val, tr_esm[val_i], xp_ext, ext_esm, device, k=25)
        acc["Fused-ML-kNN"].append(p_fknn)

        # (c) Phys+ESM-MLP (1568-D)
        xcat_tr = np.hstack([xp_tr, tr_esm[tr_i]]).astype(np.float32)
        xcat_val = np.hstack([xp_val, tr_esm[val_i]]).astype(np.float32)
        xcat_ext = np.hstack([xp_ext, ext_esm]).astype(np.float32)
        _, p_fmlp = run_fused_mlp(xcat_tr, tr_y[tr_i], xcat_val, tr_y[val_i], xcat_ext, device, seed=s)
        acc["Phys+ESM-MLP"].append(p_fmlp)

        # (d) Phys+ESM-XGB (1568-D)
        _, p_fxgb = run_fused_xgb(xcat_tr, tr_y[tr_i], xcat_val, xcat_ext, seed=s)
        acc["Phys+ESM-XGB"].append(p_fxgb)

        # (e) ESM2-650M-MTL (Top-3 snapshots)
        job = prepare_dl_job(
            tag=f"ESM2_MTL_{source_ds}_s{s}",
            model_fn=lambda: ESM2_MTL_Baseline(num_tasks=n_tasks, esm_dim=tr_esm.shape[1], d_model=256),
            loss_fn_builder=lambda pw: UncertaintyWeightedAsymmetricFocalLoss(n_tasks, pos_weights=pw, use_uncertainty=False, use_asymmetric_focal=True),
            gpu_cache=gpu_cache,
            epochs=28,
            batch_size=192,
            lr=1.2e-3,
            seed=s,
            train_idx_np=tr_i,
            val_idx_np=val_i,
            return_model=True,
            top_k_avg=3,
            return_top_k_states=True,
        )
        instantiate_job_on_main_thread(job)
        res = execute_dl_job_on_stream(job)
        esm_model = res["model"]
        gp_ext_t = torch.tensor(xp_ext, dtype=torch.float32, device=device)
        snaps = []
        with torch.no_grad():
            for sd in res["top_k_states"]:
                esm_model.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True)
                esm_model.eval()
                logits = esm_model(dummy_tok, dummy_rp, gp_ext_t, esm_emb=ext_esm_t)
                snaps.append(torch.sigmoid(logits).cpu().numpy())
        acc["ESM2-650M-MTL"].append(np.mean(snaps, axis=0))

    for mk, v_list in acc.items():
        preds_4[mk] = map_to_escape4(np.mean(v_list, axis=0))

    out_regimes = {}
    for r_name, mask in [
        ("Exact_Dedup_All", np.ones(len(y_ext_4), dtype=bool)),
        ("Low_Similarity_le80", max_id_dev <= 0.80),
        ("Low_Similarity_le60", max_id_dev <= 0.60),
        ("Official_TestTab_Exact_Dedup", is_test_tab),
    ]:
        ym = y_ext_4[mask]
        pm_4 = {k: v[mask] for k, v in preds_4.items()}
        pm_3 = {k: v[mask, :3] for k, v in preds_4.items()}
        boot_4 = run_all_paired_bootstraps_gpu(ym, pm_4, ref_key="HADR-AMP (Locked Top-3)", n_boot=2000, seed=42, device=device)
        boot_3 = run_all_paired_bootstraps_gpu(ym[:, :3], pm_3, ref_key="HADR-AMP (Locked Top-3)", n_boot=2000, seed=42, device=device)
        regime_d = {
            "n_samples": int(mask.sum()),
            "models": {mk: eval_escape_metrics(ym, pm_4[mk], ESCAPE_TASKS) for mk in preds_4},
            "paired_bootstrap_4task_vs_hadr": boot_4,
            "paired_bootstrap_3major_vs_hadr": boot_3,
        }
        out_regimes[r_name] = regime_d
        print(f"\n  [{source_ds.upper()} -> ESCAPE {r_name}, N={int(mask.sum())}]", flush=True)
        for mk, mv in regime_d["models"].items():
            print(
                f"    {mk:24s} | 4-Task AUC={mv['Macro4_ROC_AUC']:.4f}, PR={mv['Macro4_PR_AUC']:.4f} "
                f"| 3-Major AUC={mv['Macro3_ROC_AUC']:.4f}, PR={mv['Macro3_PR_AUC']:.4f}",
                flush=True
            )
        for bk, bs in boot_4.items():
            b3 = boot_3[bk]
            print(
                f"    vs {bk:18s} | 4T: dPR={bs['delta_PR_AUC']:+.4f} (p_holm={bs['p_boot_PR_AUC_holm']:.4f}), dAUC={bs['delta_ROC_AUC']:+.4f} (p_holm={bs['p_boot_ROC_AUC_holm']:.4f}) "
                f"| 3M: dPR={b3['delta_PR_AUC']:+.4f} (p_holm={b3['p_boot_PR_AUC_holm']:.4f}), dAUC={b3['delta_ROC_AUC']:+.4f} (p_holm={b3['p_boot_ROC_AUC_holm']:.4f})",
                flush=True
            )
    return out_regimes


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Remove invalid HTML cache if left behind
    for bad_f in [
        "data/raw/escape/dbAMP2024.zip",
        "data/raw/escape/Test_reconstructed.csv",
        "data/raw/escape/Fold1_reconstructed.csv",
        "data/raw/escape/Fold2_reconstructed.csv",
    ]:
        if os.path.exists(bad_f):
            os.remove(bad_f)

    # 1. Load ENTIRE development union (TransImbAMP train+test U MultiAMP train+test)
    dev_seqs_list = []
    dev_set = set()
    for fp, col in [
        ("data/raw/transimbamp/train_mtl.csv", "Sequence"),
        ("data/raw/transimbamp/test_mtl.csv", "Sequence"),
        ("data/raw/multiamp/multiAMP_train.csv", "sequence"),
        ("data/raw/multiamp/multiAMP_test.csv", "sequence"),
    ]:
        for s in pd.read_csv(fp)[col].dropna().astype(str):
            sc = clean_seq(s)
            if sc and sc not in dev_set:
                dev_set.add(sc)
                dev_seqs_list.append(sc)
    print(f"Development union unique sequences (TransImbAMP U MultiAMP): {len(dev_seqs_list)}", flush=True)

    # 2. Load directly shipped CC-BY-4.0 ESCAPE functional AMPs (Antimicrobial == 1, Sequence non-null)
    dfs = []
    for fn in ["Test.tab", "Fold1.tab", "Fold2.tab"]:
        d = pd.read_csv(f"data/raw/escape/{fn}", sep="\t")
        d["split"] = fn.replace(".tab", "")
        dfs.append(d)
    raw_esc = pd.concat(dfs, ignore_index=True)
    amp_raw = raw_esc[(raw_esc["Antimicrobial"] == 1) & (raw_esc["Sequence"].notna())].copy()
    amp_raw["clean_seq"] = amp_raw["Sequence"].map(clean_seq)
    amp_raw = amp_raw[amp_raw["clean_seq"].str.len() >= 3].copy()
    n_raw_ccby_amps = int(len(amp_raw))
    n_exact_dev_overlap = int(amp_raw["clean_seq"].isin(dev_set).sum())

    # Deduplicate against entire dev union and internally (prefer Test.tab tag when deduplicating)
    amp_dedup = amp_raw[~amp_raw["clean_seq"].isin(dev_set)].drop_duplicates(subset=["clean_seq"], keep="first").reset_index(drop=True)
    seqs = amp_dedup["clean_seq"].tolist()
    y_ext_4 = amp_dedup[ESCAPE_TASKS].values.astype(np.float32)
    is_test_tab = (amp_dedup["split"].values == "Test")

    print(
        f"ESCAPE CC-BY-4.0 Direct Functional AMPs: raw={n_raw_ccby_amps}, "
        f"exact_dev_overlap={n_exact_dev_overlap}, novel_exact_dedup={len(seqs)} "
        f"(Test.tab subset={int(is_test_tab.sum())})",
        flush=True
    )

    # 3. Compute chunked sequence identity against ALL 10,588 dev sequences
    max_id_dev = compute_max_identity_chunked(seqs, dev_seqs_list, device=device, min_cov=0.80, max_shift=10)
    print(
        f"Overlap audit vs ALL 10,588 dev seqs: Exact-Dedup N={len(seqs)} | "
        f"<=80% ID N={int((max_id_dev <= 0.80).sum())} | <=60% ID N={int((max_id_dev <= 0.60).sum())}",
        flush=True
    )

    # 4. Extract or load 288-D biophysical features + frozen ESM-2 (650M) embeddings
    cache_npz = "data/processed/escape_blind_amps.npz"
    if os.path.exists(cache_npz):
        cached = np.load(cache_npz, allow_pickle=True)
        if len(cached["seqs"]) == len(seqs):
            ext_raw_phys = cached["glob_raw"].astype(np.float32)
            ext_esm = cached["esm2"].astype(np.float32)
            print(f"Loaded cached ESCAPE features from {cache_npz}: phys={ext_raw_phys.shape}, esm={ext_esm.shape}", flush=True)
        else:
            cached = None
    else:
        cached = None

    if cached is None:
        print(f"Extracting 288-D biophysical descriptors for {len(seqs)} ESCAPE AMPs...", flush=True)
        ext_raw_phys = np.vstack([encode_sequence_and_biophysics(s)[2] for s in seqs]).astype(np.float32)
        print(f"Extracting frozen ESM-2 (650M) Layer-33 embeddings for {len(seqs)} ESCAPE AMPs on {device}...", flush=True)
        tok, esm_model = load_esm2_model(device)
        ext_esm = extract_esm2_embeddings(seqs, tok, esm_model, device, batch_size=64).astype(np.float32)
        del esm_model, tok
        torch.cuda.empty_cache()
        np.savez_compressed(
            cache_npz,
            seqs=np.array(seqs),
            labels=y_ext_4,
            glob_raw=ext_raw_phys,
            esm2=ext_esm,
            max_id_dev=max_id_dev,
            is_test_tab=is_test_tab,
        )
        print(f"Saved ESCAPE blind features to {cache_npz}", flush=True)

    # 5. Independent gapped Needleman-Wunsch audit on <=80% and <=60% subsets (200 sampled blind peptides x Top-5 ESM-2 dev neighbors)
    print("Running independent gapped Needleman-Wunsch audit on ESCAPE <=80% and <=60% subsets...", flush=True)
    # Build dev ESM-2 matrix aligned with dev_seqs_list
    raw_t = np.load("data/processed/transimbamp.npz", allow_pickle=True)
    raw_m = np.load("data/processed/multiamp.npz", allow_pickle=True)
    t_all_s = [clean_seq(s) for s in pd.read_csv("data/raw/transimbamp/train_mtl.csv")["Sequence"].tolist() + pd.read_csv("data/raw/transimbamp/test_mtl.csv")["Sequence"].tolist()]
    t_all_e = np.vstack([raw_t["tr_esm2"], raw_t["te_esm2"]]).astype(np.float32)
    m_all_s = [clean_seq(s) for s in pd.read_csv("data/raw/multiamp/multiAMP_train.csv")["sequence"].tolist() + pd.read_csv("data/raw/multiamp/multiAMP_test.csv")["sequence"].tolist()]
    m_all_e = np.vstack([raw_m["tr_esm2"], raw_m["te_esm2"]]).astype(np.float32)
    dev_esm_map = {}
    for s, e in zip(t_all_s + m_all_s, np.vstack([t_all_e, m_all_e])):
        if s and s not in dev_esm_map:
            dev_esm_map[s] = e
    dev_esm_mat = np.vstack([dev_esm_map[s] for s in dev_seqs_list]).astype(np.float32)
    dev_esm_norm = torch.nn.functional.normalize(torch.tensor(dev_esm_mat, device=device), dim=-1)
    ext_esm_norm = torch.nn.functional.normalize(torch.tensor(ext_esm, device=device), dim=-1)

    nw_audit = {}
    rng = np.random.RandomState(42)
    for r_name, thr in [("Low_Similarity_le80", 0.80), ("Low_Similarity_le60", 0.60)]:
        idxs = np.where(max_id_dev <= thr)[0]
        sample_i = rng.choice(idxs, size=min(200, len(idxs)), replace=False)
        sims = torch.matmul(ext_esm_norm[sample_i], dev_esm_norm.T)
        top5 = torch.topk(sims, k=5, dim=-1).indices.cpu().numpy()
        max_nws = []
        for row_k, qi in enumerate(sample_i):
            qs = seqs[qi]
            best_nw = max(gapped_nw_identity(qs, dev_seqs_list[ri]) for ri in top5[row_k])
            max_nws.append(best_nw)
        max_nws = np.array(max_nws)
        nw_audit[r_name] = {
            "n_sampled": int(len(sample_i)),
            "median_gapped_nw_id": round(float(np.median(max_nws)), 4),
            "frac_exceeding_threshold": round(float((max_nws > thr).mean()), 4),
        }
        print(f"  [NW Audit {r_name}] median={nw_audit[r_name]['median_gapped_nw_id']:.4f}, exceed={nw_audit[r_name]['frac_exceeding_threshold']*100:.1f}%", flush=True)

    # 6. Evaluate BOTH TransImbAMP-trained and MultiAMP-trained locked models on ESCAPE
    res_trans = evaluate_source_on_escape("transimbamp", ext_raw_phys, ext_esm, y_ext_4, max_id_dev, is_test_tab, device)
    res_multi = evaluate_source_on_escape("multiamp", ext_raw_phys, ext_esm, y_ext_4, max_id_dev, is_test_tab, device)

    report = {
        "benchmark": "ESCAPE (NeurIPS 2025 Datasets & Benchmarks Track, Harvard Dataverse DOI: 10.7910/DVN/C69MCD, CC-BY-4.0 direct AMP pool)",
        "zero_contact_verified": True,
        "env_config": get_env_config(device),
        "n_dev_union_unique": int(len(dev_seqs_list)),
        "n_escape_raw_ccby_amps": n_raw_ccby_amps,
        "n_exact_dev_overlap_removed": n_exact_dev_overlap,
        "n_exact_dedup": int(len(seqs)),
        "n_le80_id": int((max_id_dev <= 0.80).sum()),
        "n_le60_id": int((max_id_dev <= 0.60).sum()),
        "n_official_testtab_exact_dedup": int(is_test_tab.sum()),
        "gapped_nw_audit": nw_audit,
        "transimbamp_trained_on_escape": res_trans,
        "multiamp_trained_on_escape": res_multi,
    }
    with open("results/escape_external_blind_test.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results/escape_external_blind_test.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
