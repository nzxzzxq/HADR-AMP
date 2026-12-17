import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.features import encode_sequence_and_biophysics

os.makedirs("data/processed", exist_ok=True)

def process_dataset(name, train_df, test_df, seq_col, task_cols, max_len=100):
    print(f"Processing {name} (Train={len(train_df)}, Test={len(test_df)}, Tasks={len(task_cols)})...")
    tr_tokens, tr_res_phys, tr_glob_phys = [], [], []
    for s in train_df[seq_col]:
        t, rp, gp = encode_sequence_and_biophysics(s, max_len=max_len)
        tr_tokens.append(t)
        tr_res_phys.append(rp)
        tr_glob_phys.append(gp)
    tr_tokens = np.stack(tr_tokens)
    tr_res_phys = np.stack(tr_res_phys)
    tr_glob_phys = np.stack(tr_glob_phys)
    tr_labels = train_df[task_cols].values.astype(np.float32)

    te_tokens, te_res_phys, te_glob_phys = [], [], []
    for s in test_df[seq_col]:
        t, rp, gp = encode_sequence_and_biophysics(s, max_len=max_len)
        te_tokens.append(t)
        te_res_phys.append(rp)
        te_glob_phys.append(gp)
    te_tokens = np.stack(te_tokens)
    te_res_phys = np.stack(te_res_phys)
    te_glob_phys = np.stack(te_glob_phys)
    te_labels = test_df[task_cols].values.astype(np.float32)

    # Reference full-train StandardScaler & co_mat for dataset summary/visualization only.
    # NOTE: All model training/validation pipelines (src/run_experiments.py, scripts/run_reviewer_supplements.py,
    # scripts/unified_16_holm_bootstrap.py, scripts/cross_dataset_blind_and_export.py) refit StandardScaler
    # and co_mat strictly on each fold's internal training indices from tr_glob_raw / tr_labels (zero val/test leakage).
    scaler = StandardScaler()
    tr_glob_scaled = scaler.fit_transform(tr_glob_phys).astype(np.float32)
    te_glob_scaled = scaler.transform(te_glob_phys).astype(np.float32)

    # Compute conditional label co-occurrence matrix P(T_j = 1 | T_i = 1) on training set
    num_tasks = len(task_cols)
    co_mat = np.zeros((num_tasks, num_tasks), dtype=np.float32)
    for i in range(num_tasks):
        denom = tr_labels[:, i].sum() + 1e-6
        for j in range(num_tasks):
            co_mat[i, j] = (tr_labels[:, i] * tr_labels[:, j]).sum() / denom

    out_path = f"data/processed/{name}.npz"
    np.savez_compressed(
        out_path,
        tr_tokens=tr_tokens,
        tr_res_phys=tr_res_phys,
        tr_glob_phys=tr_glob_scaled,
        tr_glob_raw=tr_glob_phys,
        tr_labels=tr_labels,
        te_tokens=te_tokens,
        te_res_phys=te_res_phys,
        te_glob_phys=te_glob_scaled,
        te_glob_raw=te_glob_phys,
        te_labels=te_labels,
        co_mat=co_mat,
        task_cols=np.array(task_cols)
    )

    # Summary statistics
    tr_lens = [len(str(s).strip()) for s in train_df[seq_col]]
    te_lens = [len(str(s).strip()) for s in test_df[seq_col]]
    stats = {
        "dataset": name,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_total": int(len(train_df) + len(test_df)),
        "num_tasks": num_tasks,
        "tasks": {},
        "train_len_mean": float(np.mean(tr_lens)),
        "train_len_std": float(np.std(tr_lens)),
        "train_len_median": float(np.median(tr_lens)),
        "test_len_mean": float(np.mean(te_lens)),
        "test_len_std": float(np.std(te_lens)),
        "multi_label_count_train": {str(k): int(v) for k, v in zip(*np.unique(tr_labels.sum(axis=1).astype(int), return_counts=True))},
        "multi_label_count_test": {str(k): int(v) for k, v in zip(*np.unique(te_labels.sum(axis=1).astype(int), return_counts=True))},
        "co_occurrence_matrix": co_mat.tolist()
    }
    for idx, t in enumerate(task_cols):
        stats["tasks"][t] = {
            "train_pos": int(tr_labels[:, idx].sum()),
            "train_neg": int(len(tr_labels) - tr_labels[:, idx].sum()),
            "train_ratio": float(tr_labels[:, idx].mean()),
            "test_pos": int(te_labels[:, idx].sum()),
            "test_neg": int(len(te_labels) - te_labels[:, idx].sum()),
            "test_ratio": float(te_labels[:, idx].mean()),
            "imbalance_ratio": float((len(tr_labels) - tr_labels[:, idx].sum()) / max(1, tr_labels[:, idx].sum()))
        }
    return stats

if __name__ == "__main__":
    all_stats = {}

    # 1. TransImbAMP Benchmark (7 Tasks)
    df_tr1 = pd.read_csv("data/raw/transimbamp/train_mtl.csv")
    df_te1 = pd.read_csv("data/raw/transimbamp/test_mtl.csv")
    tasks1 = ['AntiGramp', 'AntiGramn', 'Antifungal', 'Antiviral', 'Anticancer', 'Antimammal', 'Antiparasite']
    all_stats["transimbamp"] = process_dataset("transimbamp", df_tr1, df_te1, "Sequence", tasks1)

    # 2. MultiAMP Benchmark (6 Tasks)
    df_tr2 = pd.read_csv("data/raw/multiamp/multiAMP_train.csv")
    df_te2 = pd.read_csv("data/raw/multiamp/multiAMP_test.csv")
    tasks2 = ['Antibacterial', 'MammalianCells', 'Antifungal', 'Antiviral', 'Anticancer', 'Antiparasitic']
    all_stats["multiamp"] = process_dataset("multiamp", df_tr2, df_te2, "sequence", tasks2)

    with open("data/processed/dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    print("Saved data/processed/dataset_stats.json successfully.")
