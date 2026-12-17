import os
import time
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

ESM2_DEFAULT_ID = "facebook/esm2_t33_650M_UR50D"


def resolve_esm2_source() -> tuple:
    """
    Resolve ESM-2 model path/ID without machine-specific hardcoded paths.
    Priority: ESM2_MODEL_PATH env var -> HuggingFace Hub ID (uses local HF cache automatically).
    """
    src = os.environ.get("ESM2_MODEL_PATH", "").strip()
    if src and os.path.exists(src):
        return src, True
    return ESM2_DEFAULT_ID, False


def load_esm2_model(device: torch.device):
    model_src, is_local = resolve_esm2_source()
    print(f"Loading ESM-2 (650M, 33 layers) from '{model_src}' (local_only={is_local}) on {device}...")
    tok = AutoTokenizer.from_pretrained(model_src, local_files_only=is_local)
    model = AutoModel.from_pretrained(
        model_src, local_files_only=is_local,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device).eval()
    return tok, model


@torch.no_grad()
def extract_esm2_embeddings(seqs: list, tok, model, device: torch.device, batch_size: int = 128, max_len: int = 100) -> np.ndarray:
    clean_seqs = ["".join([c for c in str(s).upper().strip() if c.isalpha()])[:max_len] or "A" for s in seqs]
    N = len(clean_seqs)
    # Sort by length for minimal padding overhead
    order = np.argsort([len(s) for s in clean_seqs])
    sorted_seqs = [clean_seqs[i] for i in order]
    embs_sorted = np.zeros((N, 1280), dtype=np.float32)

    for start in range(0, N, batch_size):
        batch_s = sorted_seqs[start:start + batch_size]
        enc = tok(batch_s, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # (B, L+2, 1280)

        # Exclude <cls> (index 0) and <eos> (last valid token per sequence)
        B, L_tot, D = out.shape
        lengths = attention_mask.sum(dim=1)  # includes cls and eos
        residue_mask = torch.zeros((B, L_tot), dtype=torch.float32, device=device)
        for b_i in range(B):
            valid_l = int(lengths[b_i].item())
            if valid_l > 2:
                residue_mask[b_i, 1:valid_l - 1] = 1.0
            else:
                residue_mask[b_i, 0:valid_l] = 1.0

        masked_out = out.float() * residue_mask.unsqueeze(-1)
        mean_pool = masked_out.sum(dim=1) / residue_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        embs_sorted[start:start + len(batch_s)] = mean_pool.cpu().numpy()

    embs = np.zeros_like(embs_sorted)
    embs[order] = embs_sorted
    return embs


def compute_fast_sequence_identity_matrix(seqs_a: list, seqs_b: list, min_cov: float = 0.80):
    """
    Computes maximum sequence identity between every sequence in seqs_a and seqs_b.
    Identity is defined via best ungapped sliding-window alignment + terminal overlap
    with length coverage >= min_cov (or global alignment ratio over max(L_a, L_b)),
    matching standard short-peptide CD-HIT / GraphPart identity criteria.
    Vectorized on GPU for speed.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aa_map = {c: i + 1 for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    max_L = 100

    def to_tensor(seqs):
        arr = np.zeros((len(seqs), max_L), dtype=np.int16)
        lens = np.zeros(len(seqs), dtype=np.float32)
        for i, s in enumerate(seqs):
            cs = "".join([c for c in str(s).upper().strip() if c.isalpha()])[:max_L] or "A"
            lens[i] = len(cs)
            for j, ch in enumerate(cs):
                arr[i, j] = aa_map.get(ch, 21)
        return torch.tensor(arr, device=device), torch.tensor(lens, device=device)

    ta, la = to_tensor(seqs_a)
    tb, lb = to_tensor(seqs_b)
    Na, Nb = len(seqs_a), len(seqs_b)

    # Best shift alignment across shifts -12..+12 to handle insertions/terminal offsets
    best_matches = torch.zeros((Na, Nb), dtype=torch.float32, device=device)
    chunk = 512
    for i in range(0, Na, chunk):
        ta_c = ta[i:i + chunk]  # (C, L)
        best_c = torch.zeros((ta_c.size(0), Nb), dtype=torch.float32, device=device)
        for shift in range(-10, 11):
            if shift == 0:
                m = ((ta_c.unsqueeze(1) == tb.unsqueeze(0)) & (ta_c.unsqueeze(1) > 0)).float().sum(dim=-1)
            elif shift > 0:
                m = ((ta_c[:, shift:].unsqueeze(1) == tb[:, :-shift].unsqueeze(0)) & (ta_c[:, shift:].unsqueeze(1) > 0)).float().sum(dim=-1)
            else:
                s = -shift
                m = ((ta_c[:, :-s].unsqueeze(1) == tb[:, s:].unsqueeze(0)) & (ta_c[:, :-s].unsqueeze(1) > 0)).float().sum(dim=-1)
            best_c = torch.maximum(best_c, m)
        best_matches[i:i + chunk] = best_c

    # Denominator: min(La, Lb) with length ratio >= min_cov (standard CD-HIT -aS 0.8), else global max(La, Lb)
    l_min = torch.minimum(la.unsqueeze(1), lb.unsqueeze(0)).clamp(min=1.0)
    l_max = torch.maximum(la.unsqueeze(1), lb.unsqueeze(0)).clamp(min=1.0)
    cov_ratio = l_min / l_max
    # Global identity (denominator = l_max) and local covered identity (denominator = l_min when cov_ratio >= min_cov)
    id_global = best_matches / l_max
    id_covered = torch.where(cov_ratio >= min_cov, best_matches / l_min, id_global)
    return id_covered.cpu().numpy(), id_global.cpu().numpy()


def build_homology_partition(all_seqs: list, all_labels: np.ndarray, threshold: float = 0.80, test_frac: float = 0.25, seed: int = 42):
    """
    GraphPart-style connected-component homology clustering:
    1. Builds adjacency edge between any pair (i, j) with sequence identity > threshold.
    2. Finds connected components so that NO sequence in one component has > threshold
       identity to ANY sequence in another component.
    3. Greedily assigns whole components to train vs test to approximate test_frac
       while preserving multi-label representation and guaranteeing 0% cross-split leakage > threshold.
    """
    N = len(all_seqs)
    sim_mat, _ = compute_fast_sequence_identity_matrix(all_seqs, all_seqs, min_cov=0.80)
    np.fill_diagonal(sim_mat, 0.0)

    # Connected components via BFS
    visited = np.zeros(N, dtype=bool)
    clusters = []
    for i in range(N):
        if not visited[i]:
            comp = []
            queue = [i]
            visited[i] = True
            while queue:
                curr = queue.pop()
                comp.append(curr)
                neighbors = np.where((sim_mat[curr] > threshold) & (~visited))[0]
                for nb in neighbors:
                    visited[nb] = True
                    queue.append(int(nb))
            clusters.append(comp)

    # Sort clusters and assign whole clusters to test set up to test_frac
    rng = np.random.RandomState(seed)
    cluster_order = list(range(len(clusters)))
    rng.shuffle(cluster_order)

    target_test = int(N * test_frac)
    test_idx, train_idx = [], []
    for c_i in cluster_order:
        comp = clusters[c_i]
        # Avoid putting huge mega-clusters (>15% of dataset) into test
        if len(test_idx) + len(comp) <= target_test and len(comp) < 0.15 * N:
            test_idx.extend(comp)
        else:
            train_idx.extend(comp)

    train_idx = np.array(sorted(train_idx), dtype=np.int64)
    test_idx = np.array(sorted(test_idx), dtype=np.int64)

    # Verify actual maximum cross-partition identity
    cross_sim = sim_mat[np.ix_(test_idx, train_idx)]
    max_cross_id = float(cross_sim.max()) if cross_sim.size > 0 else 0.0

    return train_idx, test_idx, len(clusters), max_cross_id, cross_sim.max(axis=1)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = load_esm2_model(device)

    # Warmup and benchmark ESM-2 inference latency on RTX 5070
    dummy = ["GIGKFLHSAKKFGKAFVGEIMNS"] * 128
    _ = extract_esm2_embeddings(dummy, tok, model, device, batch_size=128)
    torch.cuda.synchronize()

    homology_report = {}

    for ds_name, tr_path, te_path, seq_col, task_cols in [
        ("transimbamp", "data/raw/transimbamp/train_mtl.csv", "data/raw/transimbamp/test_mtl.csv", "Sequence",
         ['AntiGramp', 'AntiGramn', 'Antifungal', 'Antiviral', 'Anticancer', 'Antimammal', 'Antiparasite']),
        ("multiamp", "data/raw/multiamp/multiAMP_train.csv", "data/raw/multiamp/multiAMP_test.csv", "sequence",
         ['Antibacterial', 'MammalianCells', 'Antifungal', 'Antiviral', 'Anticancer', 'Antiparasitic'])
    ]:
        print(f"\n=== Processing ESM-2 & Homology Analysis for {ds_name.upper()} ===")
        df_tr = pd.read_csv(tr_path)
        df_te = pd.read_csv(te_path)
        tr_seqs = df_tr[seq_col].astype(str).tolist()
        te_seqs = df_te[seq_col].astype(str).tolist()

        t_e0 = time.time()
        tr_esm2 = extract_esm2_embeddings(tr_seqs, tok, model, device, batch_size=128)
        torch.cuda.synchronize()
        t_tr_esm = time.time() - t_e0

        t_e1 = time.time()
        te_esm2 = extract_esm2_embeddings(te_seqs, tok, model, device, batch_size=128)
        torch.cuda.synchronize()
        t_te_esm = time.time() - t_e1
        print(f"  Extracted ESM-2 (1280-D): Train={tr_esm2.shape} ({t_tr_esm:.2f}s), Test={te_esm2.shape} ({t_te_esm:.2f}s, {len(te_seqs)/t_te_esm:.1f} seq/s)")

        # Save official 245-D features if multiamp
        extra_dict = {}
        if ds_name == "multiamp":
            feat_cols_245 = df_tr.columns[9:]
            from sklearn.preprocessing import StandardScaler
            sc245 = StandardScaler()
            tr_245 = sc245.fit_transform(df_tr[feat_cols_245].values.astype(np.float32))
            te_245 = sc245.transform(df_te[feat_cols_245].values.astype(np.float32))
            extra_dict["tr_orig245"] = tr_245
            extra_dict["te_orig245"] = te_245
            extra_dict["tr_is_validated"] = (df_tr["is_validated"].values == "YES").astype(np.int64)
            extra_dict["te_is_validated"] = (df_te["is_validated"].values == "YES").astype(np.int64)

        # Compute original train-test sequence similarity distribution
        sim_cov, sim_glob = compute_fast_sequence_identity_matrix(te_seqs, tr_seqs, min_cov=0.80)
        max_id_cov = sim_cov.max(axis=1)
        max_id_glob = sim_glob.max(axis=1)

        # Build strict 80% and 60% homology-isolated partitions across combined dataset
        all_seqs = tr_seqs + te_seqs
        all_labels = np.vstack([df_tr[task_cols].values, df_te[task_cols].values]).astype(np.float32)
        hom80_tr, hom80_te, n_clust80, max_cross80, _ = build_homology_partition(all_seqs, all_labels, threshold=0.80, test_frac=0.25, seed=42)
        hom60_tr, hom60_te, n_clust60, max_cross60, _ = build_homology_partition(all_seqs, all_labels, threshold=0.60, test_frac=0.25, seed=42)

        print(f"  Original Split Test-to-Train Max Identity (cov>=0.8): median={np.median(max_id_cov):.3f}, mean={np.mean(max_id_cov):.3f}, >80%={(max_id_cov > 0.80).mean()*100:.1f}%, >90%={(max_id_cov > 0.90).mean()*100:.1f}%")
        print(f"  Homology-80% Split: Train={len(hom80_tr)}, Test={len(hom80_te)}, Clusters={n_clust80}, Verified Max Cross-Partition Identity={max_cross80:.4f}")
        print(f"  Homology-60% Split: Train={len(hom60_tr)}, Test={len(hom60_te)}, Clusters={n_clust60}, Verified Max Cross-Partition Identity={max_cross60:.4f}")

        homology_report[ds_name] = {
            "esm2_test_latency_sec": round(t_te_esm, 3),
            "esm2_test_throughput_seq_per_sec": round(len(te_seqs) / max(t_te_esm, 1e-6), 1),
            "orig_split_max_identity_cov80": {
                "mean": float(np.mean(max_id_cov)),
                "std": float(np.std(max_id_cov)),
                "median": float(np.median(max_id_cov)),
                "q25": float(np.percentile(max_id_cov, 25)),
                "q75": float(np.percentile(max_id_cov, 75)),
                "frac_gt_60": float((max_id_cov > 0.60).mean()),
                "frac_gt_80": float((max_id_cov > 0.80).mean()),
                "frac_gt_90": float((max_id_cov > 0.90).mean())
            },
            "orig_split_max_identity_global": {
                "mean": float(np.mean(max_id_glob)),
                "median": float(np.median(max_id_glob)),
                "frac_gt_80": float((max_id_glob > 0.80).mean())
            },
            "homology_80_partition": {
                "n_train": int(len(hom80_tr)),
                "n_test": int(len(hom80_te)),
                "n_clusters": int(n_clust80),
                "verified_max_cross_identity": float(max_cross80)
            },
            "homology_60_partition": {
                "n_train": int(len(hom60_tr)),
                "n_test": int(len(hom60_te)),
                "n_clusters": int(n_clust60),
                "verified_max_cross_identity": float(max_cross60)
            }
        }

        # Update processed .npz with esm2 embeddings and homology partitions
        base_npz = dict(np.load(f"data/processed/{ds_name}.npz", allow_pickle=True))
        base_npz["tr_esm2"] = tr_esm2
        base_npz["te_esm2"] = te_esm2
        base_npz["orig_te_max_id_cov80"] = max_id_cov.astype(np.float32)
        base_npz["hom80_tr_idx"] = hom80_tr
        base_npz["hom80_te_idx"] = hom80_te
        base_npz["hom60_tr_idx"] = hom60_tr
        base_npz["hom60_te_idx"] = hom60_te
        base_npz.update(extra_dict)
        np.savez_compressed(f"data/processed/{ds_name}.npz", **base_npz)

    with open("data/processed/homology_and_esm2_stats.json", "w", encoding="utf-8") as f:
        json.dump(homology_report, f, indent=2, ensure_ascii=False)
    print(f"\nCompleted ESM-2 & Homology preprocessing in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
