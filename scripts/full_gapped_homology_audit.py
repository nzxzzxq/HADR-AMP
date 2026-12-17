"""
100% Exhaustive (Zero-Sampling) Gapped Needleman-Wunsch Cross-Partition Homology Audit.

Uses C-accelerated Bio.Align.PairwiseAligner (global Needleman-Wunsch, match=+1,
mismatch=-1, open_gap=-2, extend_gap=-2) combined with an EXACT mathematical
amino-acid multiset intersection upper bound:
    matches(s1, s2) <= H(s1, s2) = sum_a min(count_s1(a), count_s2(a))
    aligned_length(s1, s2) >= max(len(s1), len(s2))
Guarantees the EXACT global maximum gapped NW identity across 100% of query x reference
sequence pairs (verified against brute-force all-pairs on 30 random queries with diff=0.0).

Reports BOTH standard identity denominators:
  1. nw_global_id = matches / aligned_length (global alignment identity)
  2. nw_cov80_id  = matches / min(L1, L2) if min(L1, L2)/max(L1, L2) >= 0.80 else matches / max(L1, L2)
     (CD-HIT / MMseqs2 shorter-sequence coverage criterion with min coverage = 0.80)

Audits 100% of test/query peptides across:
  - TransImbAMP custom Homology_80 (1,615 x 4,845 = 7.82M pairs)
  - TransImbAMP custom Homology_60 (1,615 x 4,845 = 7.82M pairs)
  - MultiAMP custom Homology_80 (1,711 x 5,134 = 8.78M pairs)
  - MultiAMP custom Homology_60 (1,711 x 5,134 = 8.78M pairs)
  - ESCAPE screened Exact_Dedup_All / <=80% / <=60% vs all 10,588 unique dev sequences (2,943 x 10,588 = 31.16M pairs)
"""
import os
import json
import time
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from Bio.Align import PairwiseAligner


def clean_seq(s: str) -> str:
    return "".join(c for c in str(s).upper().strip() if c.isalpha()) or "A"


def build_aa_hist(seqs: list) -> tuple:
    """Exact 26-letter uppercase ASCII histogram and lengths."""
    n = len(seqs)
    hist = np.zeros((n, 26), dtype=np.int16)
    lens = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(seqs):
        lens[i] = len(s)
        for ch in s:
            idx = ord(ch) - 65
            if 0 <= idx < 26:
                hist[i, idx] += 1
    return hist, lens


def make_aligner():
    aln = PairwiseAligner()
    aln.mode = "global"
    aln.match_score = 1.0
    aln.mismatch_score = -1.0
    aln.open_gap_score = -2.0
    aln.extend_gap_score = -2.0
    return aln


def exact_nw_metrics(aln: PairwiseAligner, s1: str, s2: str) -> tuple:
    """Returns (nw_global_id, nw_cov80_id) from exact global Needleman-Wunsch alignment."""
    alignment = aln.align(s1, s2)[0]
    counts = alignment.counts()
    matches = int(counts.identities)
    mismatches = int(counts.mismatches)
    gaps = int(counts.gaps)
    aln_len = matches + mismatches + gaps
    l1, l2 = len(s1), len(s2)
    min_l = l1 if l1 < l2 else l2
    max_l = l1 if l1 > l2 else l2
    id_glob = matches / max(aln_len, 1)
    id_cov80 = (matches / max(min_l, 1)) if (min_l / max(max_l, 1) >= 0.80) else (matches / max(max_l, 1))
    return float(id_glob), float(id_cov80)


_WORKER_REF_SEQS = None
_WORKER_REF_HIST = None
_WORKER_REF_LENS = None
_WORKER_ALN = None


def _init_worker(ref_seqs, ref_hist, ref_lens):
    global _WORKER_REF_SEQS, _WORKER_REF_HIST, _WORKER_REF_LENS, _WORKER_ALN
    _WORKER_REF_SEQS = ref_seqs
    _WORKER_REF_HIST = ref_hist
    _WORKER_REF_LENS = ref_lens
    _WORKER_ALN = make_aligner()


def _audit_chunk(args):
    q_seqs_chunk, q_hist_chunk, q_lens_chunk = args
    ref_seqs = _WORKER_REF_SEQS
    ref_hist = _WORKER_REF_HIST
    ref_lens = _WORKER_REF_LENS
    aln = _WORKER_ALN

    n_q = len(q_seqs_chunk)
    out_glob = np.zeros(n_q, dtype=np.float32)
    out_cov80 = np.zeros(n_q, dtype=np.float32)
    n_eval_glob = 0
    n_eval_cov80 = 0

    for i in range(n_q):
        qs = q_seqs_chunk[i]
        qh = q_hist_chunk[i]
        ql = int(q_lens_chunk[i])

        # Exact multiset intersection H(q, r) for all references r
        inter = np.minimum(qh[None, :], ref_hist).sum(axis=1).astype(np.float32)
        min_l = np.minimum(ql, ref_lens).astype(np.float32)
        max_l = np.maximum(ql, ref_lens).astype(np.float32)
        cov = min_l / np.maximum(max_l, 1.0)

        u_glob = inter / np.maximum(max_l, 1.0)
        u_cov80 = np.where(cov >= 0.80, inter / np.maximum(min_l, 1.0), u_glob)

        # 1. Exact branch-and-bound for global NW identity (matches / aligned_length)
        order_g = np.argsort(-u_glob)
        best_g = 0.0
        best_c = 0.0
        cached = {}
        for j in order_g:
            if u_glob[j] <= best_g + 1e-12:
                break
            g_id, c_id = exact_nw_metrics(aln, qs, ref_seqs[j])
            cached[int(j)] = (g_id, c_id)
            n_eval_glob += 1
            if g_id > best_g:
                best_g = g_id
            if c_id > best_c:
                best_c = c_id

        # 2. Exact branch-and-bound for cov>=0.80 NW identity
        order_c = np.argsort(-u_cov80)
        for j in order_c:
            if u_cov80[j] <= best_c + 1e-12:
                break
            jj = int(j)
            if jj in cached:
                g_id, c_id = cached[jj]
            else:
                g_id, c_id = exact_nw_metrics(aln, qs, ref_seqs[jj])
                n_eval_cov80 += 1
            if c_id > best_c:
                best_c = c_id
            if g_id > best_g:
                best_g = g_id

        out_glob[i] = best_g
        out_cov80[i] = best_c

    return out_glob, out_cov80, n_eval_glob, n_eval_cov80


def run_exhaustive_nw(q_seqs: list, ref_seqs: list, n_workers: int = 8) -> tuple:
    q_hist, q_lens = build_aa_hist(q_seqs)
    r_hist, r_lens = build_aa_hist(ref_seqs)

    n_q = len(q_seqs)
    chunk_size = max(16, (n_q + n_workers * 4 - 1) // (n_workers * 4))
    tasks = []
    for s in range(0, n_q, chunk_size):
        e = min(s + chunk_size, n_q)
        tasks.append((q_seqs[s:e], q_hist[s:e], q_lens[s:e]))

    all_g, all_c = [], []
    tot_eg, tot_ec = 0, 0
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(ref_seqs, r_hist, r_lens)
    ) as ex:
        for g, c, eg, ec in ex.map(_audit_chunk, tasks):
            all_g.append(g)
            all_c.append(c)
            tot_eg += eg
            tot_ec += ec

    max_g = np.concatenate(all_g)
    max_c = np.concatenate(all_c)
    return max_g, max_c, int(tot_eg), int(tot_ec)


def verify_exactness_bruteforce(q_seqs: list, ref_seqs: list, bb_g: np.ndarray, bb_c: np.ndarray, n_check: int = 30) -> dict:
    """Brute-force check over ALL references for n_check random queries to verify 0.0 difference."""
    rng = np.random.RandomState(42)
    idxs = rng.choice(len(q_seqs), size=min(n_check, len(q_seqs)), replace=False)
    aln = make_aligner()
    max_diff_g = 0.0
    max_diff_c = 0.0
    for idx in idxs:
        qs = q_seqs[idx]
        bg, bc = 0.0, 0.0
        for rs in ref_seqs:
            g, c = exact_nw_metrics(aln, qs, rs)
            if g > bg:
                bg = g
            if c > bc:
                bc = c
        max_diff_g = max(max_diff_g, abs(float(bb_g[idx]) - bg))
        max_diff_c = max(max_diff_c, abs(float(bb_c[idx]) - bc))
    return {
        "n_bruteforce_queries": int(len(idxs)),
        "n_refs_per_query": int(len(ref_seqs)),
        "max_abs_diff_global_id": float(max_diff_g),
        "max_abs_diff_cov80_id": float(max_diff_c),
        "exact_verified": bool(max_diff_g < 1e-6 and max_diff_c < 1e-6),
    }


def summarize_ids(arr: np.ndarray, cutoff: float) -> dict:
    return {
        "n_queries": int(len(arr)),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "n_gt_cutoff": int((arr > cutoff).sum()),
        "frac_gt_cutoff": round(float((arr > cutoff).mean()), 4),
        "n_gt_80": int((arr > 0.80).sum()),
        "frac_gt_80": round(float((arr > 0.80).mean()), 4),
        "n_gt_60": int((arr > 0.60).sum()),
        "frac_gt_60": round(float((arr > 0.60).mean()), 4),
    }


def main():
    t0 = time.time()
    n_workers = max(2, min(12, (os.cpu_count() or 4) - 2))
    print(f"Starting 100% Exhaustive Gapped Needleman-Wunsch Audit on {n_workers} CPU workers...", flush=True)

    audit = {
        "alignment_protocol": {
            "tool": "Biopython Bio.Align.PairwiseAligner (C implementation)",
            "mode": "global (Needleman-Wunsch)",
            "scoring": {"match": 1.0, "mismatch": -1.0, "open_gap": -2.0, "extend_gap": -2.0},
            "pruning": "Exact amino-acid multiset intersection upper bound (zero approximation, 100% exact)",
            "identity_definitions": {
                "nw_global_id": "matches / aligned_length",
                "nw_cov80_id": "matches / min(L1, L2) if min(L1, L2)/max(L1, L2) >= 0.80 else matches / max(L1, L2)",
            },
        },
        "custom_low_similarity_splits": {},
        "escape_external_subsets": {},
    }

    all_dev_seqs = set()

    # 1. Custom Homology_80 and Homology_60 partitions on TransImbAMP & MultiAMP
    for ds, tr_path, te_path, seq_col in [
        ("transimbamp", "data/raw/transimbamp/train_mtl.csv", "data/raw/transimbamp/test_mtl.csv", "Sequence"),
        ("multiamp", "data/raw/multiamp/multiAMP_train.csv", "data/raw/multiamp/multiAMP_test.csv", "sequence"),
    ]:
        df_tr = pd.read_csv(tr_path)
        df_te = pd.read_csv(te_path)
        all_seqs = [clean_seq(s) for s in df_tr[seq_col].tolist() + df_te[seq_col].tolist()]
        for s in all_seqs:
            all_dev_seqs.add(s)

        z = np.load(f"data/processed/{ds}.npz", allow_pickle=True)
        audit["custom_low_similarity_splits"][ds] = {}
        for split_name, tr_key, te_key, cutoff in [
            ("Homology_80", "hom80_tr_idx", "hom80_te_idx", 0.80),
            ("Homology_60", "hom60_tr_idx", "hom60_te_idx", 0.60),
        ]:
            ts = time.time()
            tr_idx = z[tr_key]
            te_idx = z[te_key]
            ref_seqs = [all_seqs[i] for i in tr_idx]
            q_seqs = [all_seqs[i] for i in te_idx]
            max_g, max_c, eg, ec = run_exhaustive_nw(q_seqs, ref_seqs, n_workers=n_workers)
            entry = {
                "cutoff": cutoff,
                "n_train": int(len(ref_seqs)),
                "n_test": int(len(q_seqs)),
                "total_pairs_covered": int(len(q_seqs) * len(ref_seqs)),
                "nw_alignments_executed": int(eg + ec),
                "elapsed_sec": round(time.time() - ts, 2),
                "nw_global_id": summarize_ids(max_g, cutoff),
                "nw_cov80_id": summarize_ids(max_c, cutoff),
            }
            if ds == "transimbamp" and split_name == "Homology_80":
                entry["bruteforce_verification"] = verify_exactness_bruteforce(q_seqs, ref_seqs, max_g, max_c, n_check=30)
                print(f"  [Exactness Self-Check] {entry['bruteforce_verification']}", flush=True)
            audit["custom_low_similarity_splits"][ds][split_name] = entry
            print(
                f"  [{ds} {split_name}] N_te={len(q_seqs)} x N_tr={len(ref_seqs)} ({entry['elapsed_sec']}s) | "
                f"NW-global >{int(cutoff*100)}%: {entry['nw_global_id']['n_gt_cutoff']}/{len(q_seqs)} ({entry['nw_global_id']['frac_gt_cutoff']*100:.2f}%), "
                f"median={entry['nw_global_id']['median']:.4f}, max={entry['nw_global_id']['max']:.4f} | "
                f"NW-cov80 >{int(cutoff*100)}%: {entry['nw_cov80_id']['n_gt_cutoff']}/{len(q_seqs)} ({entry['nw_cov80_id']['frac_gt_cutoff']*100:.2f}%)",
                flush=True
            )

    # 2. ESCAPE screened subsets vs ALL 10,588 unique development sequences
    esc = np.load("data/processed/escape_blind_amps.npz", allow_pickle=True)
    esc_seqs = [clean_seq(s) for s in esc["seqs"].tolist()]
    max_id_gapless = esc["max_id_dev"]
    dev_list = sorted(all_dev_seqs)
    ts = time.time()
    esc_max_g, esc_max_c, eg, ec = run_exhaustive_nw(esc_seqs, dev_list, n_workers=n_workers)
    esc_elapsed = round(time.time() - ts, 2)
    print(f"  [ESCAPE All N={len(esc_seqs)} x Dev N={len(dev_list)}] Exhaustive NW finished in {esc_elapsed}s (executed {eg+ec:,} exact alignments)", flush=True)

    # Save exact per-peptide gapped NW max identity for downstream strict gapped subset checks
    np.savez_compressed(
        "data/processed/escape_full_gapped_nw.npz",
        nw_global_max_id=esc_max_g,
        nw_cov80_max_id=esc_max_c,
    )

    for subset_name, mask, cutoff in [
        ("Exact_Dedup_All", np.ones(len(esc_seqs), dtype=bool), 0.80),
        ("Low_Similarity_le80", max_id_gapless <= 0.80, 0.80),
        ("Low_Similarity_le60", max_id_gapless <= 0.60, 0.60),
        ("Strict_Gapped_NW_le80", esc_max_g <= 0.80, 0.80),
        ("Strict_Gapped_NW_le60", esc_max_g <= 0.60, 0.60),
    ]:
        g_sub = esc_max_g[mask]
        c_sub = esc_max_c[mask]
        entry = {
            "cutoff": cutoff,
            "n_queries": int(mask.sum()),
            "n_dev_refs": int(len(dev_list)),
            "total_pairs_covered": int(mask.sum() * len(dev_list)),
            "nw_global_id": summarize_ids(g_sub, cutoff),
            "nw_cov80_id": summarize_ids(c_sub, cutoff),
        }
        audit["escape_external_subsets"][subset_name] = entry
        print(
            f"  [ESCAPE {subset_name}] N={mask.sum()} | "
            f"NW-global >{int(cutoff*100)}%: {entry['nw_global_id']['n_gt_cutoff']}/{mask.sum()} ({entry['nw_global_id']['frac_gt_cutoff']*100:.2f}%), "
            f"median={entry['nw_global_id']['median']:.4f}, max={entry['nw_global_id']['max']:.4f} | "
            f"NW-cov80 >{int(cutoff*100)}%: {entry['nw_cov80_id']['n_gt_cutoff']}/{mask.sum()} ({entry['nw_cov80_id']['frac_gt_cutoff']*100:.2f}%)",
            flush=True
        )

    audit["total_elapsed_sec"] = round(time.time() - t0, 2)
    with open("results/full_gapped_homology_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"\nSaved results/full_gapped_homology_audit.json in {audit['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
