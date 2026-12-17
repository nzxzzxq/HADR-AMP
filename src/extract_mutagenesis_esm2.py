import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import encode_sequence_and_biophysics, AA_LIST, calc_hydrophobic_moment, CHARGE_PH74, KD_HYDRO
from src.extract_esm2_and_homology import load_esm2_model, extract_esm2_embeddings


def build_saturation_mutagenesis_for_dataset(
    ds_name: str,
    te_csv_path: str,
    npz_path: str,
    seq_col: str,
    ab_cols: list,
    mc_col: str,
    tok,
    esm_model,
    device: torch.device,
    max_parents: int = 4
):
    df_te = pd.read_csv(te_csv_path)
    npz_data = np.load(npz_path, allow_pickle=True)
    scaler = StandardScaler()
    scaler.fit(npz_data["tr_glob_raw"])

    # Filter test peptides that are experimentally positive for BOTH Antibacterial and MammalianCells/Antimammal
    # with typical alpha-helical length 14..28 residues
    ab_mask = np.ones(len(df_te), dtype=bool)
    for c in ab_cols:
        ab_mask = ab_mask & (df_te[c].values == 1)
    mc_mask = (df_te[mc_col].values == 1)

    candidates = []
    for idx in np.where(ab_mask & mc_mask)[0]:
        seq = "".join([c for c in str(df_te.iloc[idx][seq_col]).upper().strip() if c in AA_LIST])
        if 14 <= len(seq) <= 28:
            mu_h = calc_hydrophobic_moment(seq, 100.0)
            net_q = sum(CHARGE_PH74.get(c, 0.0) for c in seq)
            gravy = sum(KD_HYDRO.get(c, 0.0) for c in seq) / len(seq)
            if net_q >= 2.0 and mu_h >= 0.25:
                candidates.append((idx, seq, len(seq), mu_h, net_q, gravy))

    # Sort by hydrophobic moment * net_charge to pick canonical amphipathic dual-active peptides
    candidates.sort(key=lambda x: x[3] * x[4], reverse=True)
    selected = candidates[:max_parents]

    all_mut_seqs = []
    mut_records = []
    parent_info = []

    for p_rank, (te_idx, wt_seq, L, mu_h, net_q, gravy) in enumerate(selected):
        p_id = f"{ds_name}_TE{te_idx}"
        parent_info.append({
            "parent_id": p_id,
            "dataset": ds_name,
            "test_index": int(te_idx),
            "wt_sequence": wt_seq,
            "length": int(L),
            "wt_mu_H": round(float(mu_h), 4),
            "wt_net_charge": round(float(net_q), 2),
            "wt_gravy": round(float(gravy), 4)
        })
        # Include wild-type first (pos = -1)
        wt_offset = len(all_mut_seqs)
        all_mut_seqs.append(wt_seq)
        mut_records.append((p_id, int(te_idx), -1, wt_seq[0], wt_seq[0], wt_seq))

        # Generate all L * 19 single-point substitutions
        for pos in range(L):
            wt_aa = wt_seq[pos]
            for mut_aa in AA_LIST:
                if mut_aa == wt_aa:
                    continue
                m_seq = wt_seq[:pos] + mut_aa + wt_seq[pos + 1:]
                all_mut_seqs.append(m_seq)
                mut_records.append((p_id, int(te_idx), int(pos), wt_aa, mut_aa, m_seq))

    print(f"  [{ds_name}] Selected {len(selected)} dual-active parent peptides -> Generated {len(all_mut_seqs)} de novo single-point mutant sequences.", flush=True)

    # 1. Extract real ESM-2 (650M, Layer 33) evolutionary representations for all mutant sequences
    t0 = time.time()
    mut_esm2 = extract_esm2_embeddings(all_mut_seqs, tok, esm_model, device, batch_size=128)
    torch.cuda.synchronize()
    t_esm = time.time() - t0
    print(f"  [{ds_name}] Real ESM-2 (650M) de novo inference on {len(all_mut_seqs)} mutants completed in {t_esm:.2f}s ({len(all_mut_seqs)/t_esm:.1f} seq/s).", flush=True)

    # 2. Extract 288-D biophysical descriptors and transform with exact training StandardScaler
    t1 = time.time()
    raw_phys_list = []
    macro_props = []
    for s in all_mut_seqs:
        _, _, gp = encode_sequence_and_biophysics(s, max_len=100)
        raw_phys_list.append(gp)
        macro_props.append([
            calc_hydrophobic_moment(s, 100.0),
            sum(CHARGE_PH74.get(c, 0.0) for c in s),
            sum(KD_HYDRO.get(c, 0.0) for c in s) / len(s)
        ])
    mut_glob_raw = np.stack(raw_phys_list).astype(np.float32)
    mut_glob_phys = scaler.transform(mut_glob_raw).astype(np.float32)
    mut_macro = np.array(macro_props, dtype=np.float32)
    print(f"  [{ds_name}] 288-D biophysical extraction & scaling completed in {time.time()-t1:.2f}s.", flush=True)

    return {
        "parent_info": parent_info,
        "mut_records": np.array(mut_records, dtype=object),
        "mut_esm2": mut_esm2,
        "mut_glob_phys": mut_glob_phys,
        "mut_glob_raw": mut_glob_raw,
        "mut_macro": mut_macro
    }


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading cached ESM-2 (650M, 33 layers) on {device} ({torch.cuda.get_device_name(0)}) for De Novo Saturation Mutagenesis...", flush=True)
    tok, esm_model = load_esm2_model(device)

    trans_res = build_saturation_mutagenesis_for_dataset(
        ds_name="transimbamp",
        te_csv_path="data/raw/transimbamp/test_mtl.csv",
        npz_path="data/processed/transimbamp.npz",
        seq_col="Sequence",
        ab_cols=["AntiGramp", "AntiGramn"],
        mc_col="Antimammal",
        tok=tok, esm_model=esm_model, device=device, max_parents=5
    )

    multi_res = build_saturation_mutagenesis_for_dataset(
        ds_name="multiamp",
        te_csv_path="data/raw/multiamp/multiAMP_test.csv",
        npz_path="data/processed/multiamp.npz",
        seq_col="sequence",
        ab_cols=["Antibacterial"],
        mc_col="MammalianCells",
        tok=tok, esm_model=esm_model, device=device, max_parents=5
    )

    np.savez_compressed(
        "data/processed/mutagenesis_library.npz",
        trans_records=trans_res["mut_records"],
        trans_esm2=trans_res["mut_esm2"],
        trans_glob_phys=trans_res["mut_glob_phys"],
        trans_macro=trans_res["mut_macro"],
        multi_records=multi_res["mut_records"],
        multi_esm2=multi_res["mut_esm2"],
        multi_glob_phys=multi_res["mut_glob_phys"],
        multi_macro=multi_res["mut_macro"]
    )
    with open("data/processed/mutagenesis_parents.json", "w", encoding="utf-8") as f:
        json.dump({
            "transimbamp_parents": trans_res["parent_info"],
            "multiamp_parents": multi_res["parent_info"],
            "total_trans_mutants": int(len(trans_res["mut_records"])),
            "total_multi_mutants": int(len(multi_res["mut_records"])),
            "elapsed_sec": round(time.time() - t_start, 2)
        }, f, indent=2, ensure_ascii=False)

    print(f"\nSaved complete De Novo Saturation Mutagenesis library (Total={len(trans_res['mut_records']) + len(multi_res['mut_records'])} sequences with real ESM-2 650M + 288-D features) in {time.time()-t_start:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
