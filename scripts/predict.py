"""
Single-command reproducible inference CLI for HADR-AMP.

Usage examples:
  python scripts/predict.py --dataset transimbamp --seq GIGKFLHSAKKFGKAFVGEIMNS
  python scripts/predict.py --dataset multiamp --fasta my_peptides.fasta --out preds.csv
"""
import os
import sys
import csv
import glob
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import encode_sequence_and_biophysics
from src.extract_esm2_and_homology import load_esm2_model, extract_esm2_embeddings
from src.models import HADR_AMP


def parse_fasta(path: str) -> list:
    records = []
    curr_id, curr_seq = None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if curr_id is not None:
                    records.append((curr_id, "".join(curr_seq)))
                curr_id = line[1:].strip().split()[0]
                curr_seq = []
            else:
                curr_seq.append(line)
        if curr_id is not None:
            records.append((curr_id, "".join(curr_seq)))
    return records


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="HADR-AMP Multi-Label AMP Functional Profiling CLI")
    parser.add_argument("--dataset", choices=["transimbamp", "multiamp"], default="transimbamp")
    parser.add_argument("--seq", type=str, default=None, help="Single peptide sequence")
    parser.add_argument("--fasta", type=str, default=None, help="Input FASTA file")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints", help="Directory containing exported .pt checkpoints")
    parser.add_argument("--out", type=str, default=None, help="Optional CSV output path")
    args = parser.parse_args()

    if not args.seq and not args.fasta:
        parser.error("Provide either --seq <PEPTIDE> or --fasta <PATH>.")

    records = [("query_1", args.seq.strip())] if args.seq else parse_fasta(args.fasta)
    seqs = [r[1] for r in records]

    ckpt_paths = sorted(glob.glob(os.path.join(args.ckpt_dir, f"hadr_amp_{args.dataset}_seed*.pt")))
    if not ckpt_paths:
        raise FileNotFoundError(
            f"No checkpoints found matching '{args.ckpt_dir}/hadr_amp_{args.dataset}_seed*.pt'. "
            "Run `python scripts/cross_dataset_blind_and_export.py` first to export checkpoints."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    print(f"Running HADR-AMP ({args.dataset}, {len(ckpt_paths)}-seed ensemble, strict FP32) on {len(seqs)} sequence(s) using {device}...")

    # 1. Extract 288-D biophysical descriptors
    raw_phys = np.vstack([encode_sequence_and_biophysics(s)[2] for s in seqs]).astype(np.float32)

    # 2. Extract ESM-2 (650M) embeddings
    tok, esm_model = load_esm2_model(device)
    esm_embs = extract_esm2_embeddings(seqs, tok, esm_model, device, batch_size=64)

    # 3. Ensemble inference across exported seeds
    N = len(seqs)
    dummy_tok = torch.zeros((N, 100), dtype=torch.long, device=device)
    dummy_rp = torch.zeros((N, 100, 8), dtype=torch.float32, device=device)
    esm_t = torch.tensor(esm_embs, dtype=torch.float32, device=device)

    all_probs = []
    task_names = None
    for cp in ckpt_paths:
        ckpt = torch.load(cp, map_location=device, weights_only=False)
        task_names = ckpt["task_names"]
        model = HADR_AMP(
            num_tasks=ckpt.get("num_tasks", ckpt["n_tasks"]),
            phys_dim=ckpt["phys_dim"],
            esm_dim=ckpt["esm_dim"]
        ).to(device)
        state_list = ckpt.get("top_k_state_dicts") or [ckpt["model_state_dict"]]
        scaled_phys = (raw_phys - ckpt["scaler_mean"]) / np.where(ckpt["scaler_scale"] == 0, 1.0, ckpt["scaler_scale"])
        gp_t = torch.tensor(scaled_phys.astype(np.float32), dtype=torch.float32, device=device)

        snap_probs = []
        for sd in state_list:
            for buf_name in ("mem_phys_raw", "mem_phys_norm", "mem_phys_pre", "mem_esm_raw", "mem_esm_norm", "mem_labels"):
                if buf_name in sd and model._buffers[buf_name].shape != sd[buf_name].shape:
                    model.register_buffer(buf_name, torch.empty_like(sd[buf_name], device=device))
            model.load_state_dict(sd, strict=True)
            model.memory_ready = (model.mem_phys_raw.size(0) > 5)
            model.eval()
            fl, _ = model(dummy_tok, dummy_rp, gp_t, esm_emb=esm_t)
            snap_probs.append(torch.sigmoid(fl).cpu().numpy())
        all_probs.append(np.mean(snap_probs, axis=0))

    mean_probs = np.mean(all_probs, axis=0)

    # Print and optionally write CSV
    header = ["id", "sequence"] + list(task_names)
    print("\t".join(header))
    rows = []
    for (rid, seq), probs in zip(records, mean_probs):
        row = {"id": rid, "sequence": seq}
        vals = [rid, seq]
        for t_name, p in zip(task_names, probs):
            row[t_name] = f"{p:.4f}"
            vals.append(f"{p:.4f}")
        rows.append(row)
        print("\t".join(vals))

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved predictions to {args.out}")


if __name__ == "__main__":
    main()
