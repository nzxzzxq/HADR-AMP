"""
Strictly Nested 5-Fold Cross-Validation for HADR-AMP (Full) under Strict IEEE-754 FP32.
Replaces the earlier non-nested 5-fold CV (which selected checkpoints and thresholds on
the outer fold) without altering any held-out test set metrics or locked checkpoints.
"""
import os
import sys
import json
import time
import numpy as np
import torch

torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.run_experiments import GPUDataCache, run_5fold_cv_hadr

DATASETS = ["transimbamp", "multiamp"]


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Strictly Nested 5-Fold CV on {device} (allow_tf32=False)...", flush=True)

    out = {}
    all_exp_path = "results/all_experiments.json"
    with open(all_exp_path, "r", encoding="utf-8") as f:
        all_exp = json.load(f)

    for ds in DATASETS:
        print(f"\n=== Dataset: {ds} ===", flush=True)
        npz_path = f"data/processed/{ds}.npz"
        data = dict(np.load(npz_path, allow_pickle=True))

        gpu_cache = GPUDataCache(data, device)
        cv_res = run_5fold_cv_hadr(gpu_cache, epochs=28, batch_size=192)
        out[ds] = cv_res

        # Preserve prior non-nested record under legacy key for full auditability, update 5fold_cv
        ds_bucket = all_exp.get("datasets", all_exp)
        ds_key = next((k for k in ds_bucket.keys() if k.lower() == ds.lower()), ds)
        if ds_key not in ds_bucket:
            ds_bucket[ds_key] = {}
        if "5fold_cv_legacy_non_nested" not in ds_bucket[ds_key] and "5fold_cv" in ds_bucket[ds_key]:
            ds_bucket[ds_key]["5fold_cv_legacy_non_nested"] = ds_bucket[ds_key]["5fold_cv"]
        ds_bucket[ds_key]["5fold_cv"] = cv_res

        m = cv_res["fold_mean"]
        s = cv_res["fold_std"]
        oof = cv_res["oof_overall"]
        print(
            f"  [{ds} Nested 5-Fold Summary] Fold Mean±SD: "
            f"AUC={m['Macro_ROC_AUC']:.4f}±{s['Macro_ROC_AUC']:.4f}, "
            f"PR={m['Macro_PR_AUC']:.4f}±{s['Macro_PR_AUC']:.4f}, "
            f"F1={m['Macro_F1']:.4f}±{s['Macro_F1']:.4f}, "
            f"MCC={m['Macro_MCC']:.4f}±{s['Macro_MCC']:.4f}",
            flush=True
        )
        print(
            f"  [{ds} Nested OOF Overall] "
            f"AUC={oof['Macro_ROC_AUC']:.4f}, PR={oof['Macro_PR_AUC']:.4f}, "
            f"F1={oof['Macro_F1']:.4f}, MCC={oof['Macro_MCC']:.4f}, "
            f"Micro-AUC={oof['Micro_ROC_AUC']:.4f}, Micro-PR={oof['Micro_PR_AUC']:.4f}, "
            f"HLoss={oof['Hamming_Loss']:.4f}, LRAP={oof['LRAP']:.4f}",
            flush=True
        )

    os.makedirs("results", exist_ok=True)
    with open("results/nested_5fold_cv_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(all_exp_path, "w", encoding="utf-8") as f:
        json.dump(all_exp, f, indent=2)

    print(f"\nSaved results/nested_5fold_cv_audit.json & synced all_experiments.json in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
