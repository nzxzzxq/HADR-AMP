"""
Independent Checkpoint Replay Verification Audit Script.

Intentionally does NOT import src/run_experiments.py so it runs in a clean inference
environment. Enforces strict IEEE-754 FP32 (allow_tf32=False), loads all 10 saved
checkpoints/hadr_amp_{transimbamp,multiamp}_seed*.pt files, replays every Top-3
snapshot on GPU-FP32 (and optionally CPU-FP32), and verifies exact numerical agreement
against:
  1. results/exported_hadr_seed_preds_{dataset}.npz (seed-level & ensemble predictions)
  2. results/interpretability_{dataset}.npz['te_probs_hadr'] (main-table / Brier / Bootstrap probs)
  3. results/all_17_ensemble_probs_{dataset}.npz['HADR-AMP (Full)'] (unified 16-test Holm probs)
  4. results/all_experiments.json['datasets'][dataset]['baselines']['HADR-AMP'] (Table 2 / 3 metrics)
"""
import os
import sys
import json
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

# Strict IEEE-754 FP32 reproducibility settings matching exported checkpoint env_config
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import HADR_AMP
from src.evaluate import compute_multitask_metrics

SEEDS = [42, 1024, 2024, 2025, 2026]


@torch.no_grad()
def replay_single_ckpt(ckpt_path: str, te_raw: np.ndarray, te_esm: np.ndarray, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = HADR_AMP(
        num_tasks=ckpt.get("num_tasks", ckpt["n_tasks"]),
        phys_dim=ckpt["phys_dim"],
        esm_dim=ckpt["esm_dim"],
    ).to(device)
    scale = np.where(ckpt["scaler_scale"] == 0, 1.0, ckpt["scaler_scale"])
    scaled = ((te_raw - ckpt["scaler_mean"]) / scale).astype(np.float32)
    gp_t = torch.tensor(scaled, dtype=torch.float32, device=device)
    esm_t = torch.tensor(te_esm.astype(np.float32), dtype=torch.float32, device=device)
    dummy_tok = torch.zeros((len(te_raw), 100), dtype=torch.long, device=device)
    dummy_rp = torch.zeros((len(te_raw), 100, 8), dtype=torch.float32, device=device)

    snaps = []
    for sd in ckpt["top_k_state_dicts"]:
        sd_dev = {k: v.to(device) for k, v in sd.items()}
        for b in ("mem_phys_raw", "mem_phys_norm", "mem_phys_pre", "mem_esm_raw", "mem_esm_norm", "mem_labels"):
            if b in sd_dev and model._buffers[b].shape != sd_dev[b].shape:
                model.register_buffer(b, torch.empty_like(sd_dev[b], device=device))
        model.load_state_dict(sd_dev, strict=True)
        model.memory_ready = (model.mem_phys_raw.size(0) > 5)
        model.eval()
        fl, _ = model(dummy_tok, dummy_rp, gp_t, esm_emb=esm_t)
        snaps.append(torch.sigmoid(fl).cpu().numpy())
    return np.mean(snaps, axis=0).astype(np.float32), ckpt


def macro_ap(y_true, y_prob):
    return float(np.mean([average_precision_score(y_true[:, t], y_prob[:, t]) for t in range(y_true.shape[1])]))


def macro_auc(y_true, y_prob):
    return float(np.mean([roc_auc_score(y_true[:, t], y_prob[:, t]) for t in range(y_true.shape[1])]))


def main():
    gpu_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        all_exp = json.load(f)

    audit = {
        "strict_fp32": True,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "gpu_device": str(gpu_dev),
        "tolerances": {
            "same_device_gpu_fp32_max_abs_diff": 1e-6,
            "cross_device_cpu_vs_gpu_mean_abs_diff": 1e-4,
            "table_metric_max_abs_diff": 1e-6,
        },
        "datasets": {},
    }

    for ds_name in ["transimbamp", "multiamp"]:
        raw = np.load(f"data/processed/{ds_name}.npz", allow_pickle=True)
        te_raw = raw["te_glob_raw"].astype(np.float32)
        te_esm = raw["te_esm2"].astype(np.float32)
        te_y = raw["te_labels"].astype(np.float32)
        task_cols = [str(x) for x in raw["task_cols"]]

        saved = np.load(f"results/exported_hadr_seed_preds_{ds_name}.npz", allow_pickle=True)
        interp = np.load(f"results/interpretability_{ds_name}.npz", allow_pickle=True)
        c17 = np.load(f"results/all_17_ensemble_probs_{ds_name}.npz", allow_pickle=True)
        exp_hadr = all_exp["datasets"][ds_name]["baselines"]["HADR-AMP"]

        gpu_seed_probs = []
        cpu_seed_probs = []
        per_seed_report = []
        replayed_seed_prs = []
        replayed_seed_aucs = []
        replayed_seed_f1s = []
        replayed_seed_mccs = []

        for s_idx, s in enumerate(SEEDS):
            cp = f"checkpoints/hadr_amp_{ds_name}_seed{s}.pt"
            p_gpu, ckpt = replay_single_ckpt(cp, te_raw, te_esm, gpu_dev)
            p_cpu, _ = replay_single_ckpt(cp, te_raw, te_esm, cpu_dev)
            gpu_seed_probs.append(p_gpu)
            cpu_seed_probs.append(p_cpu)

            p_saved = saved["seed_te_probs"][s_idx]
            diff_gpu = np.abs(p_gpu - p_saved)
            diff_cpu = np.abs(p_cpu - p_saved)

            m = compute_multitask_metrics(te_y, p_gpu, task_cols, thresholds=ckpt["val_thresholds"])
            replayed_seed_prs.append(m["Macro_PR_AUC"])
            replayed_seed_aucs.append(m["Macro_ROC_AUC"])
            replayed_seed_f1s.append(m["Macro_F1"])
            replayed_seed_mccs.append(m["Macro_MCC"])

            per_seed_report.append({
                "seed": s,
                "gpu_vs_saved_max_diff": float(diff_gpu.max()),
                "gpu_vs_saved_mean_diff": float(diff_gpu.mean()),
                "gpu_vs_saved_gt_1e-6": int((diff_gpu > 1e-6).sum()),
                "cpu_vs_saved_max_diff": float(diff_cpu.max()),
                "cpu_vs_saved_mean_diff": float(diff_cpu.mean()),
                "cpu_vs_saved_gt_1e-3": int((diff_cpu > 1e-3).sum()),
                "replayed_gpu_AP": round(macro_ap(te_y, p_gpu), 6),
                "replayed_cpu_AP": round(macro_ap(te_y, p_cpu), 6),
                "saved_AP": round(macro_ap(te_y, p_saved), 6),
            })
            assert diff_gpu.max() <= 1e-6, f"{ds_name} seed {s} GPU replay diff {diff_gpu.max()} > 1e-6"
            assert diff_cpu.mean() <= 1e-4, f"{ds_name} seed {s} CPU mean diff {diff_cpu.mean()} > 1e-4"

        ens_gpu = np.mean(gpu_seed_probs, axis=0).astype(np.float32)
        ens_cpu = np.mean(cpu_seed_probs, axis=0).astype(np.float32)

        diff_interp = float(np.abs(ens_gpu - interp["te_probs_hadr"]).max())
        diff_c17 = float(np.abs(ens_gpu - c17["HADR-AMP (Full)"]).max())
        diff_saved_ens = float(np.abs(ens_gpu - saved["mean_te_probs"]).max())

        assert diff_interp <= 1e-6, f"{ds_name} interp diff {diff_interp}"
        assert diff_c17 <= 1e-6, f"{ds_name} all_17 diff {diff_c17}"
        assert diff_saved_ens <= 1e-6, f"{ds_name} saved_ens diff {diff_saved_ens}"

        pr_diff = abs(float(np.mean(replayed_seed_prs)) - exp_hadr["Macro_PR_AUC"]["mean"])
        auc_diff = abs(float(np.mean(replayed_seed_aucs)) - exp_hadr["Macro_ROC_AUC"]["mean"])
        f1_diff = abs(float(np.mean(replayed_seed_f1s)) - exp_hadr["Macro_F1"]["mean"])
        mcc_diff = abs(float(np.mean(replayed_seed_mccs)) - exp_hadr["Macro_MCC"]["mean"])
        assert max(pr_diff, auc_diff, f1_diff, mcc_diff) <= 1e-6, f"{ds_name} table metric drift!"

        brier_ens = float(np.mean([np.mean((ens_gpu[:, t] - te_y[:, t]) ** 2) for t in range(te_y.shape[1])]))

        ds_audit = {
            "n_seeds": len(SEEDS),
            "top_k_per_seed": 3,
            "seed_mean_Macro_PR_AUC": round(float(np.mean(replayed_seed_prs)), 6),
            "seed_mean_Macro_ROC_AUC": round(float(np.mean(replayed_seed_aucs)), 6),
            "ensemble_gpu_Macro_PR_AUC": round(macro_ap(te_y, ens_gpu), 6),
            "ensemble_cpu_Macro_PR_AUC": round(macro_ap(te_y, ens_cpu), 6),
            "ensemble_gpu_Macro_ROC_AUC": round(macro_auc(te_y, ens_gpu), 6),
            "ensemble_gpu_Macro_Brier": round(brier_ens, 6),
            "ens_vs_interp_max_diff": diff_interp,
            "ens_vs_all17_max_diff": diff_c17,
            "ens_vs_saved_max_diff": diff_saved_ens,
            "table_metric_max_diff": float(max(pr_diff, auc_diff, f1_diff, mcc_diff)),
            "per_seed": per_seed_report,
        }
        audit["datasets"][ds_name] = ds_audit
        print(
            f"[{ds_name.upper()}] PASS | "
            f"5-seed mean PR-AUC={ds_audit['seed_mean_Macro_PR_AUC']:.4f}, "
            f"Ensemble PR-AUC={ds_audit['ensemble_gpu_Macro_PR_AUC']:.5f} (CPU={ds_audit['ensemble_cpu_Macro_PR_AUC']:.5f}), "
            f"Macro-Brier={ds_audit['ensemble_gpu_Macro_Brier']:.5f} | "
            f"max_diff(ckpt vs interp/all17/table)={max(diff_interp, diff_c17, ds_audit['table_metric_max_diff']):.2e}",
            flush=True
        )

    with open("results/checkpoint_replay_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print("\nSaved results/checkpoint_replay_audit.json (ALL CHECKPOINT REPLAY ASSERTIONS PASSED!)")


if __name__ == "__main__":
    main()
