import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    hamming_loss,
    label_ranking_average_precision_score,
    confusion_matrix
)


def find_optimal_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """
    Find optimal probability threshold per task on validation data by maximizing MCC + F1.
    Never uses test data.
    """
    num_tasks = y_true.shape[1]
    thresholds = np.full(num_tasks, 0.5, dtype=np.float32)
    grid = np.linspace(0.10, 0.85, 31)
    for t in range(num_tasks):
        best_score = -2.0
        best_th = 0.5
        yt = y_true[:, t]
        yp = y_prob[:, t]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        for th in grid:
            pred = (yp >= th).astype(int)
            if pred.sum() == 0 or pred.sum() == len(yt):
                continue
            mcc = matthews_corrcoef(yt, pred)
            f1 = f1_score(yt, pred, zero_division=0)
            score = 0.5 * mcc + 0.5 * f1 - 0.04 * abs(th - 0.45)
            if score > best_score:
                best_score = score
                best_th = th
        thresholds[t] = best_th
    return thresholds


def compute_multitask_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                              task_names: list, thresholds: np.ndarray = None,
                              y_pred_override: np.ndarray = None) -> dict:
    """
    Computes comprehensive per-task, macro, micro, and sample-level multi-label metrics.
    When y_pred_override is provided (e.g., strictly nested OOF decisions from per-fold
    inner thresholds), ALL thresholded global and per-task classification metrics use
    y_pred_override consistently.
    """
    num_tasks = y_true.shape[1]
    if thresholds is None:
        thresholds = np.full(num_tasks, 0.5, dtype=np.float32)

    if y_pred_override is not None:
        y_pred = np.asarray(y_pred_override, dtype=int)
        th_report = [None] * num_tasks
    else:
        y_pred = (y_prob >= thresholds.reshape(1, -1)).astype(int)
        th_report = [float(thresholds[t]) for t in range(num_tasks)]

    per_task = {}
    aucs, auprcs, f1s, mccs, sens_list, spec_list = [], [], [], [], [], []

    for t in range(num_tasks):
        yt = y_true[:, t]
        yp = y_prob[:, t]
        yd = y_pred[:, t]

        try:
            auc = float(roc_auc_score(yt, yp))
        except Exception:
            auc = 0.5
        try:
            auprc = float(average_precision_score(yt, yp))
        except Exception:
            auprc = 0.0

        f1 = float(f1_score(yt, yd, zero_division=0))
        mcc = float(matthews_corrcoef(yt, yd)) if len(np.unique(yt)) > 1 else 0.0

        tn, fp, fn, tp = confusion_matrix(yt, yd, labels=[0, 1]).ravel()
        sens = float(tp / max(1, tp + fn))
        spec = float(tn / max(1, tn + fp))

        aucs.append(auc)
        auprcs.append(auprc)
        f1s.append(f1)
        mccs.append(mcc)
        sens_list.append(sens)
        spec_list.append(spec)

        per_task[task_names[t]] = {
            "ROC_AUC": auc,
            "PR_AUC": auprc,
            "F1": f1,
            "MCC": mcc,
            "Sensitivity": sens,
            "Specificity": spec,
            "Threshold": th_report[t] if th_report[t] is not None else "per_fold_inner_locked"
        }

    # Global multi-label metrics
    micro_auc = float(roc_auc_score(y_true.ravel(), y_prob.ravel()))
    micro_auprc = float(average_precision_score(y_true.ravel(), y_prob.ravel()))
    micro_f1 = float(f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0))
    h_loss = float(hamming_loss(y_true, y_pred))
    lrap = float(label_ranking_average_precision_score(y_true, y_prob))

    return {
        "Macro_ROC_AUC": float(np.mean(aucs)),
        "Macro_PR_AUC": float(np.mean(auprcs)),
        "Macro_F1": float(np.mean(f1s)),
        "Macro_MCC": float(np.mean(mccs)),
        "Macro_Sensitivity": float(np.mean(sens_list)),
        "Macro_Specificity": float(np.mean(spec_list)),
        "Micro_ROC_AUC": micro_auc,
        "Micro_PR_AUC": micro_auprc,
        "Micro_F1": micro_f1,
        "Hamming_Loss": h_loss,
        "LRAP": lrap,
        "per_task": per_task
    }
