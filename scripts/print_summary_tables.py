import json

with open("results/all_experiments.json", "r", encoding="utf-8") as f:
    res = json.load(f)

print(f"GPU Device: {res.get('gpu_name', 'CUDA')} | PyTorch: {res.get('torch_version', '')} | Seeds ({res.get('num_seeds', 5)}): {res.get('seeds', [])}")
print("Homology & ESM-2 Metadata:", json.dumps(res.get("homology_and_esm2_meta", {}), indent=2))

for ds in ["transimbamp", "multiamp"]:
    print(f"\n==================== DATASET: {ds.upper()} ====================")
    d = res["datasets"][ds]
    oof = d["cv_5fold"]["oof_overall"]
    print("5-Fold CV OOF Overall (HADR-AMP):", {k: round(oof[k], 4) for k in ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC", "Micro_ROC_AUC", "Micro_PR_AUC", "Hamming_Loss", "LRAP"]})
    for idx, fm in enumerate(d["cv_5fold"]["folds"]):
        print(f"  Fold {idx+1}: AUC={fm['Macro_ROC_AUC']:.4f}, AUPRC={fm['Macro_PR_AUC']:.4f}, F1={fm['Macro_F1']:.4f}, MCC={fm['Macro_MCC']:.4f}, MicroAUC={fm['Micro_ROC_AUC']:.4f}, MicroAUPRC={fm['Micro_PR_AUC']:.4f}, HLoss={fm['Hamming_Loss']:.4f}, LRAP={fm['LRAP']:.4f}")

    print("\n--- Table 2 & 3: Global Metrics (Mean ± Std across 5 Independent Seeds) ---")
    for m, b in d["baselines"].items():
        maj5_str = ""
        if "Major5_Macro_ROC_AUC" in b:
            maj5_str = f" | Major5-AUC={b['Major5_Macro_ROC_AUC']['mean']:.4f}±{b['Major5_Macro_ROC_AUC']['std']:.4f} (AP5={b['Major5_Macro_PR_AUC']['mean']:.4f})"
        print(
            f"{m:24s} | Macro-AUC={b['Macro_ROC_AUC']['mean']:.4f}±{b['Macro_ROC_AUC']['std']:.4f}{maj5_str} "
            f"| Macro-AUPRC={b['Macro_PR_AUC']['mean']:.4f}±{b['Macro_PR_AUC']['std']:.4f} "
            f"| Macro-F1={b['Macro_F1']['mean']:.4f}±{b['Macro_F1']['std']:.4f} "
            f"| Macro-MCC={b['Macro_MCC']['mean']:.4f}±{b['Macro_MCC']['std']:.4f} "
            f"| Micro-AUPRC={b['Micro_PR_AUC']['mean']:.4f}±{b['Micro_PR_AUC']['std']:.4f} "
            f"| HLoss={b['Hamming_Loss']['mean']:.4f}±{b['Hamming_Loss']['std']:.4f} "
            f"| LRAP={b['LRAP']['mean']:.4f}±{b['LRAP']['std']:.4f}"
        )

    print("\n--- Table 9a: Paired Peptide-Row Bootstrap (B=2,000) 95% CIs & Holm-Bonferroni p-values (vs HADR-AMP Full) ---")
    for m, st in d.get("bootstrap_stats_vs_hadr", {}).items():
        print(f"  vs {m:22s}: dAUPRC={st['delta_PR_AUC']:+.4f} {st['ci95_PR_AUC']} (p={st['p_boot_PR_AUC']:.4f}, p_holm={st.get('p_boot_PR_AUC_holm', 0):.4f}) | dAUC={st['delta_ROC_AUC']:+.4f} {st['ci95_ROC_AUC']} (p={st['p_boot_ROC_AUC']:.4f}, p_holm={st.get('p_boot_ROC_AUC_holm', 0):.4f})")

    print("\n--- Table 9b: Paired Peptide-Row Bootstrap (B=2,000) 95% CIs (vs HADR-AMP w/o ICR Parametric) ---")
    for m, st in d.get("bootstrap_stats_vs_hadr_no_icr", {}).items():
        print(f"  vs {m:22s}: dAUPRC={st['delta_PR_AUC']:+.4f} {st['ci95_PR_AUC']} (p={st['p_boot_PR_AUC']:.4f}, p_holm={st.get('p_boot_PR_AUC_holm', 0):.4f}) | dAUC={st['delta_ROC_AUC']:+.4f} {st['ci95_ROC_AUC']} (p={st['p_boot_ROC_AUC']:.4f}, p_holm={st.get('p_boot_ROC_AUC_holm', 0):.4f})")

    print("\n--- Per-Task ROC-AUC, PR-AUC & MCC (5-Seed Mean) ---")
    for t in d["task_cols"]:
        line = f"  {t:15s}: "
        for m in d["baselines"].keys():
            pt = d["baselines"][m]["per_task"][t]
            line += f"{m}=AUC:{pt['ROC_AUC']['mean']:.4f}/AP:{pt['PR_AUC']['mean']:.4f}/MCC:{pt['MCC']['mean']:.4f} | "
        print(line)

    print("\n--- Table 4: Controlled Continuous Biophysical Encoding Study (Q-PLE vs Alternatives, 5 Seeds) ---")
    for k, v in d.get("phys_encoding_study", {}).items():
        pk = v.get("params_K", 0)
        print(f"  {k:34s} (Params={pk:7.2f}K) | Macro-AUC={v['Macro_ROC_AUC']['mean']:.4f}±{v['Macro_ROC_AUC']['std']:.4f} | Macro-AUPRC={v['Macro_PR_AUC']['mean']:.4f}±{v['Macro_PR_AUC']['std']:.4f} | Macro-F1={v['Macro_F1']['mean']:.4f}±{v['Macro_F1']['std']:.4f} | Macro-MCC={v['Macro_MCC']['mean']:.4f}±{v['Macro_MCC']['std']:.4f}")

    print("\n--- Table 5: Controlled Retrieval Manifold & Multi-Label Propagation Study (5 Seeds) ---")
    for k, v in d.get("retrieval_manifold_study", {}).items():
        print(f"  {k:42s} | Macro-AUC={v['Macro_ROC_AUC']['mean']:.4f}±{v['Macro_ROC_AUC']['std']:.4f} | Macro-AUPRC={v['Macro_PR_AUC']['mean']:.4f}±{v['Macro_PR_AUC']['std']:.4f} | Macro-F1={v['Macro_F1']['mean']:.4f}±{v['Macro_F1']['std']:.4f} | Macro-MCC={v['Macro_MCC']['mean']:.4f}±{v['Macro_MCC']['std']:.4f}")

    print("\n--- Table 6: Controlled Homology-Density Gate Arbitration Study (5 Seeds) ---")
    for k, v in d.get("gate_arbitration_study", {}).items():
        print(f"  {k:42s} | Macro-AUC={v['Macro_ROC_AUC']['mean']:.4f}±{v['Macro_ROC_AUC']['std']:.4f} | Macro-AUPRC={v['Macro_PR_AUC']['mean']:.4f}±{v['Macro_PR_AUC']['std']:.4f} | Macro-F1={v['Macro_F1']['mean']:.4f}±{v['Macro_F1']['std']:.4f} | Macro-MCC={v['Macro_MCC']['mean']:.4f}±{v['Macro_MCC']['std']:.4f}")

    print("\n--- Table 7: Clean Decoupled 8-Step Ablation Study (5 Seeds) ---")
    for k, v in d.get("ablations", {}).items():
        print(f"  {k:42s} | Macro-AUC={v['Macro_ROC_AUC']['mean']:.4f}±{v['Macro_ROC_AUC']['std']:.4f} | Macro-AUPRC={v['Macro_PR_AUC']['mean']:.4f}±{v['Macro_PR_AUC']['std']:.4f} | Macro-F1={v['Macro_F1']['mean']:.4f}±{v['Macro_F1']['std']:.4f} | Macro-MCC={v['Macro_MCC']['mean']:.4f}±{v['Macro_MCC']['std']:.4f}")

    print("\n--- Table 8a: 5-Seed Homology-Isolated Generalization Evaluation (Homology-80% & Homology-60% OOD) ---")
    for sp, sp_d in d.get("homology_eval", {}).items():
        print(f"  [{sp}] (Train={sp_d['n_train']}, Test={sp_d['n_test']}):")
        for mk, mv in sp_d["models"].items():
            print(f"    {mk:24s} -> PR-AUC={mv['Macro_PR_AUC']:.4f}±{mv.get('Macro_PR_AUC_std', 0):.4f} | ROC-AUC={mv['Macro_ROC_AUC']:.4f}±{mv.get('Macro_ROC_AUC_std', 0):.4f} | MCC={mv['Macro_MCC']:.4f}±{mv.get('Macro_MCC_std', 0):.4f} | F1={mv['Macro_F1']:.4f}")

    print("\n--- Table 8b: Homology-Regime Stratified Performance across Test-to-Train Max Identity ---")
    for r_name, r_info in d.get("homology_regime_stratified", {}).items():
        print(f"  {r_name:24s} (n={r_info['count']}): {r_info['models']}")

    print("\n--- Table 10a: Peptide Length Stratification Analysis ---")
    for s, s_info in d["length_stratified"].items():
        print(f"  {s} (n={s_info['count']}): {s_info['models']}")

    if d.get("domain_ablation"):
        print("\n--- Table 10b: 5-Domain Biophysical Feature Group Leave-One-Out ---")
        for k, v in d["domain_ablation"].items():
            print(f"  {k:30s}: {v}")

    if d.get("sensitivity"):
        print("\n--- Hyperparameter Sensitivity (Q-PLE Bins B & Retrieval Top-K) ---")
        print("  Q-PLE Bins B:", json.dumps(d["sensitivity"].get("num_bins", {})))
        print("  Retrieval Top-K:", json.dumps(d["sensitivity"].get("top_k", {})))

    if d.get("mutagenesis_study"):
        print("\n--- Table 11a: De Novo In-Silico Deep Mutational Scanning (Real ESM-2 650M + 288-D Biophysical Re-Inference) ---")
        for p in d["mutagenesis_study"].get("parents", []):
            print(f"  Parent {p['parent_id']} (L={p['length']}, WT={p['wt_sequence']}, mu_H={p['wt_mu_H']}, Q={p['wt_net_charge']}) -> WT p(AB)={p['wt_p_AB']:.4f}, WT p(MC)={p['wt_p_MC']:.4f}")
            for tm in p.get("top_detox_mutants", [])[:3]:
                print(f"    -> Mutant {tm['mutation']:6s} ({tm['mutant_seq']}): p(AB)={tm['p_AB']:.4f} ({tm['delta_AB']:+.4f}), p(MC)={tm['p_MC']:.4f} ({tm['delta_MC']:+.4f}), SelectivityGain={tm['selectivity_gain']:+.4f}, mu_H={tm['mu_H']:.4f}, Q={tm['net_Q']}")

    if d.get("efficiency"):
        print("\n--- Table 11b: Computational Efficiency & Stage Breakdown on RTX 5070 Laptop GPU ---")
        for k, v in d["efficiency"].items():
            print(f"  {k:30s}: {v}")
