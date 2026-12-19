import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import CHARGE_PH74, AA_LIST, calc_hydrophobic_moment

os.makedirs("figures", exist_ok=True)

# IEEE Double-Column Print Typography (textwidth = 7.16 in; data figs at ~9.2 in -> scale ~0.78x)
# Effective printed sizes: title ~8.8-9.2pt, axis label ~8.2-8.5pt, ticks/legends ~7.4-8.0pt
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10.5
plt.rcParams["axes.titlesize"] = 11.0
plt.rcParams["axes.labelsize"] = 10.2
plt.rcParams["xtick.labelsize"] = 9.5
plt.rcParams["ytick.labelsize"] = 9.5
plt.rcParams["legend.fontsize"] = 9.2

PALETTE = {
    "Phys-kNN": "#9e9ac8",
    "ESM2-kNN": "#74c476",
    "RF-STL": "#6baed6",
    "RF-STL + Phys-kNN": "#54278f",
    "XGB-STL": "#41b6c4",
    "LGBM-CC": "#2ca25f",
    "MLP-Phys-MTL": "#8c96c6",
    "MultiAMP-CNN": "#fd8d3c",
    "BiLSTM-Att-MTL": "#fe9929",
    "TransImb-MTL": "#e6550d",
    "ESM2-650M-MTL": "#2b8cbe",
    "PLM-Phys-CrossAttn": "#08519c",
    "HADR-AMP (w/o ICR)": "#f03b20",
    "HADR-AMP": "#bd0026",
    "HADR-AMP (Full)": "#bd0026",
    "RF-Orig245 (Full-Train)": "#31a354"
}

TASK_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#e377c2", "#d62728", "#17becf"]


def plot_fig1_dataset_analysis():
    print("Generating Figure 1 (Print-Scale): Dataset Characterization & Homology...")
    with open("data/processed/dataset_stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    df_tr = pd.read_csv("data/raw/transimbamp/train_mtl.csv")
    tasks1 = ['AntiGramp', 'AntiGramn', 'Antifungal', 'Antiviral', 'Anticancer', 'Antimammal', 'Antiparasite']
    short_t1 = ['Gram+', 'Gram-', 'Fungal', 'Viral', 'Cancer', 'Mammal', 'Parasite']

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))

    # Panel (A)
    ax = axes[0, 0]
    tr_pos = [stats["transimbamp"]["tasks"][t]["train_pos"] for t in tasks1]
    te_pos = [stats["transimbamp"]["tasks"][t]["test_pos"] for t in tasks1]
    imb = [stats["transimbamp"]["tasks"][t]["imbalance_ratio"] for t in tasks1]
    x = np.arange(len(tasks1))
    w = 0.36
    ax.bar(x - w / 2, tr_pos, width=w, color="#2b5c8f", label="Train Pos. (4,537)")
    ax.bar(x + w / 2, te_pos, width=w, color="#6baed6", label="Test Pos. (1,923)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_t1, rotation=20, ha="right", fontweight="bold")
    ax.set_ylabel("Positive Peptides", fontweight="bold")
    ax.set_title("(A) Class Counts & Imbalance (TransImbAMP)", fontweight="bold", loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(x, imb, color="#d62728", marker="o", ms=5, linewidth=2.0, label="Neg:Pos Ratio")
    ax2.set_ylabel("Neg : Pos Ratio", color="#d62728", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    for i, v in enumerate(imb):
        y_off = 2.0 if i < 5 else 2.2
        ax2.annotate(f"{v:.1f}", (x[i], imb[i] + y_off), color="#d62728", fontsize=9.0, ha="center", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax2.set_ylim(0, 42)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, fontsize=9.0)

    # Panel (B)
    ax = axes[0, 1]
    co_mat = np.array(stats["transimbamp"]["co_occurrence_matrix"])
    im = ax.imshow(co_mat, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(short_t1)))
    ax.set_yticks(np.arange(len(short_t1)))
    ax.set_xticklabels(short_t1, rotation=24, ha="right", fontweight="bold")
    ax.set_yticklabels(short_t1, fontweight="bold")
    ax.set_xlabel("Target Task $T_j$", fontweight="bold")
    ax.set_ylabel("Source Task $T_i$", fontweight="bold")
    ax.set_title("(B) Label Co-occurrence $P(T_j=1 \\mid T_i=1)$", fontweight="bold", loc="left")
    for i in range(len(short_t1)):
        for j in range(len(short_t1)):
            val = co_mat[i, j]
            c = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=c, fontsize=9.0, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel (C)
    ax = axes[1, 0]
    groups_data = {
        "Antibac.\n(Mam=0)": [],
        "Host-Active\n(Mam+)": [],
        "Antiviral\n(AV+)": [],
        "Anticancer\n(AC+)": []
    }
    for _, row in df_tr.iterrows():
        seq = str(row["Sequence"]).strip().upper()
        mu = calc_hydrophobic_moment(seq, 100.0)
        if row["Antimammal"] == 1:
            groups_data["Host-Active\n(Mam+)"].append(mu)
        elif (row["AntiGramp"] == 1 or row["AntiGramn"] == 1) and row["Antimammal"] == 0:
            groups_data["Antibac.\n(Mam=0)"].append(mu)
        if row["Antiviral"] == 1:
            groups_data["Antiviral\n(AV+)"].append(mu)
        if row["Anticancer"] == 1:
            groups_data["Anticancer\n(AC+)"].append(mu)

    g_names = list(groups_data.keys())
    mu_lists = [groups_data[g] for g in g_names]
    parts = ax.violinplot(mu_lists, positions=np.arange(len(g_names)), showmeans=True, showmedians=True)
    for pc, col in zip(parts["bodies"], ["#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]):
        pc.set_facecolor(col)
        pc.set_alpha(0.65)
    ax.set_xticks(np.arange(len(g_names)))
    ax.set_xticklabels(g_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Helical Hydrophobic Moment ($\\mu_H$)", fontweight="bold")
    ax.set_title("(C) Hydrophobic Moment Across Classes", fontweight="bold", loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (D)
    ax = axes[1, 1]
    raw1 = np.load("data/processed/transimbamp.npz", allow_pickle=True)
    raw2 = np.load("data/processed/multiamp.npz", allow_pickle=True)
    id1 = raw1["orig_te_max_id_cov80"]
    id2 = raw2["orig_te_max_id_cov80"]
    bins = np.linspace(0.2, 1.0, 17)
    ax.hist(id1, bins=bins, alpha=0.65, color="#1f77b4",
            label=f"TransImb (med {np.median(id1):.2f}, >80%: {(id1>0.8).mean()*100:.1f}%)", density=True)
    ax.hist(id2, bins=bins, alpha=0.65, color="#ff7f0e",
            label=f"MultiAMP (med {np.median(id2):.2f}, >80%: {(id2>0.8).mean()*100:.1f}%)", density=True)
    ax.axvline(0.80, color="#d62728", linestyle="--", lw=1.8, label="80% Cutoff")
    ax.axvline(0.60, color="#2ca02c", linestyle=":", lw=1.8, label="60% Cutoff")
    ax.set_xlabel("Max Test-to-Train Identity (cov $\\geq 80\\%$)", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_title("(D) Test-to-Train Identity Distribution", fontweight="bold", loc="left")
    ax.legend(frameon=True, fontsize=9.0, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=1.0)
    plt.savefig("figures/fig1_dataset_analysis.png", bbox_inches="tight")
    plt.savefig("figures/fig1_dataset_analysis.pdf", bbox_inches="tight")
    plt.close()


def plot_fig2_architecture():
    """True 1:1 IEEE double-column (7.16 x 3.85 in) architecture diagram: ALL text 7.2-9.5pt printed!"""
    print("Generating Figure 2 (1:1 IEEE Print-Scale 7.16 in): HADR-AMP Architecture...")
    from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(7.16, 3.92))
    ax.set_xlim(0, 7.16)
    ax.set_ylim(0, 3.92)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    C_SLATE = "#0F172A"
    C_MUTED = "#475569"
    C_LINE  = "#334155"
    C_PHYS_D, C_PHYS_BG, C_PHYS_E = "#C2410C", "#FFF7ED", "#FDBA74"
    C_ESM_D,  C_ESM_BG,  C_ESM_E  = "#1D4ED8", "#EFF6FF", "#93C5FD"
    C_ICR_D,  C_ICR_BG,  C_ICR_E  = "#0F766E", "#F0FDFA", "#5EEAD4"
    C_CTX_D,  C_CTX_BG,  C_CTX_E  = "#4338CA", "#EEF2FF", "#A5B4FC"
    C_GATE_D, C_GATE_BG, C_GATE_E = "#B91C1C", "#FEF2F2", "#FCA5A5"
    C_OUT_D,  C_OUT_BG,  C_OUT_E  = "#0E7490", "#ECFEFF", "#67E8F9"
    C_LOSS_D, C_LOSS_BG, C_LOSS_E = "#92400E", "#FFFBEB", "#F59E0B"

    def rbox(x, y, w, h, fc="white", ec="#94A3B8", lw=1.0, r=0.06, ls="-", zorder=2):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
        ax.add_patch(p)
        return p

    def card(x, y, w, h, title, hc, bg, ec, hh=0.22, fs=7.8, zorder=2):
        rbox(x, y, w, h, fc=bg, ec=ec, lw=1.1, r=0.07, zorder=zorder)
        rbox(x + 0.03, y + h - hh - 0.03, w - 0.06, hh, fc=hc, ec="none", lw=0, r=0.05, zorder=zorder + 1)
        ax.text(x + w / 2, y + h - hh / 2 - 0.03, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color="white", zorder=zorder + 2)

    def arr(x1, y1, x2, y2, col=C_LINE, lw=1.2, ls="-", zorder=6):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.2,head_width=2.4",
                            color=col, linewidth=lw, linestyle=ls, zorder=zorder)
        ax.add_patch(a)

    def ortho(pts, col=C_LINE, lw=1.2, ls="-", zorder=6):
        if len(pts) > 2:
            ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                    color=col, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
        arr(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], col=col, lw=lw, ls=ls, zorder=zorder)

    # Top Stage Banners (y = 3.72)
    stages = [
        (0.05, 2.02, "(a) Dual-Stream Encoding", "#1E293B"),
        (2.22, 1.88, "(b) Retrieval & Refinement", C_ICR_D),
        (4.26, 1.48, "(c) PA-HD-Gate", C_GATE_D),
        (5.88, 1.23, "(d) Output", C_OUT_D),
    ]
    for sx, sw, slabel, scol in stages:
        ax.text(sx + sw / 2, 3.76, slabel, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=scol)
        ax.plot([sx, sx + sw], [3.63, 3.63], color=scol, lw=1.0, alpha=0.45)
        rbox(sx, 0.88, sw, 2.68, fc="#FAFCFF", ec="#E2E8F0", lw=0.7, r=0.08, zorder=0)

    # --- STAGE (a): Input + 1A QPBE + 1B Frozen ESM-2 ---
    # Query peptide box (left)
    rbox(0.11, 1.38, 0.72, 1.68, fc="white", ec="#64748B", lw=1.0, r=0.06, zorder=2)
    rbox(0.14, 2.81, 0.66, 0.22, fc="#334155", ec="none", r=0.04, zorder=3)
    ax.text(0.47, 2.92, "Query $q$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white", zorder=4)
    ax.text(0.47, 2.61, "$S=(a_1..a_L)$", ha="center", va="center", fontsize=7.2, color=C_SLATE, zorder=4)
    rbox(0.14, 2.05, 0.66, 0.42, fc=C_PHYS_BG, ec=C_PHYS_E, lw=0.8, r=0.04, zorder=3)
    ax.text(0.47, 2.33, "$\\mathbf{x}_{\\mathrm{phys}}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_PHYS_D, zorder=4)
    ax.text(0.47, 2.15, "288-D Phys.", ha="center", va="center", fontsize=7.1, color=C_MUTED, zorder=4)
    rbox(0.15, 1.48, 0.64, 0.44, fc=C_ESM_BG, ec=C_ESM_E, lw=0.8, r=0.04, zorder=3)
    ax.text(0.47, 1.77, "Raw Seq.", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_ESM_D, zorder=4)
    ax.text(0.47, 1.59, "$L \\leq 100$", ha="center", va="center", fontsize=7.1, color=C_MUTED, zorder=4)

    # 1A: QPBE Biophysical Stream (top right of Stage a)
    card(0.97, 2.28, 1.04, 1.20, "1A. QPBE Stream", C_PHYS_D, C_PHYS_BG, C_PHYS_E, hh=0.22, fs=7.6)
    ax.text(1.49, 3.04, "In-fold $B=8$ bins", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_PHYS_D, zorder=4)
    ax.text(1.49, 2.84, "$[\\mathbf{x}_{\\mathrm{phys}}\\,\\Vert\\,\\mathbf{E}] \\in \\mathbb{R}^{2592}$", ha="center", va="center", fontsize=7.1, color=C_SLATE, zorder=4)
    rbox(1.04, 2.36, 0.90, 0.34, fc="white", ec=C_PHYS_D, lw=0.9, r=0.05, zorder=3)
    ax.text(1.49, 2.58, "Res. SiLU Enc.", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_SLATE, zorder=4)
    ax.text(1.49, 2.43, "$\\mathbf{h}_{\\mathrm{phys}} \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_PHYS_D, zorder=4)

    # 1B: Frozen ESM-2 Stream (bottom right of Stage a)
    card(0.97, 0.96, 1.04, 1.20, "1B. Frozen ESM-2", C_ESM_D, C_ESM_BG, C_ESM_E, hh=0.22, fs=7.6)
    ax.text(1.49, 1.73, "650M (33L, frozen)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_ESM_D, zorder=4)
    ax.text(1.49, 1.53, "Mean Pool $\\mathbb{R}^{1280}$", ha="center", va="center", fontsize=7.1, color=C_SLATE, zorder=4)
    rbox(1.04, 1.04, 0.90, 0.35, fc="white", ec=C_ESM_D, lw=0.9, r=0.05, zorder=3)
    ax.text(1.49, 1.27, "LN-SiLU Proj.", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_SLATE, zorder=4)
    ax.text(1.49, 1.12, "$\\mathbf{h}_{\\mathrm{esm}} \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_ESM_D, zorder=4)

    ortho([(0.83, 2.26), (0.89, 2.26), (0.89, 2.86), (0.97, 2.86)], col=C_PHYS_D)
    ortho([(0.83, 1.70), (0.89, 1.70), (0.89, 1.54), (0.97, 1.54)], col=C_ESM_D)

    # Slim Dual-Stream Bus between Stage a & b
    rbox(2.08, 1.28, 0.10, 1.88, fc="#E2E8F0", ec="#64748B", lw=0.8, r=0.03, zorder=3)
    arr(2.01, 2.82, 2.08, 2.82, col=C_PHYS_D)
    arr(2.01, 1.52, 2.08, 1.52, col=C_ESM_D)

    # --- STAGE (b): Module 2 (DM-ICR) + Module 3 (Parametric & Context) ---
    card(2.28, 2.06, 1.76, 1.42, "2. Four-Kernel DM-ICR", C_ICR_D, C_ICR_BG, C_ICR_E, hh=0.22, fs=7.8)
    # Left mini box: Support Bank
    rbox(2.34, 2.15, 0.68, 1.04, fc="white", ec=C_ICR_D, lw=0.85, r=0.05, zorder=3)
    ax.text(2.68, 3.04, "Support $\\mathcal{M}_{\\mathrm{tr}}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_ICR_D, zorder=4)
    ax.text(2.68, 2.82, "Strictly\nin-fold", ha="center", va="center", fontsize=7.0, color=C_MUTED, zorder=4)
    rbox(2.38, 2.20, 0.60, 0.42, fc="#FEF2F2", ec="#FCA5A5", lw=0.75, ls="--", r=0.04, zorder=4)
    ax.text(2.68, 2.41, "LOO + 15%\nHom. Drop", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_GATE_D, zorder=5)

    # Right: 4 kernel pills
    k_items = [
        ("$K_1$ Fine-Phys (15)",   C_PHYS_D, "#FFF7ED"),
        ("$K_2$ Broad-Phys (32)",  "#B45309", "#FFFBEB"),
        ("$K_3$ Joint (25)",       C_ICR_D,  "#ECFDF5"),
        ("$K_4$ Evol-ESM2 (25)",   C_ESM_D,  "#EFF6FF"),
    ]
    for idx, (ktxt, kc, kbg) in enumerate(k_items):
        ky = 2.98 - idx * 0.255
        rbox(3.06, ky, 0.94, 0.21, fc=kbg, ec=kc, lw=0.8, r=0.04, zorder=3)
        ax.text(3.53, ky + 0.105, ktxt, ha="center", va="center", fontsize=7.1, fontweight="bold", color=kc, zorder=4)

    # Module 3: Parametric Fusion + Context Refine + Heads
    card(2.28, 0.96, 1.76, 0.92, "3. Fusion & Context Heads", C_CTX_D, C_CTX_BG, C_CTX_E, hh=0.22, fs=7.6)
    rbox(2.34, 1.03, 0.72, 0.55, fc="white", ec=C_CTX_E, lw=0.85, r=0.05, zorder=3)
    ax.text(2.70, 1.43, "Fusion $\\mathbf{z}_{\\mathrm{param}}$", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_CTX_D, zorder=4)
    ax.text(2.70, 1.18, "$+0.35\\,\\mathrm{MLP}_{\\mathrm{ctx}}$", ha="center", va="center", fontsize=7.1, color=C_SLATE, zorder=4)

    rbox(3.22, 1.03, 0.76, 0.55, fc="white", ec=C_CTX_D, lw=0.9, r=0.05, zorder=3)
    ax.text(3.60, 1.43, "$T$ Task Heads", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_CTX_D, zorder=4)
    ax.text(3.60, 1.18, "$\\ell_{\\mathrm{param}}(q)$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_SLATE, zorder=4)

    arr(3.06, 1.31, 3.22, 1.31, col=C_CTX_D)
    # Bus -> Stage b
    arr(2.18, 2.78, 2.28, 2.78, col=C_ICR_D)
    arr(2.18, 1.38, 2.28, 1.38, col=C_CTX_D)
    # DM-ICR -> Module 3 top border cleanly (ZERO crossing over header text!)
    arr(2.70, 2.06, 2.70, 1.88, col=C_ICR_D)
    ax.text(3.28, 1.97, "$[\\mathbf{p}_{1..4}\\Vert\\mathbf{d}_{\\mathrm{stat}}]$", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C_ICR_D, zorder=7)

    # --- STAGE (c): PA-HD-Gate ---
    card(4.32, 0.96, 1.36, 2.52, "4. PA-HD-Gate", C_GATE_D, C_GATE_BG, C_GATE_E, hh=0.22, fs=7.8)
    # Top: Density Controller
    rbox(4.39, 2.22, 1.22, 0.96, fc="white", ec=C_GATE_E, lw=0.9, r=0.05, zorder=3)
    ax.text(5.00, 3.04, "Density Gate $\\mathbf{W}_{q,t}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_GATE_D, zorder=4)
    ax.text(5.00, 2.76, "Prior $\\mathbf{w}_{\\mathrm{base}}$ + Resid.", ha="center", va="center", fontsize=7.1, color=C_SLATE, zorder=4)
    ax.text(5.00, 2.53, "+ OOD Shift $\\delta_{\\mathrm{dens}}$", ha="center", va="center", fontsize=7.1, color=C_GATE_D, zorder=4)
    ax.text(5.00, 2.33, "Low $s_{\\max} \\Rightarrow$ Param $\\uparrow$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_MUTED, zorder=4)

    # Bottom: Weighted Logit Sum
    rbox(4.39, 1.06, 1.22, 0.96, fc="white", ec=C_GATE_D, lw=0.95, r=0.05, zorder=3)
    ax.text(5.00, 1.87, "Logit Arbitration", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_GATE_D, zorder=4)
    ax.add_patch(Circle((4.90, 1.48), 0.14, facecolor="#FEF2F2", edgecolor=C_GATE_D, lw=1.2, zorder=5))
    ax.text(4.90, 1.48, "$\\sum$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_GATE_D, zorder=6)
    ax.text(4.56, 1.62, "$\\ell_{\\mathrm{ret}}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_ICR_D, zorder=5)
    ax.text(4.56, 1.32, "$\\ell_{\\mathrm{param}}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_CTX_D, zorder=5)
    ax.text(5.34, 1.48, "$\\ell_{\\mathrm{final}}$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_GATE_D, zorder=5)
    arr(4.68, 1.58, 4.77, 1.52, col=C_ICR_D, lw=1.0)
    arr(4.68, 1.36, 4.77, 1.44, col=C_CTX_D, lw=1.0)
    arr(5.04, 1.48, 5.18, 1.48, col=C_GATE_D, lw=1.1)
    ax.text(5.00, 1.16, "$W_0\\ell_{\\mathrm{param}}+\\sum W_m\\ell_{\\mathrm{ret}}^{(m)}$",
            ha="center", va="center", fontsize=7.0, color=C_SLATE, zorder=5)
    arr(5.00, 2.22, 5.00, 2.02, col=C_GATE_D)

    # Arrows Stage b -> Stage c
    arr(4.04, 2.74, 4.39, 2.74, col=C_ICR_D)
    ax.text(4.19, 2.86, "$\\mathbf{d}_{\\mathrm{stat}}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_ICR_D, zorder=7)
    ortho([(4.04, 2.30), (4.18, 2.30), (4.18, 1.62), (4.39, 1.62)], col=C_ICR_D)
    arr(4.04, 1.32, 4.39, 1.32, col=C_CTX_D)

    # --- STAGE (d): Calibrated Output ---
    card(5.94, 0.96, 1.11, 2.52, "Multi-Label $\\hat{\\mathbf{y}}$", C_OUT_D, C_OUT_BG, C_OUT_E, hh=0.22, fs=7.8)
    ax.text(6.495, 3.07, "$\\hat{y}_t = \\sigma(\\ell_{\\mathrm{final},t})$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_OUT_D, zorder=4)

    # Crisp 5-bar mini functional spectrum
    mini_tasks = [("Gram+", 0.89, C_OUT_D), ("Gram-", 0.82, C_OUT_D), ("Fungal", 0.29, "#64748B"),
                  ("Viral", 0.18, "#64748B"), ("Host", 0.11, "#DC2626")]
    bx0, bmax = 6.38, 0.60
    for idx, (tn, tv, tc) in enumerate(mini_tasks):
        ty = 2.82 - idx * 0.24
        ax.text(bx0 - 0.04, ty, tn, ha="right", va="center", fontsize=7.0,
                fontweight="bold" if (tv > 0.5 or tn == "Host") else "normal", color=tc, zorder=4)
        rbox(bx0, ty - 0.055, bmax, 0.11, fc="#F1F5F9", ec="none", r=0.02, zorder=4)
        rbox(bx0, ty - 0.055, bmax * tv, 0.11, fc=tc, ec="none", r=0.02, zorder=5)
    ax.plot([bx0 + bmax * 0.5, bx0 + bmax * 0.5], [1.76, 2.92], color="#F59E0B", lw=0.9, ls="--", zorder=6)
    ax.text(bx0 + bmax * 0.5, 1.66, "in-fold $\\tau_t^*$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#B45309", zorder=6)

    rbox(6.00, 1.04, 0.99, 0.50, fc="white", ec="#94A3B8", lw=0.8, r=0.05, zorder=3)
    ax.text(6.495, 1.38, "Screening & Audits", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_SLATE, zorder=4)
    ax.text(6.495, 1.17, "NW $\\leq 60\\%$, Mutag.", ha="center", va="center", fontsize=7.0, color=C_MUTED, zorder=4)

    ortho([(5.68, 1.48), (5.80, 1.48), (5.80, 2.28), (5.94, 2.28)], col=C_GATE_D)

    # --- BOTTOM RAIL: TRAINING ONLY DUAL-SUPERVISED UW-AFL + FP32 ---
    rbox(0.05, 0.10, 2.02, 0.62, fc="#F8FAFC", ec="#CBD5E1", lw=0.85, r=0.06, zorder=2)
    ax.text(1.06, 0.55, "Strict Reproducibility", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_SLATE, zorder=3)
    ax.text(1.06, 0.28, "IEEE-754 FP32 (no TF32)\nGPU Replay Diff = $0.00$", ha="center", va="center", fontsize=7.2, color=C_MUTED, zorder=3)

    rbox(2.22, 0.10, 4.89, 0.62, fc=C_LOSS_BG, ec=C_LOSS_E, lw=1.1, ls="--", r=0.06, zorder=2)
    rbox(2.30, 0.45, 0.96, 0.20, fc=C_LOSS_D, ec="none", r=0.04, zorder=3)
    ax.text(2.78, 0.55, "TRAINING ONLY", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white", zorder=4)
    ax.text(3.34, 0.55, "Dual-Supervised UW-AFL ($\\gamma_+=0.25, \\gamma_-=1.25$, Rank 0.15)",
            ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_LOSS_D, zorder=4)
    ax.text(4.66, 0.25, "$\\mathcal{L}_{\\mathrm{total}} = 0.70\\,\\mathcal{L}_{\\mathrm{UW-AFL}}(\\ell_{\\mathrm{final}}, \\mathbf{y}) + 0.30\\,\\mathcal{L}_{\\mathrm{UW-AFL}}(\\ell_{\\mathrm{param}}, \\mathbf{y})$",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color=C_SLATE, zorder=4)

    # Dashed supervision arrows
    arr(3.60, 1.04, 3.60, 0.72, col=C_LOSS_D, ls="--")
    arr(5.34, 1.06, 5.34, 0.72, col=C_LOSS_D, ls="--")

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    plt.savefig("figures/fig2_architecture_diagram.png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.savefig("figures/fig2_architecture_diagram.pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close()


def plot_fig3_roc_pr_curves():
    print("Generating Figure 3 (Print-Scale): ROC/PR Curves & Major-5 Alignment...")
    interp1 = np.load("results/interpretability_transimbamp.npz", allow_pickle=True)
    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    y_true = interp1["te_labels"]
    p_hadr = interp1["te_probs_hadr"]
    p_noicr = interp1["te_probs_hadr_noicr"]
    p_plm_cross = interp1["te_probs_plm_cross"]
    p_esm2 = interp1["te_probs_esm2"]
    p_rf_knn = interp1["te_probs_rf_knn"]
    p_rf = interp1["te_probs_rf"]
    p_trans = interp1["te_probs_transimb"]
    tasks1 = [str(x) for x in interp1["task_cols"]]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.7))

    # Panel (A)
    ax = axes[0, 0]
    macro_roc_auc = roc_auc_score(y_true, p_hadr)
    for i, t in enumerate(tasks1):
        fpr, tpr, _ = roc_curve(y_true[:, i], p_hadr[:, i])
        roc_auc = roc_auc_score(y_true[:, i], p_hadr[:, i])
        ax.plot(fpr, tpr, lw=1.9, color=TASK_COLORS[i], label=f"{t} ({roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title(f"(A) Per-Task ROC (Macro-AUC = {macro_roc_auc:.3f})", fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=9.0, frameon=True, ncol=1)
    ax.grid(linestyle="--", alpha=0.35)

    # Panel (B)
    ax = axes[0, 1]
    macro_ap = average_precision_score(y_true, p_hadr)
    for i, t in enumerate(tasks1):
        prec, rec, _ = precision_recall_curve(y_true[:, i], p_hadr[:, i])
        pr_ap = average_precision_score(y_true[:, i], p_hadr[:, i])
        ax.step(rec, prec, where="post", lw=1.9, color=TASK_COLORS[i], label=f"{t} ({pr_ap:.3f})")
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title(f"(B) Per-Task PR (Macro-AP = {macro_ap:.3f})", fontweight="bold", loc="left")
    ax.legend(loc="lower left", fontsize=9.0, frameon=True, ncol=1)
    ax.grid(linestyle="--", alpha=0.35)

    # Panel (C)
    ax = axes[1, 0]
    model_probs = [
        ("HADR-AMP", p_hadr, PALETTE["HADR-AMP"], "-"),
        ("RF-STL+Phys-kNN", p_rf_knn, PALETTE["RF-STL + Phys-kNN"], "--"),
        ("PLM-CrossAttn", p_plm_cross, PALETTE["PLM-Phys-CrossAttn"], "-."),
        ("ESM2-650M-MTL", p_esm2, PALETTE["ESM2-650M-MTL"], ":"),
        ("HADR (w/o ICR)", p_noicr, PALETTE["HADR-AMP (w/o ICR)"], "--"),
        ("RF-STL", p_rf, PALETTE["RF-STL"], ":"),
        ("TransImb-MTL", p_trans, PALETTE["TransImb-MTL"], "-.")
    ]
    for m_label, mp, col, ls in model_probs:
        prec, rec, _ = precision_recall_curve(y_true.ravel(), mp.ravel())
        micro_ap = average_precision_score(y_true.ravel(), mp.ravel())
        ax.step(rec, prec, where="post", lw=2.0, color=col, linestyle=ls, label=f"{m_label} ({micro_ap:.3f})")
    ax.set_xlabel("Micro-Averaged Recall", fontweight="bold")
    ax.set_ylabel("Micro-Averaged Precision", fontweight="bold")
    ax.set_title("(C) Global Micro-PR (TransImbAMP)", fontweight="bold", loc="left")
    ax.legend(loc="lower left", fontsize=9.0, frameon=True)
    ax.grid(linestyle="--", alpha=0.35)

    # Panel (D)
    ax = axes[1, 1]
    ds2 = res["datasets"]["multiamp"]
    tasks2 = ds2["task_cols"]
    short_t2 = ["Antibac.", "Mammal", "Fungal", "Viral", "Cancer", "Parasitic"]
    align_models = [
        ("RF-STL", "RF-STL"),
        ("PLM-Phys-CrossAttn", "CrossAttn"),
        ("RF-STL + Phys-kNN", "RF+kNN"),
        ("RF-Orig245 (Full-Train)", "RF-Orig245"),
        ("HADR-AMP", "HADR-AMP"),
    ]
    x2 = np.arange(len(tasks2))
    w = 0.16
    for idx, (m, short_m) in enumerate(align_models):
        means = [ds2["baselines"][m]["per_task"][t]["ROC_AUC"]["mean"] for t in tasks2]
        offset = (idx - len(align_models) / 2 + 0.5) * w
        lbl = f"{short_m} ({ds2['baselines'][m]['Major5_Macro_ROC_AUC']['mean']:.3f})"
        ax.bar(x2 + offset, means, width=w, color=PALETTE[m], label=lbl, alpha=0.92, edgecolor="white", lw=0.4)
    ax.axhspan(0.8492, 0.9126, color="#2ca02c", alpha=0.14, label="Chung et al. (0.849–0.913)")
    ax.axhline(0.8492, color="#2ca02c", linestyle="--", lw=1.1)
    ax.set_xticks(x2)
    ax.set_xticklabels(short_t2, rotation=16, ha="right", fontweight="bold")
    ax.set_ylabel("Per-Task ROC-AUC", fontweight="bold")
    ax.set_ylim(0.60, 1.08)
    ax.set_title("(D) MultiAMP Per-Task AUC & Major-5 Range", fontweight="bold", loc="left")
    ax.legend(loc="upper center", fontsize=8.4, frameon=True, ncol=2, framealpha=0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=0.95)
    plt.savefig("figures/fig3_roc_pr_curves.png", bbox_inches="tight")
    plt.savefig("figures/fig3_roc_pr_curves.pdf", bbox_inches="tight")
    plt.close()


def plot_fig4_per_task_radar_bars():
    print("Generating Figure 4 (Print-Scale): Per-Task AP & MCC Bars...")
    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    ds1 = res["datasets"]["transimbamp"]
    ds2 = res["datasets"]["multiamp"]
    tasks1 = ds1["task_cols"]
    tasks2 = ds2["task_cols"]
    short_t1 = ['Gram+', 'Gram-', 'Fungal', 'Viral', 'Cancer', 'Mammal', 'Parasite']
    short_t2 = ['Antibac.', 'Mammal', 'Fungal', 'Viral', 'Cancer', 'Parasitic']

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.9))

    sel_methods = [
        ("RF-STL", "RF-STL"),
        ("ESM2-650M-MTL", "ESM2-MTL"),
        ("PLM-Phys-CrossAttn", "CrossAttn"),
        ("RF-STL + Phys-kNN", "RF+kNN"),
        ("HADR-AMP (w/o ICR)", "w/o ICR"),
        ("HADR-AMP", "HADR-AMP"),
    ]
    x = np.arange(len(tasks1))
    w = 0.14

    # Panel (A)
    ax = axes[0, 0]
    for idx, (m, sm) in enumerate(sel_methods):
        means = [ds1["baselines"][m]["per_task"][t]["PR_AUC"]["mean"] for t in tasks1]
        stds = [ds1["baselines"][m]["per_task"][t]["PR_AUC"]["std"] for t in tasks1]
        offset = (idx - len(sel_methods) / 2 + 0.5) * w
        ax.bar(x + offset, means, width=w, yerr=stds, capsize=1.5, color=PALETTE[m], label=sm, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(short_t1, rotation=18, ha="right", fontweight="bold")
    ax.set_ylabel("AP (5-Seed Mean ± SD)", fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("(A) Per-Task AP on TransImbAMP", fontweight="bold", loc="left")
    ax.legend(ncol=2, fontsize=8.8, loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (B)
    ax = axes[0, 1]
    for idx, (m, sm) in enumerate(sel_methods):
        means = [ds1["baselines"][m]["per_task"][t]["MCC"]["mean"] for t in tasks1]
        stds = [ds1["baselines"][m]["per_task"][t]["MCC"]["std"] for t in tasks1]
        offset = (idx - len(sel_methods) / 2 + 0.5) * w
        ax.bar(x + offset, means, width=w, yerr=stds, capsize=1.5, color=PALETTE[m], label=sm, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(short_t1, rotation=18, ha="right", fontweight="bold")
    ax.set_ylabel("MCC (5-Seed Mean ± SD)", fontweight="bold")
    ax.set_ylim(0.0, 0.94)
    ax.set_title("(B) Per-Task MCC on TransImbAMP", fontweight="bold", loc="left")
    ax.legend(ncol=2, fontsize=8.8, loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (C)
    ax = axes[1, 0]
    x2 = np.arange(len(tasks2))
    for idx, (m, sm) in enumerate(sel_methods):
        means = [ds2["baselines"][m]["per_task"][t]["PR_AUC"]["mean"] for t in tasks2]
        stds = [ds2["baselines"][m]["per_task"][t]["PR_AUC"]["std"] for t in tasks2]
        offset = (idx - len(sel_methods) / 2 + 0.5) * w
        ax.bar(x2 + offset, means, width=w, yerr=stds, capsize=1.5, color=PALETTE[m], label=sm, alpha=0.92)
    ax.set_xticks(x2)
    ax.set_xticklabels(short_t2, rotation=18, ha="right", fontweight="bold")
    ax.set_ylabel("AP (5-Seed Mean ± SD)", fontweight="bold")
    ax.set_ylim(0.0, 1.10)
    ax.set_title("(C) Per-Task AP on MultiAMP", fontweight="bold", loc="left")
    ax.legend(ncol=2, fontsize=8.8, loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (D)
    ax = axes[1, 1]
    metric_keys = ["Macro_ROC_AUC", "Macro_PR_AUC", "Macro_F1", "Macro_MCC", "Micro_PR_AUC", "LRAP"]
    metric_labels = ["AUC", "Mac-AP", "F1", "MCC", "Mic-AP", "LRAP"]
    xm = np.arange(len(metric_keys))
    for idx, (m, sm) in enumerate(sel_methods):
        vals = [ds2["baselines"][m][k]["mean"] for k in metric_keys]
        offset = (idx - len(sel_methods) / 2 + 0.5) * w
        ax.bar(xm + offset, vals, width=w, color=PALETTE[m], label=sm)
    ax.set_xticks(xm)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.set_ylabel("Score (MultiAMP Mean)", fontweight="bold")
    ax.set_ylim(0.40, 1.02)
    ax.set_title("(D) Global Metrics on MultiAMP", fontweight="bold", loc="left")
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=0.95)
    plt.savefig("figures/fig4_per_task_radar_bars.png", bbox_inches="tight")
    plt.savefig("figures/fig4_per_task_radar_bars.pdf", bbox_inches="tight")
    plt.close()


def plot_fig5_ablation_and_sensitivity():
    print("Generating Figure 5 (Print-Scale): Ablations & Hyperparameter Sensitivity...")
    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    ds1 = res["datasets"]["transimbamp"]
    ds2 = res["datasets"]["multiamp"]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.9))

    # Panel (A)
    ax = axes[0, 0]
    enc2 = ds2["phys_encoding_study"]
    ret2 = ds2["retrieval_manifold_study"]
    rows_a = [
        ("Periodic-Fourier", enc2["Periodic-Fourier (w/ DM-ICR)"]),
        ("Linear-288", enc2["Linear-288 (w/ DM-ICR)"]),
        ("Domain-5", enc2["Domain-5 (w/ DM-ICR)"]),
        ("Uniform-PBE", enc2["Uniform-PLE (w/ DM-ICR)"]),
        ("Static-Label-GCN", ret2["Static-Label-GCN (LCGR-style)"]),
        ("ESM-2 Only ICR", ret2["Single-Manifold Evolutionary ESM-2 ICR"]),
        ("RF-STL + kNN", ret2["RF-STL + Phys-kNN"]),
        ("Post-hoc kNN", ret2["Post-hoc Fixed Phys-kNN"]),
        ("Phys Only ICR", ret2["Single-Manifold Biophysical ICR"]),
        ("HADR-AMP (Full)", ret2["Dual-Manifold ICR + Label-Context (Ours)"])
    ]
    y_pos = np.arange(len(rows_a))
    auprc_m = [v["Macro_PR_AUC"]["mean"] for _, v in rows_a]
    auprc_s = [v["Macro_PR_AUC"]["std"] for _, v in rows_a]
    roc_m = [v["Macro_ROC_AUC"]["mean"] for _, v in rows_a]
    roc_s = [v["Macro_ROC_AUC"]["std"] for _, v in rows_a]

    ax.barh(y_pos + 0.19, roc_m, height=0.35, xerr=roc_s, capsize=1.8, color="#2b5c8f", label="Macro-AUC")
    ax.barh(y_pos - 0.19, auprc_m, height=0.35, xerr=auprc_s, capsize=1.8, color="#d62728", label="Macro-AP")
    for i in range(len(rows_a)):
        ax.text(roc_m[i] + roc_s[i] + 0.005, y_pos[i] + 0.19, f"{roc_m[i]:.3f}", va="center", fontsize=8.8, fontweight="bold")
        ax.text(auprc_m[i] + auprc_s[i] + 0.005, y_pos[i] - 0.19, f"{auprc_m[i]:.3f}", va="center", fontsize=8.8, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([k for k, _ in rows_a], fontweight="bold", fontsize=9.2)
    ax.set_xlim(0.58, 0.99)
    ax.set_ylim(-0.7, len(rows_a) + 0.85)
    ax.set_xlabel("MultiAMP 5-Seed Mean ± SD", fontweight="bold")
    ax.set_title("(A) Encoding & Retrieval Variants", fontweight="bold", loc="left")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=9.0, ncol=2)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel (B)
    ax = axes[0, 1]
    ab_keys = [
        ("w/o DM-ICR", "w/o Dual-Manifold ICR (Parametric-Only)"),
        ("w/o Biophysical", "w/o Biophysical Stream (ESM2-Only)"),
        ("w/o QPBE", "w/o Q-PLE (Linear Biophysical Encoder)"),
        ("w/o ESM-2", "w/o ESM-2 Stream (Biophysical-Only)"),
        ("w/o Label-Ctx", "w/o Label-Context Value Embedding"),
        ("w/o PA-HD-Gate", "w/o PA-HD-Gate (Unweighted Average)"),
        ("HADR-AMP (Full)", "HADR-AMP (Full)")
    ]
    yb = np.arange(len(ab_keys))
    ap_t1 = [ds1["ablations"][k]["Macro_PR_AUC"]["mean"] for _, k in ab_keys]
    ap_s1 = [ds1["ablations"][k]["Macro_PR_AUC"]["std"] for _, k in ab_keys]
    ap_t2 = [ds2["ablations"][k]["Macro_PR_AUC"]["mean"] for _, k in ab_keys]
    ap_s2 = [ds2["ablations"][k]["Macro_PR_AUC"]["std"] for _, k in ab_keys]

    ax.barh(yb + 0.19, ap_t2, height=0.35, xerr=ap_s2, capsize=1.8, color="#bd0026", label="MultiAMP")
    ax.barh(yb - 0.19, ap_t1, height=0.35, xerr=ap_s1, capsize=1.8, color="#2b8cbe", label="TransImbAMP")
    for i in range(len(ab_keys)):
        ax.text(ap_t2[i] + ap_s2[i] + 0.004, yb[i] + 0.19, f"{ap_t2[i]:.3f}", va="center", fontsize=9.0, fontweight="bold", color="#800026")
        ax.text(ap_t1[i] + ap_s1[i] + 0.004, yb[i] - 0.19, f"{ap_t1[i]:.3f}", va="center", fontsize=9.0, fontweight="bold", color="#08519c")
    ax.set_yticks(yb)
    ax.set_yticklabels([lbl for lbl, _ in ab_keys], fontweight="bold", fontsize=9.2)
    ax.set_xlim(0.58, 0.775)
    ax.set_xlabel("Macro-AP (5-Seed Mean ± SD)", fontweight="bold")
    ax.set_title("(B) Decoupled Component Ablation", fontweight="bold", loc="left")
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel (C)
    ax = axes[1, 0]
    sens_b = ds1["sensitivity"]["num_bins"]
    bs = sorted([int(k) for k in sens_b.keys()])
    ax.plot(bs, [sens_b[str(b)]["Macro_ROC_AUC"] for b in bs], "o-", ms=6, lw=2.2, color="#1f77b4", label="Macro-AUC")
    ax.plot(bs, [sens_b[str(b)]["Macro_PR_AUC"] for b in bs], "s-", ms=6, lw=2.2, color="#d62728", label="Macro-AP")
    ax.plot(bs, [sens_b[str(b)]["Macro_MCC"] for b in bs], "^-", ms=6, lw=2.2, color="#2ca02c", label="Macro-MCC")
    ax.set_xticks(bs)
    ax.set_xticklabels([f"$B={b}$" for b in bs], fontweight="bold")
    ax.set_xlabel("QPBE Quantile Bins ($B$)", fontweight="bold")
    ax.set_ylabel("Score (TransImbAMP)", fontweight="bold")
    ax.set_ylim(0.52, 0.96)
    ax.set_title("(C) Sensitivity to QPBE Bins $B$", fontweight="bold", loc="left")
    ax.legend(frameon=True, loc="center right", fontsize=9.2)
    ax.grid(linestyle="--", alpha=0.35)

    # Panel (D)
    ax = axes[1, 1]
    sens_k = ds1["sensitivity"]["top_k"]
    ks = sorted([int(k) for k in sens_k.keys()])
    ax.plot(ks, [sens_k[str(k)]["Macro_ROC_AUC"] for k in ks], "o-", ms=6, lw=2.2, color="#1f77b4", label="Macro-AUC")
    ax.plot(ks, [sens_k[str(k)]["Macro_PR_AUC"] for k in ks], "s-", ms=6, lw=2.2, color="#d62728", label="Macro-AP")
    ax.plot(ks, [sens_k[str(k)]["Macro_MCC"] for k in ks], "^-", ms=6, lw=2.2, color="#2ca02c", label="Macro-MCC")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"$K={k}$" for k in ks], fontweight="bold")
    ax.set_xlabel("Support Neighbors ($K$)", fontweight="bold")
    ax.set_ylabel("Score (TransImbAMP)", fontweight="bold")
    ax.set_ylim(0.52, 0.96)
    ax.set_title("(D) Sensitivity to Neighbor Count $K$", fontweight="bold", loc="left")
    ax.legend(frameon=True, loc="center right", fontsize=9.2)
    ax.grid(linestyle="--", alpha=0.35)

    plt.tight_layout(pad=0.95)
    plt.savefig("figures/fig5_ablation_and_sensitivity.png", bbox_inches="tight")
    plt.savefig("figures/fig5_ablation_and_sensitivity.pdf", bbox_inches="tight")
    plt.close()


def plot_fig6_expert_routing_and_graph():
    print("Generating Figure 6 (Print-Scale): PA-HD-Gate Routing & t-SNE...")
    interp = np.load("results/interpretability_transimbamp.npz", allow_pickle=True)
    branch_w = interp["branch_weights"]
    dens_stats = interp["density_stats"]
    z_param = interp["z_param"]
    y_true = interp["te_labels"]
    tasks = [str(x) for x in interp["task_cols"]]
    short_t = ["Gram+", "Gram-", "Fungal", "Viral", "Cancer", "Mammal", "Parasite"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.55))

    # Panel (A)
    ax = axes[0]
    mean_routing = np.zeros((len(tasks), 5))
    for t in range(len(tasks)):
        pos_mask = (y_true[:, t] == 1)
        mean_routing[t] = branch_w[pos_mask, t, :].mean(axis=0) if pos_mask.sum() > 0 else branch_w[:, t, :].mean(axis=0)

    im1 = ax.imshow(mean_routing, cmap="YlGnBu", aspect="auto", vmin=0.05, vmax=0.58)
    b_labels = ["Param", "$K_1$\nFine", "$K_2$\nBroad", "$K_3$\nJoint", "$K_4$\nESM2"]
    ax.set_xticks(np.arange(len(b_labels)))
    ax.set_xticklabels(b_labels, fontweight="bold", fontsize=9.2)
    ax.set_yticks(np.arange(len(short_t)))
    ax.set_yticklabels(short_t, fontweight="bold", fontsize=9.5)
    ax.set_title("(A) Per-Task Gate Weights", fontweight="bold", loc="left", fontsize=11.0)
    for i in range(len(short_t)):
        for j in range(len(b_labels)):
            val = mean_routing[i, j]
            c = "white" if val > 0.34 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=c, fontsize=9.4, fontweight="bold")
    plt.colorbar(im1, ax=ax, fraction=0.048, pad=0.03)

    # Panel (B)
    ax = axes[1]
    s_p_max = dens_stats[:, 0]
    w_param = branch_w[:, :, 0].mean(axis=1)
    w_ret = 1.0 - w_param
    ax.scatter(s_p_max, w_param, s=10, alpha=0.28, color="#1f77b4")
    ax.scatter(s_p_max, w_ret, s=10, alpha=0.28, color="#d62728")

    bins_s = np.linspace(s_p_max.min(), s_p_max.max(), 12)
    bx, by_p, by_r = [], [], []
    for b_i in range(len(bins_s) - 1):
        m_b = (s_p_max >= bins_s[b_i]) & (s_p_max <= bins_s[b_i + 1])
        if m_b.sum() > 5:
            bx.append(0.5 * (bins_s[b_i] + bins_s[b_i + 1]))
            by_p.append(w_param[m_b].mean())
            by_r.append(w_ret[m_b].mean())
    ax.plot(bx, by_p, "o-", ms=5, color="#08519c", lw=2.3, label="Parametric $w_0$")
    ax.plot(bx, by_r, "s-", ms=5, color="#a50f15", lw=2.3, label="Retrieval $1-w_0$")
    ax.axvline(0.72, color="#2ca02c", linestyle="--", lw=1.5, label="Pivot $s_{\\max}=0.72$")
    ax.set_xlabel("Biophysical Similarity $s_{\\max}^{\\mathrm{phys}}$", fontweight="bold")
    ax.set_ylabel("Gate Weight", fontweight="bold")
    ax.set_title("(B) Density-Adaptive Routing", fontweight="bold", loc="left", fontsize=11.0)
    ax.legend(loc="center left", fontsize=9.0, frameon=True)
    ax.grid(linestyle="--", alpha=0.35)

    # Panel (C)
    ax = axes[2]
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
    z_2d = tsne.fit_transform(z_param)

    categories = []
    for i in range(len(y_true)):
        row = y_true[i]
        if row[tasks.index("Antimammal")] == 1:
            categories.append("Host-Active")
        elif row[tasks.index("Antiviral")] == 1 and row[tasks.index("AntiGramp")] == 0:
            categories.append("Antiviral")
        elif row[tasks.index("Anticancer")] == 1 and row[tasks.index("Antimammal")] == 0:
            categories.append("Anticancer")
        elif row[tasks.index("AntiGramp")] == 1 and row[tasks.index("AntiGramn")] == 1 and row[tasks.index("Antifungal")] == 1:
            categories.append("Broad-Spec.")
        elif row[tasks.index("AntiGramp")] == 1 or row[tasks.index("AntiGramn")] == 1:
            categories.append("Antibacterial")
        else:
            categories.append("Other")

    cat_colors = {
        "Antibacterial": "#1f77b4",
        "Broad-Spec.": "#2ca02c",
        "Antiviral": "#9467bd",
        "Anticancer": "#ff7f0e",
        "Host-Active": "#d62728",
        "Other": "#7f7f7f"
    }
    categories = np.array(categories)
    for cat, col in cat_colors.items():
        mask = (categories == cat)
        if mask.sum() > 0:
            sz = 20 if cat == "Host-Active" else 11
            ax.scatter(z_2d[mask, 0], z_2d[mask, 1], c=col, s=sz, alpha=0.80 if cat == "Host-Active" else 0.62, label=cat)

    ax.set_xlabel("t-SNE 1", fontweight="bold")
    ax.set_ylabel("t-SNE 2", fontweight="bold")
    ax.set_title("(C) Latent t-SNE ($\\mathbf{z}_{\\mathrm{param}}$)", fontweight="bold", loc="left", fontsize=11.0)
    ax.legend(loc="best", fontsize=8.8, frameon=True, ncol=2, markerscale=1.3, handletextpad=0.3, columnspacing=0.6)
    ax.grid(linestyle="--", alpha=0.3)

    plt.tight_layout(pad=0.85)
    plt.savefig("figures/fig6_expert_routing_and_graph.png", bbox_inches="tight")
    plt.savefig("figures/fig6_expert_routing_and_graph.pdf", bbox_inches="tight")
    plt.close()


def plot_fig7_therapeutic_window_case_study():
    print("Generating Figure 7 (Print-Scale): Candidate Prioritization & Mutagenesis...")
    interp = np.load("results/interpretability_transimbamp.npz", allow_pickle=True)
    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    y_true = interp["te_labels"]
    p_hadr = interp["te_probs_hadr"]
    tasks = [str(x) for x in interp["task_cols"]]

    idx_gp = tasks.index("AntiGramp")
    idx_gn = tasks.index("AntiGramn")
    idx_mam = tasks.index("Antimammal")

    p_antibac = 0.5 * (p_hadr[:, idx_gp] + p_hadr[:, idx_gn])
    p_mammal = p_hadr[:, idx_mam]

    fig = plt.figure(figsize=(9.5, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])

    # Panel (A)
    ax1 = fig.add_subplot(gs[0, 0])
    true_mammal = (y_true[:, idx_mam] == 1)
    true_selective = ((y_true[:, idx_gp] == 1) & (y_true[:, idx_gn] == 1) & (y_true[:, idx_mam] == 0))
    true_other = ~(true_mammal | true_selective)

    ax1.scatter(p_antibac[true_other], p_mammal[true_other], c="#bdbdbd", s=14, alpha=0.45, label="Other Test AMPs")
    ax1.scatter(p_antibac[true_selective], p_mammal[true_selective], c="#2ca02c", s=20, alpha=0.65, label="Dual Antibac. (Mam=0)")
    ax1.scatter(p_antibac[true_mammal], p_mammal[true_mammal], c="#d62728", s=30, alpha=0.85, marker="^", label="Host-Active (Mam=1)")

    rect = patches.Rectangle((0.80, 0.0), 0.20, 0.15, linewidth=1.8, edgecolor="#1b7837",
                             facecolor="#a6dba0", alpha=0.25, linestyle="--")
    ax1.add_patch(rect)
    ax1.axvline(0.80, color="#1b7837", linestyle="--", lw=1.2)
    ax1.axhline(0.15, color="#d62728", linestyle="--", lw=1.2)
    ax1.annotate("Priority Window\n$P(\\mathrm{AB})\\geq 0.80$\n$P(\\mathrm{MC})\\leq 0.15$",
                 xy=(0.88, 0.08), xytext=(0.24, 0.24),
                 fontsize=8.8, fontweight="bold", color="#00441b",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1b7837", alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.5))
    ax1.set_xlabel("Predicted Antibacterial $P(\\mathrm{AB})$", fontweight="bold")
    ax1.set_ylabel("Predicted Host Activity $P(\\mathrm{MC})$", fontweight="bold")
    ax1.set_title("(A) Antibacterial vs. Host Prioritization", fontweight="bold", loc="left")
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax1.grid(linestyle="--", alpha=0.35)

    # Panel (B)
    ax2 = fig.add_subplot(gs[0, 1])
    p_trans = res["datasets"]["transimbamp"]["mutagenesis_study"]["parents"][0]
    p_multi = res["datasets"]["multiamp"]["mutagenesis_study"]["parents"][2]

    top_trans = p_trans["top_detox_mutants"][:3]
    top_multi = p_multi["top_detox_mutants"][:3]
    bar_labels = (
        ["TE581\nWT"]
        + [f"TE581\n{m['mutation']}" for m in top_trans]
        + ["TE263\nWT"]
        + [f"TE263\n{m['mutation']}" for m in top_multi]
    )
    ab_vals = [p_trans["wt_p_AB"]] + [m["p_AB"] for m in top_trans] + [p_multi["wt_p_AB"]] + [m["p_AB"] for m in top_multi]
    mc_vals = [p_trans["wt_p_MC"]] + [m["p_MC"] for m in top_trans] + [p_multi["wt_p_MC"]] + [m["p_MC"] for m in top_multi]
    xm = np.arange(len(bar_labels))
    ax2.bar(xm - 0.18, ab_vals, width=0.35, color="#2ca02c", label="$P(\\mathrm{AB})$")
    ax2.bar(xm + 0.18, mc_vals, width=0.35, color="#d62728", label="$P(\\mathrm{MC})$")
    for i in range(len(xm)):
        ax2.text(xm[i] - 0.18, ab_vals[i] + 0.02, f"{ab_vals[i]:.2f}", ha="center", fontsize=8.8, fontweight="bold", color="#006d2c")
        ax2.text(xm[i] + 0.18, mc_vals[i] + 0.02, f"{mc_vals[i]:.2f}", ha="center", fontsize=8.8, fontweight="bold", color="#a50f15")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(bar_labels, fontweight="bold", fontsize=9.0)
    ax2.set_ylabel("Predicted Probability", fontweight="bold")
    ax2.set_ylim(0, 1.18)
    ax2.set_title("(B) Top Single-Point Detoxification Mutants", fontweight="bold", loc="left")
    ax2.legend(loc="upper left", fontsize=9.2, frameon=True, ncol=2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (C) & (D): 28 x 20 Heatmaps (every 2nd tick labeled clearly at 9.0pt so zero crowding!)
    wt_seq = str(interp["mut_wt_seq"][0])
    wt_ab = float(interp["mut_wt_ab"][0])
    wt_mc = float(interp["mut_wt_mc"][0])
    mat_ab = interp["mut_mat_ab"]
    mat_mc = interp["mut_mat_mc"]
    L = len(wt_seq)
    xt_idx = np.arange(0, L, 2)
    xt_lbl = [f"{wt_seq[i]}{i+1}" for i in xt_idx]
    yt_idx = np.arange(0, 20, 2)
    yt_lbl = [AA_LIST[i] for i in yt_idx]

    ax3 = fig.add_subplot(gs[1, 0])
    im3 = ax3.imshow(mat_ab.T, cmap="YlGn", aspect="auto", vmin=0.45, vmax=0.92)
    ax3.set_xticks(xt_idx)
    ax3.set_xticklabels(xt_lbl, rotation=35, ha="right", fontsize=8.8, fontweight="bold")
    ax3.set_yticks(yt_idx)
    ax3.set_yticklabels(yt_lbl, fontsize=9.0, fontweight="bold")
    ax3.set_xlabel(f"TE581 Position (WT $P(\\mathrm{{AB}})={wt_ab:.2f}$)", fontweight="bold")
    ax3.set_ylabel("Mutant Residue", fontweight="bold")
    ax3.set_title("(C) Mutagenesis Map: $P(\\mathrm{AB})$", fontweight="bold", loc="left")
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.03)

    ax4 = fig.add_subplot(gs[1, 1])
    delta_mc = (mat_mc - wt_mc).T
    im4 = ax4.imshow(delta_mc, cmap="coolwarm", aspect="auto", vmin=-0.48, vmax=0.25)
    ax4.set_xticks(xt_idx)
    ax4.set_xticklabels(xt_lbl, rotation=35, ha="right", fontsize=8.8, fontweight="bold")
    ax4.set_yticks(yt_idx)
    ax4.set_yticklabels(yt_lbl, fontsize=9.0, fontweight="bold")
    ax4.set_xlabel(f"TE581 Position (WT $P(\\mathrm{{MC}})={wt_mc:.2f}$)", fontweight="bold")
    ax4.set_ylabel("Mutant Residue", fontweight="bold")
    ax4.set_title("(D) Host-Activity Shift $\\Delta P(\\mathrm{MC})$ (Blue=Lower)", fontweight="bold", loc="left")
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.03)

    plt.tight_layout(pad=0.95)
    plt.savefig("figures/fig7_therapeutic_window_case_study.png", bbox_inches="tight")
    plt.savefig("figures/fig7_therapeutic_window_case_study.pdf", bbox_inches="tight")
    plt.close()


def plot_fig8_supplementary_analysis():
    print("Generating Figure 8 (Print-Scale): Low-Sim Splits, Regimes, Length & Throughput...")
    with open("results/all_experiments.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    ds1 = res["datasets"]["transimbamp"]
    ds2 = res["datasets"]["multiamp"]
    gpu_label = res.get("gpu_name", "NVIDIA GeForce RTX 5070 Laptop GPU").replace("NVIDIA GeForce ", "")

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.2))

    # Panel (A)
    ax = axes[0, 0]
    hom1 = ds1["homology_eval"]
    hom2 = ds2["homology_eval"]
    hom_models = [
        ("RF-STL", "RF-STL"),
        ("TransImb-MTL", "TransImb"),
        ("ESM2-650M-MTL", "ESM2-MTL"),
        ("PLM-Phys-CrossAttn", "CrossAttn"),
        ("RF-STL + Phys-kNN", "RF+kNN"),
        ("HADR-AMP (Full)", "HADR-AMP")
    ]
    split_groups = [
        ("TransImb\nHom-80%", hom1["Homology_80"]["models"]),
        ("TransImb\nHom-60%", hom1["Homology_60"]["models"]),
        ("MultiAMP\nHom-80%", hom2["Homology_80"]["models"]),
        ("MultiAMP\nHom-60%", hom2["Homology_60"]["models"])
    ]
    xh = np.arange(len(split_groups))
    wh = 0.13
    for idx, (m_k, sm) in enumerate(hom_models):
        vals = [g_d[m_k]["Macro_PR_AUC"] for _, g_d in split_groups]
        stds = [g_d[m_k].get("Macro_PR_AUC_std", 0.0) for _, g_d in split_groups]
        offset = (idx - len(hom_models) / 2 + 0.5) * wh
        ax.bar(xh + offset, vals, width=wh, yerr=stds, capsize=1.5, color=PALETTE.get(m_k, "#333"), label=sm)
        if m_k == "HADR-AMP (Full)":
            for i, v in enumerate(vals):
                ax.text(xh[i] + offset, v + stds[i] + 0.01, f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#bd0026")
    ax.set_xticks(xh)
    ax.set_xticklabels([g_n for g_n, _ in split_groups], fontweight="bold", fontsize=9.2)
    ax.set_ylabel("Macro-AP (5-Seed)", fontweight="bold")
    ax.set_ylim(0.38, 0.72)
    ax.set_title("(A) Gapless Low-Similarity Splits", fontweight="bold", loc="left")
    ax.legend(ncol=3, loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (B)
    ax = axes[0, 1]
    reg_d = ds2["homology_regime_stratified"]
    reg_names = list(reg_d.keys())
    reg_models = [
        ("RF-STL", "RF-STL"),
        ("Phys-kNN", "Phys-kNN"),
        ("RF-STL + Phys-kNN", "RF+kNN"),
        ("ESM2-650M-MTL", "ESM2-MTL"),
        ("PLM-Phys-CrossAttn", "CrossAttn"),
        ("HADR-AMP", "HADR-AMP")
    ]
    xr = np.arange(len(reg_names))
    for m_k, sm in reg_models:
        r_vals = [reg_d[rn]["models"][m_k]["Macro_ROC_AUC"] for rn in reg_names]
        ax.plot(xr, r_vals, marker="D" if m_k == "HADR-AMP" else "o", ms=5.5,
                lw=2.5 if m_k == "HADR-AMP" else 1.7, color=PALETTE[m_k], label=sm)
    ax.set_xticks(xr)
    ax.set_xticklabels([f"{rn.replace(' (', chr(10) + '(')}\n(n={reg_d[rn]['count']})" for rn in reg_names], fontweight="bold", fontsize=8.3)
    ax.set_ylabel("Macro-ROC-AUC", fontweight="bold")
    ax.set_ylim(0.66, 0.96)
    ax.set_title("(B) Identity-Regime Curves (MultiAMP)", fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, ncol=2)
    ax.grid(linestyle="--", alpha=0.35)

    # Panel (C)
    ax = axes[1, 0]
    len_d1 = ds1["length_stratified"]
    strata1 = list(len_d1.keys())
    m_list = [
        ("RF-STL", "RF-STL"),
        ("TransImb-MTL", "TransImb"),
        ("ESM2-650M-MTL", "ESM2-MTL"),
        ("PLM-Phys-CrossAttn", "CrossAttn"),
        ("RF-STL + Phys-kNN", "RF+kNN"),
        ("HADR-AMP", "HADR-AMP")
    ]
    xb = np.arange(len(strata1))
    wl = 0.13
    for idx, (m, sm) in enumerate(m_list):
        vals = [len_d1[s]["models"][m]["Macro_PR_AUC"] for s in strata1]
        offset = (idx - len(m_list) / 2 + 0.5) * wl
        ax.bar(xb + offset, vals, width=wl, color=PALETTE[m], label=sm)
        if m == "HADR-AMP":
            for i, v in enumerate(vals):
                ax.text(xb[i] + offset, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#bd0026")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{s.replace(' (', chr(10) + '(')}\n(n={len_d1[s]['count']})" for s in strata1], fontweight="bold", fontsize=8.6)
    ax.set_ylabel("Macro-AP", fontweight="bold")
    ax.set_ylim(0.45, 0.78)
    ax.set_title("(C) Length Stratification (TransImbAMP)", fontweight="bold", loc="left")
    ax.legend(ncol=3, loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (D)
    ax = axes[1, 1]
    eff = ds1.get("efficiency", {})
    label_offsets = {
        "MLP-Phys-MTL": (-0.22, -0.012),
        "MultiAMP-CNN": (0.04, 0.007),
        "BiLSTM-Att-MTL": (0.68, -0.010),
        "TransImb-MTL": (0.08, -0.012),
        "ESM2-650M-MTL": (-0.26, 0.009),
        "PLM-Phys-CrossAttn": (-0.24, -0.013),
        "HADR-AMP (w/o ICR)": (0.18, -0.013),
        "HADR-AMP": (0.0, 0.007)
    }
    for m_key, b_info in eff.items():
        if m_key.startswith("_"):
            continue
        if "Full" in m_key:
            base_key = "HADR-AMP"
        elif "w/o ICR" in m_key:
            base_key = "HADR-AMP (w/o ICR)"
        elif "ESM2" in m_key:
            base_key = "ESM2-650M-MTL"
        else:
            base_key = m_key
        auprc_val = ds1["baselines"][base_key]["Macro_PR_AUC"]["mean"]
        tp_k = b_info["throughput_peptides_per_sec"] / 1000.0
        p_m = b_info["params_M"]
        col = PALETTE.get(base_key, "#333333")
        sz = max(75, min(320, p_m * 160))
        ax.scatter(tp_k, auprc_val, s=sz, color=col, alpha=0.88, edgecolors="black", linewidth=1.0)
        dx, dy = label_offsets.get(base_key, (0.0, 0.005))
        short_lbl = base_key.replace("PLM-Phys-CrossAttn", "CrossAttn").replace("HADR-AMP (w/o ICR)", "w/o ICR")
        ax.annotate(f"{short_lbl} ({tp_k:.0f}k)", (tp_k * (10 ** dx), auprc_val + dy),
                    ha="center", fontsize=8.6, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(8, 35000)
    ax.set_xlabel(f"{gpu_label} Throughput ($\\times 10^3$ seq/s)", fontweight="bold")
    ax.set_ylabel("TransImbAMP Macro-AP", fontweight="bold")
    ax.set_ylim(0.588, 0.706)
    ax.set_title("(D) Throughput vs. Accuracy Frontier", fontweight="bold", loc="left")
    ax.grid(True, which="both", linestyle="--", alpha=0.32)

    plt.tight_layout(pad=1.05, h_pad=1.2, w_pad=1.1)
    plt.savefig("figures/fig8_supplementary_analysis.png", bbox_inches="tight")
    plt.savefig("figures/fig8_supplementary_analysis.pdf", bbox_inches="tight")
    plt.close()


def main():
    plot_fig1_dataset_analysis()
    plot_fig2_architecture()
    plot_fig3_roc_pr_curves()
    plot_fig4_per_task_radar_bars()
    plot_fig5_ablation_and_sensitivity()
    plot_fig6_expert_routing_and_graph()
    plot_fig7_therapeutic_window_case_study()
    plot_fig8_supplementary_analysis()
    print("All 8 print-scale figures generated in figures/ (.png and .pdf)!")


if __name__ == "__main__":
    main()
