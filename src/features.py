import math
import numpy as np

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i + 1 for i, aa in enumerate(AA_LIST)}  # 1..20, 0=PAD, 21=UNK

# 1. Kyte-Doolittle Hydropathy
KD_HYDRO = {
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8,
    'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
    'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3
}

# 2. Eisenberg Consensus Hydrophobicity
EIS_HYDRO = {
    'A': 0.62, 'C': 0.29, 'D': -0.90, 'E': -0.74, 'F': 1.19,
    'G': 0.48, 'H': -0.40, 'I': 1.38, 'K': -1.50, 'L': 1.06,
    'M': 0.64, 'N': -0.78, 'P': 0.12, 'Q': -0.85, 'R': -2.53,
    'S': -0.18, 'T': -0.05, 'V': 1.08, 'W': 0.81, 'Y': 0.26
}

# 3. Net Electrostatic Charge at pH 7.4
CHARGE_PH74 = {
    'A': 0.0, 'C': 0.0, 'D': -1.0, 'E': -1.0, 'F': 0.0,
    'G': 0.0, 'H': 0.1, 'I': 0.0, 'K': 1.0, 'L': 0.0,
    'M': 0.0, 'N': 0.0, 'P': 0.0, 'Q': 0.0, 'R': 1.0,
    'S': 0.0, 'T': 0.0, 'V': 0.0, 'W': 0.0, 'Y': 0.0
}

# 4. Normalized van der Waals Volume
VDW_VOL = {
    'A': 1.00, 'C': 2.43, 'D': 2.78, 'E': 3.78, 'F': 5.89,
    'G': 0.00, 'H': 4.66, 'I': 4.00, 'K': 4.77, 'L': 4.00,
    'M': 4.43, 'N': 2.95, 'P': 2.72, 'Q': 3.95, 'R': 6.13,
    'S': 1.60, 'T': 2.60, 'V': 3.00, 'W': 8.08, 'Y': 6.47
}

# 5. Grantham Polarity
POLARITY = {
    'A': 8.1, 'C': 5.5, 'D': 13.0, 'E': 12.3, 'F': 5.2,
    'G': 9.0, 'H': 10.4, 'I': 5.2, 'K': 11.3, 'L': 4.9,
    'M': 5.7, 'N': 11.6, 'P': 8.0, 'Q': 10.5, 'R': 10.5,
    'S': 9.2, 'T': 8.6, 'V': 5.9, 'W': 5.4, 'Y': 6.2
}

# 6. Chou-Fasman Alpha-Helix Propensity
HELIX_PROP = {
    'A': 1.42, 'C': 0.70, 'D': 1.01, 'E': 1.51, 'F': 1.13,
    'G': 0.57, 'H': 1.00, 'I': 1.08, 'K': 1.16, 'L': 1.21,
    'M': 1.45, 'N': 0.67, 'P': 0.57, 'Q': 1.11, 'R': 0.98,
    'S': 0.77, 'T': 0.83, 'V': 1.06, 'W': 1.08, 'Y': 0.69
}

# 7. Chou-Fasman Beta-Sheet Propensity
SHEET_PROP = {
    'A': 0.83, 'C': 1.19, 'D': 0.54, 'E': 0.37, 'F': 1.38,
    'G': 0.75, 'H': 0.87, 'I': 1.60, 'K': 0.74, 'L': 1.30,
    'M': 1.05, 'N': 0.89, 'P': 0.55, 'Q': 1.10, 'R': 0.93,
    'S': 0.75, 'T': 1.19, 'V': 1.70, 'W': 1.37, 'Y': 1.47
}

# 8. Boman Solubility / Binding Energy (kcal/mol)
BOMAN_SCALE = {
    'L': -4.92, 'I': -4.92, 'V': -4.04, 'F': -2.98, 'M': -2.35,
    'W': -2.33, 'A': -1.81, 'C': -1.28, 'G': -0.94, 'Y': 0.14,
    'T': 2.57, 'S': 3.40, 'H': 4.66, 'Q': 5.54, 'K': 5.55,
    'N': 6.64, 'E': 6.81, 'D': 8.72, 'R': 14.92, 'P': 0.0
}

# Standardizing the 8 residue property tables
PROP_TABLES = [KD_HYDRO, EIS_HYDRO, CHARGE_PH74, VDW_VOL, POLARITY, HELIX_PROP, SHEET_PROP, BOMAN_SCALE]
NORM_PROP_TABLES = []
for tbl in PROP_TABLES:
    vals = np.array([tbl[aa] for aa in AA_LIST], dtype=np.float32)
    mean, std = vals.mean(), vals.std() + 1e-8
    NORM_PROP_TABLES.append({aa: float((tbl[aa] - mean) / std) for aa in AA_LIST})

# 5 Biophysical Groups for CKSAAGP
GROUPS_5 = [
    set("GAVLIM"),  # Aliphatic
    set("FYW"),     # Aromatic
    set("KRH"),     # Positive
    set("DE"),      # Negative
    set("STCPNQ")   # Uncharged Polar
]

# 7 CTD Property Groupings (Class 1, Class 2, Class 3)
CTD_GROUPS = [
    (set("RKEDQN"), set("GASTPHY"), set("CLVIMFW")),       # Hydrophobicity
    (set("GASTCPD"), set("NVEQIL"), set("MHKFRYW")),       # Normalized van der Waals volume
    (set("LIFWCMVY"), set("PATGS"), set("HQRKNED")),       # Polarity
    (set("GASDT"), set("CPNVEQIL"), set("KMHFRYW")),       # Polarizability
    (set("KR"), set("ANCQGHILMFPSTWYV"), set("DE")),       # Charge
    (set("EALMQKRH"), set("VIYCWFT"), set("GNPSD")),       # Secondary structure
    (set("ALFCGIVW"), set("RKQEND"), set("MPSTHY"))        # Solvent accessibility
]


def calc_isoelectric_point(seq: str) -> float:
    n_D = seq.count('D')
    n_E = seq.count('E')
    n_C = seq.count('C')
    n_Y = seq.count('Y')
    n_H = seq.count('H')
    n_K = seq.count('K')
    n_R = seq.count('R')
    low, high = 1.0, 14.0
    for _ in range(20):
        ph = 0.5 * (low + high)
        c_pos = (1.0 / (1.0 + 10**(ph - 8.0))
                 + n_K / (1.0 + 10**(ph - 10.5))
                 + n_R / (1.0 + 10**(ph - 12.5))
                 + n_H / (1.0 + 10**(ph - 6.0)))
        c_neg = (1.0 / (1.0 + 10**(3.1 - ph))
                 + n_D / (1.0 + 10**(3.9 - ph))
                 + n_E / (1.0 + 10**(4.1 - ph))
                 + n_C / (1.0 + 10**(8.3 - ph))
                 + n_Y / (1.0 + 10**(10.1 - ph)))
        if c_pos - c_neg > 0:
            low = ph
        else:
            high = ph
    return 0.5 * (low + high)


def calc_hydrophobic_moment(seq: str, angle_deg: float = 100.0) -> float:
    if len(seq) == 0:
        return 0.0
    rad = math.radians(angle_deg)
    sum_sin, sum_cos = 0.0, 0.0
    for i, aa in enumerate(seq):
        h = EIS_HYDRO.get(aa, 0.0)
        sum_sin += h * math.sin((i + 1) * rad)
        sum_cos += h * math.cos((i + 1) * rad)
    return math.sqrt(sum_sin**2 + sum_cos**2) / len(seq)


def compute_ctd_single(seq: str, g1: set, g2: set, g3: set) -> list:
    L = max(len(seq), 1)
    classes = [1 if c in g1 else (2 if c in g2 else 3) for c in seq]
    # Composition (3)
    c1 = classes.count(1) / L
    c2 = classes.count(2) / L
    c3 = classes.count(3) / L
    # Transition (3)
    t12 = t13 = t23 = 0
    if L > 1:
        for i in range(L - 1):
            pair = (classes[i], classes[i + 1])
            if pair in ((1, 2), (2, 1)):
                t12 += 1
            elif pair in ((1, 3), (3, 1)):
                t13 += 1
            elif pair in ((2, 3), (3, 2)):
                t23 += 1
        t12 /= (L - 1)
        t13 /= (L - 1)
        t23 /= (L - 1)
    # Distribution (3 * 5 = 15)
    dist = []
    for target in (1, 2, 3):
        pos = [idx + 1 for idx, val in enumerate(classes) if val == target]
        n_t = len(pos)
        if n_t == 0:
            dist.extend([0.0] * 5)
        else:
            for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
                k = max(0, min(n_t - 1, int(math.floor(frac * (n_t - 1)))))
                dist.append(pos[k] / L)
    return [c1, c2, c3, t12, t13, t23] + dist


def encode_sequence_and_biophysics(seq: str, max_len: int = 100):
    """
    Returns:
      token_ids: np.ndarray of shape (max_len,) int64
      res_phys:  np.ndarray of shape (max_len, 8) float32
      global_phys: np.ndarray of shape (288,) float32
    """
    seq = "".join([c for c in str(seq).upper().strip() if c.isalpha()])
    if len(seq) == 0:
        seq = "A"
    L = len(seq)

    # 1. Token IDs & Residue-level 8-channel Physicochemical Matrix
    token_ids = np.zeros(max_len, dtype=np.int64)
    res_phys = np.zeros((max_len, 8), dtype=np.float32)
    trunc_len = min(L, max_len)
    for i in range(trunc_len):
        aa = seq[i]
        token_ids[i] = AA_TO_IDX.get(aa, 21)
        for p_idx, n_tbl in enumerate(NORM_PROP_TABLES):
            res_phys[i, p_idx] = n_tbl.get(aa, 0.0)

    # 2. Global Biophysical Feature Vector (288-D)
    feats = []

    # (a) AAC (20-D)
    for aa in AA_LIST:
        feats.append(seq.count(aa) / L)

    # (b) CKSAAGP (5x5x3 = 75-D for gaps 0, 1, 2)
    grp_seq = []
    for c in seq:
        g_id = 4
        for idx, g_set in enumerate(GROUPS_5):
            if c in g_set:
                g_id = idx
                break
        grp_seq.append(g_id)
    for gap in (0, 1, 2):
        counts = np.zeros((5, 5), dtype=np.float32)
        step = gap + 1
        if L > step:
            for i in range(L - step):
                counts[grp_seq[i], grp_seq[i + step]] += 1.0
            counts /= (L - step)
        feats.extend(counts.flatten().tolist())

    # (c) Sequence-Order Physicochemical Lag Autocorrelation (4 standardized properties x 8 lags = 32-D; corr=0.0 when L <= lag)
    for p_idx in (0, 2, 4, 5):  # Hydropathy, Charge, Polarity, Helix propensity
        p_tbl = NORM_PROP_TABLES[p_idx]
        p_arr = [p_tbl.get(c, 0.0) for c in seq]
        for lag in range(1, 9):
            if L > lag:
                corr = sum(p_arr[i] * p_arr[i + lag] for i in range(L - lag)) / (L - lag)
            else:
                corr = 0.0
            feats.append(corr)

    # (d) CTD (7 properties x 21 = 147-D)
    for g1, g2, g3 in CTD_GROUPS:
        feats.extend(compute_ctd_single(seq, g1, g2, g3))

    # (e) Macroscopic Biophysical Indices (14-D)
    net_charge = sum(CHARGE_PH74.get(c, 0.0) for c in seq)
    charge_density = net_charge / L
    pI = calc_isoelectric_point(seq) / 14.0
    gravy = sum(KD_HYDRO.get(c, 0.0) for c in seq) / L
    mu_alpha = calc_hydrophobic_moment(seq, 100.0)
    mu_beta = calc_hydrophobic_moment(seq, 160.0)
    boman = sum(BOMAN_SCALE.get(c, 0.0) for c in seq) / L
    aliphatic_idx = (seq.count('A') + 2.9 * seq.count('V') + 3.9 * (seq.count('I') + seq.count('L'))) / L
    aromatic_frac = sum(1 for c in seq if c in "FYW") / L
    cat_frac = sum(1 for c in seq if c in "KRH") / L
    hyd_frac = sum(1 for c in seq if c in "AILMFVWY") / L
    cat_hyd_ratio = cat_frac / (hyd_frac + 0.05)

    mid = max(1, L // 2)
    n_half, c_half = seq[:mid], seq[mid:] if L > 1 else seq
    n_charge = sum(CHARGE_PH74.get(c, 0.0) for c in n_half) / len(n_half)
    c_charge = sum(CHARGE_PH74.get(c, 0.0) for c in c_half) / len(c_half)
    n_hydro = sum(EIS_HYDRO.get(c, 0.0) for c in n_half) / len(n_half)
    c_hydro = sum(EIS_HYDRO.get(c, 0.0) for c in c_half) / len(c_half)

    feats.extend([
        min(L, 100) / 100.0,
        net_charge / 15.0,
        charge_density,
        pI,
        gravy / 4.5,
        mu_alpha,
        mu_beta,
        boman / 10.0,
        aliphatic_idx / 3.9,
        aromatic_frac,
        cat_hyd_ratio,
        n_charge - c_charge,
        n_hydro - c_hydro,
        hyd_frac
    ])

    global_phys = np.array(feats, dtype=np.float32)
    return token_ids, res_phys, global_phys
