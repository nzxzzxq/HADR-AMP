import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleConvBlock(nn.Module):
    """
    Multi-scale 1D convolutional block with channel splits (1:2:1)
    capturing local peptide motifs at k=3 (beta-turn), k=5 (alpha-helical turn ~3.6 residues),
    and k=7 (extended amphipathic motif).
    """
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.18):
        super().__init__()
        c1 = out_dim // 4
        c2 = out_dim // 2
        c3 = out_dim - c1 - c2
        self.conv3 = nn.Conv1d(in_dim, c1, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_dim, c2, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(in_dim, c3, kernel_size=7, padding=3)
        self.norm = nn.BatchNorm1d(out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(in_dim, out_dim, kernel_size=1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        res = self.proj(xt)
        out = torch.cat([self.conv3(xt), self.conv5(xt), self.conv7(xt)], dim=1)
        out = self.drop(self.act(self.norm(out))) + res
        return out.transpose(1, 2)


class FlashMultiHeadAttention(nn.Module):
    """
    Tensor-Core Accelerated Multi-Head Attention using PyTorch 2.x
    F.scaled_dot_product_attention.
    """
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout_p = dropout

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                key_padding_mask: torch.Tensor = None, return_weights: bool = False):
        B, Lq, D = query.shape
        Lk = key.size(1)
        q = self.q_proj(query).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)

        if not return_weights and key_padding_mask is None:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0
            )
            out = out.transpose(1, 2).contiguous().view(B, Lq, D)
            return self.out_proj(out), None
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if key_padding_mask is not None:
                scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), -1e4)
            weights = F.softmax(scores, dim=-1)
            if self.training and self.dropout_p > 0:
                weights_d = F.dropout(weights, p=self.dropout_p)
            else:
                weights_d = weights
            out = torch.matmul(weights_d, v).transpose(1, 2).contiguous().view(B, Lq, D)
            return self.out_proj(out), weights.mean(dim=1)


class BiophysicalDomainTokenizer(nn.Module):
    """
    Tokenizes the 288-D global biophysical vector under three controlled schemes:
      - token_mode='domain5': 5 semantically distinct biophysical domain tokens:
          * Token 0 (AAC, 20-D): Amino Acid Composition [0:20]
          * Token 1 (CKSAAGP, 75-D): k-Spaced Biophysical Pair Frequencies [20:95]
          * Token 2 (Autocorr, 32-D): Lag-1..8 Physicochemical Autocorrelation [95:127]
          * Token 3 (CTD, 147-D): 7-Property Composition-Transition-Distribution [127:274]
          * Token 4 (Macro, 14-D): Macroscopic Amphipathic Indices (mu_H, Q, pI, Boman, N/C) [274:288]
      - token_mode='random5': Fixed random permutation (seed=2026) sliced into the exact same
        5 group sizes (20, 75, 32, 147, 14) with identical architecture and parameter count.
      - token_mode='flat': Whole 288-D vector projected via capacity-matched MLP without
        domain grouping.
    """
    def __init__(self, phys_dim: int = 288, d_model: int = 192, dropout: float = 0.15,
                 token_mode: str = "domain5", perm_seed: int = 2026):
        super().__init__()
        self.phys_dim = phys_dim
        self.d_model = d_model
        self.token_mode = token_mode
        self.slices = [(0, 20), (20, 95), (95, 127), (127, 274), (274, 288)]

        if token_mode == "random5":
            perm = np.random.RandomState(perm_seed).permutation(phys_dim)
            self.register_buffer("feature_perm", torch.tensor(perm, dtype=torch.long))
        else:
            self.register_buffer("feature_perm", torch.arange(phys_dim, dtype=torch.long))

        self.se_gate = nn.Sequential(
            nn.Linear(phys_dim, phys_dim // 3),
            nn.GELU(),
            nn.Linear(phys_dim // 3, phys_dim),
            nn.Sigmoid()
        )

        if token_mode in ("domain5", "random5"):
            self.domain_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(end - start, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU()
                ) for (start, end) in self.slices
            ])
            self.domain_emb = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
            self.domain_attn = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
            self.domain_norm = nn.LayerNorm(d_model)
            self.domain_pool_weights = nn.Parameter(torch.zeros(1, 5, 1))
        elif token_mode == "flat":
            # Capacity-matched flat projection MLP (~395K params matching 5-domain projection + self-attn)
            hidden_flat = int(d_model * 2.5)
            self.flat_mlp = nn.Sequential(
                nn.Linear(phys_dim, hidden_flat),
                nn.LayerNorm(hidden_flat),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_flat, hidden_flat),
                nn.LayerNorm(hidden_flat),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_flat, d_model),
                nn.LayerNorm(d_model),
                nn.GELU()
            )
        else:
            raise ValueError(f"Unknown token_mode: {token_mode}")

        self.highway = nn.Sequential(
            nn.Linear(phys_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )

    def forward(self, glob_phys: torch.Tensor):
        x_smooth = torch.asinh(glob_phys)
        x_gated = x_smooth * (0.5 + self.se_gate(x_smooth))
        hw = self.highway(x_gated)

        if self.token_mode in ("domain5", "random5"):
            x_ord = x_gated[:, self.feature_perm]
            tokens = []
            for idx, (start, end) in enumerate(self.slices):
                tokens.append(self.domain_proj[idx](x_ord[:, start:end]))
            T_phys = torch.stack(tokens, dim=1) + self.domain_emb  # (B, 5, d_model)
            attn_out, _ = self.domain_attn(T_phys, T_phys, T_phys)
            T_phys = self.domain_norm(T_phys + attn_out)
            w_pool = F.softmax(self.domain_pool_weights, dim=1)
            z_phys = (T_phys * w_pool).sum(dim=1) + hw
            return T_phys, z_phys
        else:
            z_flat = self.flat_mlp(x_gated)
            T_phys = z_flat.unsqueeze(1)  # (B, 1, d_model)
            z_phys = z_flat + hw
            return T_phys, z_phys


class BatchedExpertMLP(nn.Module):
    """
    Fused Batched Expert MLP using 3D Tensor Core GEMM (einsum) to execute
    all E experts in parallel on GPU.
    """
    def __init__(self, num_experts: int, d_model: int, dropout: float = 0.15,
                 orthogonal_init: bool = True):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.w1 = nn.Parameter(torch.empty(num_experts, d_model, d_model))
        self.b1 = nn.Parameter(torch.zeros(1, num_experts, d_model))
        self.w2 = nn.Parameter(torch.empty(num_experts, d_model, d_model))
        self.b2 = nn.Parameter(torch.zeros(1, num_experts, d_model))
        for e in range(num_experts):
            if orthogonal_init:
                nn.init.orthogonal_(self.w1[e], gain=1.0)
                nn.init.orthogonal_(self.w2[e], gain=0.8)
            else:
                nn.init.xavier_uniform_(self.w1[e])
                nn.init.xavier_uniform_(self.w2[e])
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.einsum("bd,edh->beh", x, self.w1) + self.b1
        h = self.drop(F.gelu(self.norm(h)))
        out = torch.einsum("bed,edh->beh", h, self.w2) + self.b2
        return F.gelu(out)


@torch.no_grad()
def compute_knn_memory_probs(mem_x_raw: torch.Tensor, mem_y: torch.Tensor,
                             query_x_raw: torch.Tensor, k: int = 25, temp: float = 12.0,
                             query_train_idx: torch.Tensor = None) -> torch.Tensor:
    """
    Standalone TabR-style biophysical cosine kNN retrieval probability estimator.
    Strictly masks exact self-index during training when query_train_idx is provided.
    """
    mem_n = F.normalize(torch.asinh(mem_x_raw.float()), dim=-1)
    q_n = F.normalize(torch.asinh(query_x_raw.float()), dim=-1)
    sim = torch.matmul(q_n, mem_n.T)  # (B, N_mem)
    if query_train_idx is not None:
        rows = torch.arange(query_x_raw.size(0), device=sim.device)
        sim[rows, query_train_idx] = -1e4
    else:
        sim = sim.masked_fill(sim > 0.9998, -1e4)
    k_eff = min(k, mem_n.size(0) - 1)
    top_v, top_i = torch.topk(sim, k=k_eff, dim=-1)
    w_mem = F.softmax(top_v * temp, dim=-1).unsqueeze(-1)
    mem_probs = (w_mem * mem_y[top_i]).sum(dim=1).clamp(min=1e-4, max=1.0 - 1e-4)
    return mem_probs


class PhysMTP_AMP(nn.Module):
    """
    PhysMTP-AMP: Domain-Grouped Physicochemical Representation and Task-Relation Modeling
    for Multilabel Peptide Activity Prediction.
    Supports fine-grained controlled comparisons across:
      - token_mode: 'domain5' | 'random5' | 'flat'
      - use_cross_attn: True (Bidirectional Cross-Modal Attention) | False (Direct Concat)
      - expert_mode: 'tc_moe' | 'cgc' | 'mmoe' | 'hard'
      - graph_mode: 'lcgr' | 'fixed_directed' | 'symmetric' | 'none'
      - use_proto_memory: True | False
    """
    def __init__(self, num_tasks: int, phys_dim: int = 288, d_model: int = 192,
                  num_shared_experts: int = 4, dropout: float = 0.18,
                  co_mat: torch.Tensor = None,
                  task_prior: torch.Tensor = None,
                  mem_x: torch.Tensor = None,
                  mem_y: torch.Tensor = None,
                  use_seq_stream: bool = True,
                  use_phys_stream: bool = True,
                  use_cross_attn: bool = True,
                  use_moe: bool = True,
                  use_graph_refine: bool = True,
                  use_proto_memory: bool = True,
                  token_mode: str = "domain5",
                  perm_seed: int = 2026,
                  expert_mode: str = None,
                  graph_mode: str = None,
                  max_len: int = 100):
        super().__init__()
        self.num_tasks = num_tasks
        self.d_model = d_model
        self.num_shared_experts = num_shared_experts
        self.use_seq_stream = use_seq_stream
        self.use_phys_stream = use_phys_stream
        self.use_cross_attn = use_cross_attn and use_seq_stream and use_phys_stream
        self.token_mode = token_mode

        # Resolve expert_mode and graph_mode backwards-compatibly
        if expert_mode is None:
            self.expert_mode = "tc_moe" if use_moe else "hard"
        else:
            self.expert_mode = expert_mode
        self.use_moe = (self.expert_mode != "hard")

        if graph_mode is None:
            self.graph_mode = "lcgr" if use_graph_refine else "none"
        else:
            self.graph_mode = graph_mode
        self.use_graph_refine = (self.graph_mode != "none")

        self.use_proto_memory = use_proto_memory and use_phys_stream

        if mem_x is not None and mem_y is not None and self.use_proto_memory:
            self.register_buffer("mem_x_norm", F.normalize(torch.asinh(mem_x.float()), dim=-1))
            self.register_buffer("mem_y", mem_y.float())
            self.has_memory = True
        else:
            self.has_memory = False
        self.mem_temp = nn.Parameter(torch.tensor(12.0))
        self.mem_weight_raw = nn.Parameter(torch.full((1, num_tasks), -0.2))

        # Fixed training-set label prevalence buffer for batch-invariant probability centering
        if task_prior is not None:
            self.register_buffer("task_prior", task_prior.float().view(1, num_tasks))
        else:
            self.register_buffer("task_prior", torch.full((1, num_tasks), 0.25))

        # --- Stream A: Sequence + Residue-Level Physicochemical Encoder ---
        self.aa_embed = nn.Embedding(22, d_model - 8, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.ms_conv1 = MultiScaleConvBlock(d_model, d_model, dropout=dropout)
        self.seq_self_attn = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
        self.seq_norm = nn.LayerNorm(d_model)
        self.seq_attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )

        # --- Stream B: Domain-Grouped Biophysical Tokenizer & Residual Highway ---
        self.phys_tokenizer = BiophysicalDomainTokenizer(
            phys_dim=phys_dim, d_model=d_model, dropout=dropout,
            token_mode=token_mode, perm_seed=perm_seed
        )

        # --- Base Dual-Stream Fusion & Bidirectional Cross-Modal Gated Refinement ---
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5)
        )
        self.phys_to_seq_attn = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
        self.seq_to_phys_attn = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
        self.cross_norm1 = nn.LayerNorm(d_model)
        self.cross_norm2 = nn.LayerNorm(d_model)
        self.p2s_domain_pool = nn.Linear(d_model, 1)
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.cross_refine_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        self.cross_alpha = nn.Parameter(torch.tensor(0.35))

        # --- Multi-Task Expert Decoupling Layer (TC-MoE / CGC / MMoE / Hard-Sharing) ---
        ortho = (self.expert_mode == "tc_moe")
        if self.expert_mode == "mmoe":
            total_experts = num_shared_experts
            gate_out_dim = num_tasks * num_shared_experts
        else:
            total_experts = num_shared_experts + num_tasks
            gate_out_dim = num_tasks * (num_shared_experts + 1)

        self.batched_experts = BatchedExpertMLP(total_experts, d_model, dropout=dropout, orthogonal_init=ortho)
        self.fused_gates = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, gate_out_dim)
        )
        self.hard_shared_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Vectorized initial task heads: (T, d_model)
        self.task_head_w = nn.Parameter(torch.randn(num_tasks, d_model) * (1.0 / math.sqrt(d_model)))
        self.task_head_b = nn.Parameter(torch.zeros(1, num_tasks))

        # --- Directed Label Co-occurrence Graph Refinement (LCGR) ---
        # A_prior[i, j] = P(T_j = 1 | T_i = 1) (directed transition from source task i -> target task j)
        if co_mat is not None:
            adj = co_mat.clone().float()
            adj.fill_diagonal_(0.0)
            if self.graph_mode == "symmetric":
                adj = 0.5 * (adj + adj.T)
            # Column-normalize incoming edges into target task j so sum_i A_ij = 1
            col_sum = adj.sum(dim=0, keepdim=True).clamp(min=1e-6)
            adj = adj / col_sum
            self.register_buffer("prior_adj", adj)
        else:
            self.register_buffer("prior_adj", torch.zeros(num_tasks, num_tasks))

        self.delta_adj = nn.Parameter(torch.zeros(num_tasks, num_tasks))
        self.graph_feat_proj = nn.Linear(d_model, d_model)
        self.graph_prob_proj = nn.Linear(num_tasks, num_tasks, bias=False)
        nn.init.zeros_(self.graph_prob_proj.weight)
        self.graph_head_w = nn.Parameter(torch.randn(num_tasks, d_model) * (1.0 / math.sqrt(d_model)))
        self.graph_head_b = nn.Parameter(torch.zeros(1, num_tasks))
        self.graph_alpha = nn.Parameter(torch.tensor(0.30))

    def forward(self, tokens: torch.Tensor, res_phys: torch.Tensor,
                glob_phys: torch.Tensor, return_details: bool = False,
                return_aux: bool = False, query_train_idx: torch.Tensor = None):
        B, L = tokens.shape
        mask = (tokens == 0)
        valid_f = (~mask).to(glob_phys.dtype).unsqueeze(-1)

        # 1. Sequence Stream
        if self.use_seq_stream:
            aa_emb = self.aa_embed(tokens)
            seq_in = (torch.cat([aa_emb, res_phys], dim=-1) + self.pos_embed[:, :L, :]) * valid_f
            h_seq = self.ms_conv1(seq_in) * valid_f
            sa_out, _ = self.seq_self_attn(h_seq, h_seq, h_seq, key_padding_mask=mask, return_weights=False)
            h_seq = self.seq_norm(h_seq + sa_out) * valid_f

            attn_scores = self.seq_attn_pool(h_seq).squeeze(-1).masked_fill(mask, -1e4)
            seq_attn_weights = F.softmax(attn_scores, dim=-1)
            z_seq_attn = torch.bmm(seq_attn_weights.unsqueeze(1), h_seq).squeeze(1)
            z_seq_max = h_seq.masked_fill(mask.unsqueeze(-1), -1e4).max(dim=1)[0]
            z_seq = 0.65 * z_seq_attn + 0.35 * z_seq_max
        else:
            h_seq = None
            seq_attn_weights = None
            z_seq = torch.zeros(B, self.d_model, device=tokens.device, dtype=glob_phys.dtype)

        # 2. Biophysical Stream
        if self.use_phys_stream:
            phys_tokens, z_phys = self.phys_tokenizer(glob_phys)
        else:
            phys_tokens = None
            z_phys = torch.zeros(B, self.d_model, device=tokens.device, dtype=glob_phys.dtype)

        # 3. Dual-Stream Base Fusion + Bidirectional Cross-Modal Gated Residual Refinement
        if self.use_seq_stream and self.use_phys_stream:
            z_base = self.fusion_proj(torch.cat([z_seq, z_phys], dim=-1)) + 0.5 * (z_seq + z_phys)
            if self.use_cross_attn:
                # (a) Biophysical Domain Tokens query Residue Sequence Motifs
                p2s_out, cross_weights = self.phys_to_seq_attn(
                    query=phys_tokens, key=h_seq, value=h_seq, key_padding_mask=mask,
                    return_weights=return_details
                )
                T_p2s = self.cross_norm1(phys_tokens + p2s_out)
                w_dom = F.softmax(self.p2s_domain_pool(T_p2s), dim=1)
                z_p2s = (w_dom * T_p2s).sum(dim=1)

                # (b) Sequence Global Token queries Biophysical Domain Tokens
                s2p_out, _ = self.seq_to_phys_attn(
                    query=z_seq.unsqueeze(1), key=phys_tokens, value=phys_tokens,
                    return_weights=False
                )
                z_s2p = self.cross_norm2(z_seq + s2p_out.squeeze(1))

                gate = self.gate_net(torch.cat([z_s2p, z_p2s], dim=-1))
                z_cross = self.cross_refine_proj(gate * z_s2p + (1.0 - gate) * z_p2s)
                alpha_c = torch.clamp(self.cross_alpha, 0.05, 0.65)
                z_fused = z_base + alpha_c * z_cross
            else:
                cross_weights = None
                z_fused = z_base
        elif self.use_seq_stream:
            cross_weights = None
            z_fused = z_seq
        else:
            cross_weights = None
            z_fused = z_phys

        # 4. Multi-Task Expert Routing (TC-MoE / CGC / MMoE / Hard-Sharing)
        moe_div_loss = None
        if self.expert_mode in ("tc_moe", "cgc"):
            all_exp_outs = self.batched_experts(z_fused)
            shared_outs = all_exp_outs[:, :self.num_shared_experts, :]
            spec_outs = all_exp_outs[:, self.num_shared_experts:, :]

            moe_w = F.softmax(
                self.fused_gates(z_fused).view(B, self.num_tasks, self.num_shared_experts + 1),
                dim=-1
            )
            w_shared = moe_w[:, :, :self.num_shared_experts]
            w_spec = moe_w[:, :, self.num_shared_experts:]

            H_tasks = 0.65 * (torch.einsum("btk,bkd->btd", w_shared, shared_outs) + w_spec * spec_outs) + 0.55 * z_fused.unsqueeze(1)

            if self.training and self.expert_mode == "tc_moe":
                # Conditionally normalize within shared experts so load balancing does not suppress w_spec
                w_shared_cond = w_shared / w_shared.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                mean_usage = w_shared_cond.mean(dim=(0, 1))  # (K_s,)
                target_u = 1.0 / self.num_shared_experts
                moe_div_loss = ((mean_usage - target_u) ** 2).sum() * self.num_shared_experts
        elif self.expert_mode == "mmoe":
            shared_outs = self.batched_experts(z_fused)  # (B, K_s, D)
            moe_w = F.softmax(
                self.fused_gates(z_fused).view(B, self.num_tasks, self.num_shared_experts),
                dim=-1
            )
            H_tasks = 0.65 * torch.einsum("btk,bkd->btd", moe_w, shared_outs) + 0.55 * z_fused.unsqueeze(1)
        else:
            moe_w = None
            h_shared = 0.5 * self.hard_shared_mlp(z_fused) + 0.5 * z_fused
            H_tasks = h_shared.unsqueeze(1).expand(B, self.num_tasks, self.d_model)

        init_logits = torch.einsum("btd,td->bt", H_tasks, self.task_head_w) + self.task_head_b

        # 5. Directed Label Co-occurrence Graph Refinement (LCGR)
        if self.use_graph_refine:
            if self.graph_mode == "lcgr":
                eff_adj = F.relu(self.prior_adj + 0.15 * torch.tanh(self.delta_adj))
            else:
                eff_adj = self.prior_adj
            init_probs = torch.sigmoid(init_logits)  # (B, T)
            # Source i -> Target j propagation: target j aggregates over source i via eff_adj[i, j] (i.e. eff_adj.T @ src)
            src_emb = self.graph_feat_proj(H_tasks * init_probs.unsqueeze(-1))  # (B, T_src, D)
            msg_emb = torch.matmul(eff_adj.T.unsqueeze(0), src_emb)  # (B, T_tgt, D)
            H_refined = F.gelu(H_tasks + msg_emb)
            delta_emb = torch.einsum("btd,td->bt", H_refined, self.graph_head_w) + self.graph_head_b

            # Batch-invariant probability centering using training prior prevalence
            centered_probs = init_probs - self.task_prior.to(init_probs.dtype)
            delta_prob = torch.matmul(centered_probs, eff_adj)
            if self.graph_mode == "lcgr":
                delta_prob = delta_prob + 0.1 * self.graph_prob_proj(centered_probs)
            alpha_g = torch.clamp(self.graph_alpha, 0.05, 0.60)
            param_logits = init_logits + alpha_g * (0.7 * delta_emb + 0.3 * delta_prob)
        else:
            eff_adj = None
            param_logits = init_logits

        # 6. Decoupled Biophysical Prototype Memory Module (BPM)
        if self.use_proto_memory and self.has_memory:
            with torch.no_grad():
                x_n = F.normalize(torch.asinh(glob_phys.float()), dim=-1)
                sim = torch.matmul(x_n, self.mem_x_norm.T)
                if query_train_idx is not None:
                    rows = torch.arange(B, device=sim.device)
                    sim[rows, query_train_idx] = -1e4
                else:
                    sim = sim.masked_fill(sim > 0.9998, -1e4)
                k_eff = min(25, self.mem_x_norm.size(0) - 1)
                top_v, top_i = torch.topk(sim, k=k_eff, dim=-1)
            temp = torch.clamp(self.mem_temp, 5.0, 20.0)
            w_mem = F.softmax(top_v * temp, dim=-1).unsqueeze(-1)
            mem_probs = (w_mem * self.mem_y[top_i]).sum(dim=1).clamp(min=1e-4, max=1.0 - 1e-4)
            mem_logits = torch.log(mem_probs / (1.0 - mem_probs))
            beta_mem = 0.08 + 0.16 * torch.sigmoid(self.mem_weight_raw)
            final_logits = (1.0 - beta_mem) * param_logits + beta_mem * mem_logits
        else:
            final_logits = param_logits

        if return_details:
            return final_logits, {
                "z_fused": z_fused,
                "H_tasks": H_tasks,
                "seq_attn": seq_attn_weights,
                "cross_attn": cross_weights,
                "moe_weights": moe_w,
                "eff_adj": eff_adj
            }
        if return_aux:
            return final_logits, init_logits, moe_div_loss
        return final_logits


class ESM2_MTL_Baseline(nn.Module):
    """
    Pretrained Protein Language Model Baseline:
    Uses frozen facebook/esm2_t33_650M_UR50D (650M parameters, Layer 33 1280-D representations)
    with a two-stage residual LayerNorm-GELU multi-task projection network.
    """
    def __init__(self, num_tasks: int, esm_dim: int = 1280, d_model: int = 256, dropout: float = 0.25):
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Linear(esm_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.res_block = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.head = nn.Linear(d_model, num_tasks)

    def forward(self, tokens, res_phys, glob_phys, esm_emb: torch.Tensor = None):
        h = self.proj_in(esm_emb)
        h = h + 0.5 * self.res_block(h)
        return self.head(h)


class MLP_Phys_MTL_Baseline(nn.Module):
    """Baseline: Multi-Task Deep Residual MLP on Full 288-D Biophysical Features."""
    def __init__(self, num_tasks: int, phys_dim: int = 288, d_model: int = 192, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(phys_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_tasks)
        )

    def forward(self, tokens, res_phys, glob_phys, esm_emb=None):
        return self.net(glob_phys)


class MultiAMP_CNN_Baseline(nn.Module):
    """Baseline: Re-implemented 1D-CNN Multi-Task Architecture (CNN-MTL Re-impl.)."""
    def __init__(self, num_tasks: int, d_model: int = 192, dropout: float = 0.3):
        super().__init__()
        self.embed = nn.Embedding(22, d_model, padding_idx=0)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.bn = nn.BatchNorm1d(d_model)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_tasks)
        )

    def forward(self, tokens, res_phys, glob_phys, esm_emb=None):
        x = self.embed(tokens).transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = self.drop(F.relu(self.bn(self.conv2(x))))
        x = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        return self.fc(x)


class BiLSTM_MTL_Baseline(nn.Module):
    """Baseline: Re-implemented BiLSTM + Attention Multi-Task Architecture (BiLSTM-Att-MTL Re-impl.)."""
    def __init__(self, num_tasks: int, d_model: int = 192, dropout: float = 0.3):
        super().__init__()
        self.embed = nn.Embedding(22, d_model, padding_idx=0)
        self.lstm = nn.LSTM(d_model, d_model // 2, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.attn = nn.Linear(d_model, 1)
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_tasks)
        )

    def forward(self, tokens, res_phys, glob_phys, esm_emb=None):
        mask = (tokens == 0)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=tokens.is_cuda):
            x = self.embed(tokens)
            out, _ = self.lstm(x)
            scores = self.attn(out).squeeze(-1).masked_fill(mask, -1e4)
            w = F.softmax(scores, dim=-1)
            pooled = torch.bmm(w.unsqueeze(1), out).squeeze(1)
            return self.fc(pooled)


class Transformer_MTL_Baseline(nn.Module):
    """Baseline: Re-implemented Transformer Encoder + ASL Multi-Task Architecture (TransImb-MTL Re-impl.)."""
    def __init__(self, num_tasks: int, d_model: int = 192, dropout: float = 0.3, max_len: int = 100):
        super().__init__()
        self.embed = nn.Embedding(22, d_model, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.attn1 = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.attn2 = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_tasks)
        )

    def forward(self, tokens, res_phys, glob_phys, esm_emb=None):
        mask = (tokens == 0)
        x = self.embed(tokens) + self.pos_embed[:, :tokens.size(1), :]
        a1, _ = self.attn1(x, x, x, key_padding_mask=mask)
        x = self.norm1(x + a1)
        x = self.norm2(x + self.ffn1(x))
        a2, _ = self.attn2(x, x, x, key_padding_mask=mask)
        out = self.norm3(x + a2)
        valid = (~mask).to(out.dtype).unsqueeze(-1)
        pooled = (out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.fc(pooled)


# ==============================================================================
# Route 1: HADR-AMP (Homology-Aware Dual-Manifold In-Context Retrieval Network)
# & Controlled Numerical Encoding / Dual-Stream Baselines
# ==============================================================================

class QuantilePLE(nn.Module):
    """
    Quantile Piecewise-Linear Encoding (Q-PLE) for continuous biophysical descriptors.
    Maps each scalar descriptor x_d into a B-bin piecewise-linear activation vector in [0, 1]^B
    using empirical training quantiles, endowing neural layers with axis-aligned threshold-splitting
    inductive bias analogous to decision trees while remaining fully differentiable.
    """
    def __init__(self, num_features: int, num_bins: int = 8):
        super().__init__()
        self.num_features = num_features
        self.num_bins = num_bins
        self.register_buffer("bin_low", torch.zeros(1, num_features, num_bins))
        self.register_buffer("bin_width", torch.ones(1, num_features, num_bins))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, x_train: torch.Tensor):
        q_edges = torch.linspace(0.02, 0.98, self.num_bins + 1, device=x_train.device)
        quantiles = torch.quantile(x_train, q_edges, dim=0)  # (B+1, D)
        low = quantiles[:-1, :].T.unsqueeze(0)               # (1, D, B)
        high = quantiles[1:, :].T.unsqueeze(0)               # (1, D, B)
        width = (high - low).clamp(min=1e-4)
        self.bin_low.copy_(low)
        self.bin_width.copy_(width)
        self.fitted.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_exp = x.unsqueeze(-1)
        ple = torch.clamp((x_exp - self.bin_low) / self.bin_width, 0.0, 1.0)
        return ple.reshape(x.size(0), -1)


class UniformPLE(nn.Module):
    """
    Uniform Piecewise-Linear Encoding (Uniform-PLE) controlled baseline.
    Splits each feature range [p_2%, p_98%] into B equal-width intervals rather than empirical quantiles.
    """
    def __init__(self, num_features: int, num_bins: int = 8):
        super().__init__()
        self.num_features = num_features
        self.num_bins = num_bins
        self.register_buffer("bin_low", torch.zeros(1, num_features, num_bins))
        self.register_buffer("bin_width", torch.ones(1, num_features, num_bins))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, x_train: torch.Tensor):
        q_min = torch.quantile(x_train, 0.02, dim=0)  # (D,)
        q_max = torch.quantile(x_train, 0.98, dim=0)  # (D,)
        steps = torch.linspace(0.0, 1.0, self.num_bins + 1, device=x_train.device).unsqueeze(1)  # (B+1, 1)
        edges = q_min.unsqueeze(0) + steps * (q_max - q_min).unsqueeze(0)  # (B+1, D)
        low = edges[:-1, :].T.unsqueeze(0)
        high = edges[1:, :].T.unsqueeze(0)
        width = (high - low).clamp(min=1e-4)
        self.bin_low.copy_(low)
        self.bin_width.copy_(width)
        self.fitted.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_exp = x.unsqueeze(-1)
        ple = torch.clamp((x_exp - self.bin_low) / self.bin_width, 0.0, 1.0)
        return ple.reshape(x.size(0), -1)


class PeriodicNumericalEncoding(nn.Module):
    """
    Fourier Periodic Numerical Embeddings (Gorishniy et al., NeurIPS 2022) controlled baseline.
    Maps each scalar feature x_d to [sin(2*pi*c_k*x_d), cos(2*pi*c_k*x_d)]_{k=1..K}.
    """
    def __init__(self, num_features: int, num_freqs: int = 4, sigma: float = 0.5):
        super().__init__()
        self.num_features = num_features
        self.num_freqs = num_freqs
        self.freqs = nn.Parameter(torch.randn(1, num_features, num_freqs) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs
        out = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)
        return out.reshape(x.size(0), -1)


class PLM_Phys_CrossAttn_Baseline(nn.Module):
    """
    Modern Parametric Dual-Stream Baseline (2025-2026 MAPLE / CAMERA Paradigm):
    Combines frozen ESM-2 (650M, 1280-D) evolutionary representations with 5-domain physicochemical
    tokens via bidirectional cross-modal attention and task-specific expert heads (without Q-PLE or
    Dual-Manifold In-Context Prototype Retrieval).
    """
    def __init__(self, num_tasks: int, phys_dim: int = 288, esm_dim: int = 1280, d_model: int = 256, dropout: float = 0.22):
        super().__init__()
        self.num_tasks = num_tasks
        self.d_model = d_model
        self.slices = [(0, 20), (20, 95), (95, 127), (127, 274), (274, 288)]

        self.phys_tokens = nn.ModuleList([
            nn.Sequential(
                nn.Linear(en - st, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for (st, en) in self.slices
        ])
        self.esm_tokens = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Dropout(dropout),
            nn.Linear(esm_dim, d_model * 4),
            nn.GELU()
        )
        self.cross_p2e = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
        self.cross_e2p = FlashMultiHeadAttention(d_model, n_heads=4, dropout=dropout)
        self.norm_p = nn.LayerNorm(d_model)
        self.norm_e = nn.LayerNorm(d_model)

        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1)
            ) for _ in range(num_tasks)
        ])

    def forward(self, tokens, res_phys, glob_phys, esm_emb: torch.Tensor = None):
        B = glob_phys.size(0)
        p_tok = torch.stack([proj(glob_phys[:, st:en]) for proj, (st, en) in zip(self.phys_tokens, self.slices)], dim=1)  # (B, 5, D)
        e_tok = self.esm_tokens(esm_emb).view(B, 4, self.d_model)  # (B, 4, D)

        p_att, _ = self.cross_p2e(p_tok, e_tok, e_tok)
        e_att, _ = self.cross_e2p(e_tok, p_tok, p_tok)
        p_pool = self.norm_p(p_tok + p_att).mean(dim=1)
        e_pool = self.norm_e(e_tok + e_att).mean(dim=1)

        z = self.fusion(torch.cat([p_pool, e_pool], dim=-1)) + 0.5 * (p_pool + e_pool)
        return torch.cat([h(z) for h in self.heads], dim=-1)


class LabelCooccurrenceGraphRefiner(nn.Module):
    """
    Standalone Directed Label Co-occurrence Graph Refiner (LCGR-style) for controlled comparison
    against instance-level Dual-Manifold In-Context Prototype Retrieval.
    """
    def __init__(self, num_tasks: int, d_model: int, co_mat: torch.Tensor = None, graph_mode: str = "lcgr"):
        super().__init__()
        self.num_tasks = num_tasks
        self.d_model = d_model
        if co_mat is not None:
            adj = co_mat.clone().float()
            adj.fill_diagonal_(0.0)
            if graph_mode == "symmetric":
                adj = 0.5 * (adj + adj.T)
            col_sum = adj.sum(dim=0, keepdim=True).clamp(min=1e-6)
            adj = adj / col_sum
            self.register_buffer("prior_adj", adj)
        else:
            self.register_buffer("prior_adj", torch.zeros(num_tasks, num_tasks))

        self.delta_adj = nn.Parameter(torch.zeros(num_tasks, num_tasks))
        self.graph_feat_proj = nn.Linear(d_model, d_model)
        self.graph_head_w = nn.Parameter(torch.randn(num_tasks, d_model) * (1.0 / math.sqrt(d_model)))
        self.graph_head_b = nn.Parameter(torch.zeros(1, num_tasks))
        self.graph_alpha = nn.Parameter(torch.tensor(0.25))

    def forward(self, task_embs: torch.Tensor, init_logits: torch.Tensor):
        eye = torch.eye(self.num_tasks, device=task_embs.device)
        eff_adj = F.relu(self.prior_adj + 0.15 * torch.tanh(self.delta_adj) * (1.0 - eye))
        eff_adj = eff_adj / eff_adj.sum(dim=0, keepdim=True).clamp(min=1e-6)
        msg = F.silu(torch.einsum("ij,bjd->bid", eff_adj, self.graph_feat_proj(task_embs)))
        delta_logits = (msg * self.graph_head_w.unsqueeze(0)).sum(dim=-1) + self.graph_head_b
        alpha = torch.sigmoid(self.graph_alpha)
        return init_logits + alpha * delta_logits, eff_adj


class HADR_AMP(nn.Module):
    """
    Homology-Aware Dual-Manifold In-Context Retrieval Network (HADR-AMP):
    1. Quantile Piecewise-Linear Biophysical Encoding (Q-PLE) + Frozen ESM-2 (650M) Evolutionary Stream.
    2. Differentiable Dual-Manifold In-Context Multi-Label Prototype Retrieval (DM-ICR) operating jointly
       across Biophysical and Evolutionary manifolds with Leave-One-Out masking and Multi-Label Context
       Value Aggregation (W_Y * y_i).
    3. Prior-Anchored Residual Homology-Density Arbitration Gate (PA-HD-Gate) that dynamically modulates
       parametric generalization and multi-scale non-parametric retrieval according to local support
       density, retrieval entropy, and inter-manifold consensus.
    """
    def __init__(
        self,
        num_tasks: int,
        phys_dim: int = 288,
        esm_dim: int = 1280,
        d_model: int = 256,
        num_bins: int = 8,
        phys_encoding_mode: str = "qple",      # 'qple', 'uniform_ple', 'periodic', 'domain5', 'linear'
        retrieval_mode: str = "dual_manifold", # 'dual_manifold', 'single_phys', 'single_esm', 'posthoc_knn', 'static_gcn', 'none'
        gate_mode: str = "prior_anchored_hd",  # 'prior_anchored_hd', 'fixed', 'unconstrained_mlp', 'no_hom_dropout'
        use_label_ctx: bool = True,
        use_esm2: bool = True,
        use_phys: bool = True,
        top_k: int = 32,
        hom_dropout_p: float = 0.15,
        co_mat: torch.Tensor = None
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.phys_dim = phys_dim
        self.esm_dim = esm_dim
        self.d_model = d_model
        self.num_bins = num_bins
        self.phys_encoding_mode = phys_encoding_mode
        self.retrieval_mode = retrieval_mode
        self.gate_mode = gate_mode
        self.use_label_ctx = use_label_ctx
        self.use_esm2 = use_esm2
        self.use_phys = use_phys
        self.top_k = top_k
        self.hom_dropout_p = 0.0 if gate_mode == "no_hom_dropout" else hom_dropout_p

        # 1. Biophysical Stream Numerical Encoder
        self.slices = [(0, 20), (20, 95), (95, 127), (127, 274), (274, 288)]
        if phys_encoding_mode == "qple":
            self.ple = QuantilePLE(phys_dim, num_bins=num_bins)
            phys_in_dim = phys_dim * num_bins + phys_dim
        elif phys_encoding_mode == "uniform_ple":
            self.ple = UniformPLE(phys_dim, num_bins=num_bins)
            phys_in_dim = phys_dim * num_bins + phys_dim
        elif phys_encoding_mode == "periodic":
            self.ple = PeriodicNumericalEncoding(phys_dim, num_freqs=num_bins // 2)
            phys_in_dim = phys_dim * num_bins + phys_dim
        else:
            self.ple = None
            phys_in_dim = phys_dim

        if phys_encoding_mode == "domain5":
            self.domain5_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(en - st, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                    nn.Dropout(0.20),
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU()
                ) for (st, en) in self.slices
            ])
            self.phys_encoder = nn.Sequential(
                nn.Linear(d_model * 5, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU()
            )
        else:
            self.domain5_projs = None
            self.phys_encoder = nn.Sequential(
                nn.Linear(phys_in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU()
            )
        self.phys_in_dim = phys_in_dim

        # 2. Evolutionary PLM Stream (ESM-2 650M)
        self.esm_encoder = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Dropout(0.25),
            nn.Linear(esm_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU()
        )

        # Modality Gated Fusion for Parametric Representation
        self.param_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.20)
        )

        # Learned Metric Projections for Dual-Manifold In-Context Retrieval
        self.phys_metric_proj = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128)
        )
        self.esm_metric_proj = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128)
        )

        # Multi-Label Context Value Embedding (maps neighbor multi-label probabilities + density stats to latent context)
        self.label_ctx_proj = nn.Sequential(
            nn.Linear(num_tasks * 4 + 8, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model)
        )

        # Optional Static GCN for controlled comparison (retrieval_mode == 'static_gcn')
        if retrieval_mode == "static_gcn":
            self.static_gcn = LabelCooccurrenceGraphRefiner(num_tasks, d_model, co_mat=co_mat, graph_mode="lcgr")
        else:
            self.static_gcn = None

        # Parametric Task Heads
        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(d_model // 2, 1)
            ) for _ in range(num_tasks)
        ])

        # Multi-scale learnable temperatures for 4 retrieval kernels:
        # K1: Fine-Biophysical (t=12), K2: Broad-Biophysical (t=28), K3: Learned Joint Metric (t=16), K4: Evolutionary ESM-2 (t=24)
        self.log_temps = nn.Parameter(torch.log(torch.tensor([12.0, 28.0, 16.0, 24.0])))

        # Prior-Anchored Residual Homology-Density Gate (PA-HD-Gate)
        self.hd_gate_net = nn.Sequential(
            nn.Linear(d_model + 8 + num_tasks * 4, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, num_tasks * 5)
        )
        # Initialize last layer of residual gate near zero so it starts anchored at the optimal prior
        nn.init.zeros_(self.hd_gate_net[-1].weight)
        nn.init.zeros_(self.hd_gate_net[-1].bias)

        # Support Memory Bank Buffers
        self.register_buffer("mem_phys_raw", torch.zeros(0, phys_dim))
        self.register_buffer("mem_phys_norm", torch.zeros(0, phys_dim))
        self.register_buffer("mem_phys_pre", torch.zeros(0, phys_in_dim))
        self.register_buffer("mem_esm_raw", torch.zeros(0, esm_dim))
        self.register_buffer("mem_esm_norm", torch.zeros(0, esm_dim))
        self.register_buffer("mem_labels", torch.zeros(0, num_tasks))
        self.memory_ready = False
        self._train_step_count = 0
        self._cached_m_mp = None
        self._cached_m_me = None

    def _preprocess_phys(self, x_phys: torch.Tensor) -> torch.Tensor:
        if self.ple is not None:
            return torch.cat([x_phys, self.ple(x_phys)], dim=-1)
        return x_phys

    @torch.no_grad()
    def build_support_memory(self, x_phys: torch.Tensor, x_esm: torch.Tensor, y_labels: torch.Tensor):
        if self.ple is not None and hasattr(self.ple, "fitted") and not bool(self.ple.fitted.item()):
            self.ple.fit(x_phys)
        self.mem_phys_raw = x_phys.detach().clone()
        self.mem_phys_norm = F.normalize(self.mem_phys_raw, p=2, dim=-1)
        if self.phys_encoding_mode in ("qple", "uniform_ple"):
            self.mem_phys_pre = self._preprocess_phys(self.mem_phys_raw).detach().clone()
        else:
            self.mem_phys_pre = self.mem_phys_raw
        self.mem_esm_raw = x_esm.detach().clone()
        self.mem_esm_norm = F.normalize(self.mem_esm_raw, p=2, dim=-1)
        self.mem_labels = y_labels.detach().clone()
        self.memory_ready = True
        self._train_step_count = 0
        self._cached_m_mp = None
        self._cached_m_me = None

    def encode_phys_stream(self, x_phys: torch.Tensor, precomputed_in: torch.Tensor = None) -> torch.Tensor:
        if not self.use_phys:
            return torch.zeros(x_phys.size(0), self.d_model, device=x_phys.device)
        if self.phys_encoding_mode == "domain5":
            toks = [proj(x_phys[:, st:en]) for proj, (st, en) in zip(self.domain5_projs, self.slices)]
            return self.phys_encoder(torch.cat(toks, dim=-1))
        if precomputed_in is not None and self.phys_encoding_mode in ("qple", "uniform_ple"):
            x_in = precomputed_in
        else:
            x_in = self._preprocess_phys(x_phys)
        return self.phys_encoder(x_in)

    def encode_modalities(self, x_phys: torch.Tensor, x_esm: torch.Tensor):
        h_phys = self.encode_phys_stream(x_phys)
        if self.use_esm2:
            h_esm = self.esm_encoder(x_esm)
        else:
            h_esm = torch.zeros(x_phys.size(0), self.d_model, device=x_phys.device)
        z_param = self.param_fusion(torch.cat([h_phys, h_esm], dim=-1)) + 0.5 * (h_phys + h_esm)
        return h_phys, h_esm, z_param

    def retrieve_dual_manifold_context(
        self,
        q_phys_raw: torch.Tensor,
        q_esm_raw: torch.Tensor,
        q_h_phys: torch.Tensor,
        q_h_esm: torch.Tensor,
        query_indices: torch.Tensor = None,
        apply_hom_dropout: bool = False
    ):
        B = q_phys_raw.size(0)
        N_mem = self.mem_phys_raw.size(0)
        K = min(self.top_k, N_mem - 1)

        # 1. Raw Biophysical Cosine Similarity
        q_p_norm = F.normalize(q_phys_raw, p=2, dim=-1)
        sim_phys_raw = torch.matmul(q_p_norm, self.mem_phys_norm.T)

        # 2. Raw Evolutionary ESM-2 Cosine Similarity
        q_e_norm = F.normalize(q_esm_raw, p=2, dim=-1)
        sim_esm_raw = torch.matmul(q_e_norm, self.mem_esm_norm.T)

        # 3. Learned Joint Metric Similarity
        if self.retrieval_mode == "posthoc_knn":
            sim_learned = sim_phys_raw
        else:
            need_refresh = (not self.training) or (self._cached_m_mp is None) or (self._train_step_count % 6 == 0)
            if need_refresh:
                with torch.no_grad():
                    m_h_phys = self.encode_phys_stream(self.mem_phys_raw, precomputed_in=self.mem_phys_pre)
                    m_h_esm = self.esm_encoder(self.mem_esm_raw) if self.use_esm2 else torch.zeros(N_mem, self.d_model, device=q_phys_raw.device)
                    m_mp = F.normalize(self.phys_metric_proj(m_h_phys), p=2, dim=-1)
                    m_me = F.normalize(self.esm_metric_proj(m_h_esm), p=2, dim=-1)
                    if self.training:
                        self._cached_m_mp = m_mp
                        self._cached_m_me = m_me
            else:
                m_mp = self._cached_m_mp
                m_me = self._cached_m_me
            if self.training and not apply_hom_dropout:
                self._train_step_count += 1
            q_mp = F.normalize(self.phys_metric_proj(q_h_phys), p=2, dim=-1)
            q_me = F.normalize(self.esm_metric_proj(q_h_esm), p=2, dim=-1)

            if self.use_phys and self.use_esm2 and self.retrieval_mode == "dual_manifold":
                sim_learned = 0.55 * torch.matmul(q_mp, m_mp.T) + 0.45 * torch.matmul(q_me, m_me.T)
            elif self.retrieval_mode == "single_esm" or not self.use_phys:
                sim_learned = torch.matmul(q_me, m_me.T)
            else:
                sim_learned = torch.matmul(q_mp, m_mp.T)

        # Enforce Single-Manifold constraints if requested
        if self.retrieval_mode in ("single_phys", "posthoc_knn") or not self.use_esm2:
            sim_esm_raw = sim_phys_raw
        elif self.retrieval_mode == "single_esm" or not self.use_phys:
            sim_phys_raw = sim_esm_raw

        # Leave-One-Out exact self-masking during training
        mask = torch.zeros_like(sim_phys_raw, dtype=torch.bool)
        if self.training:
            if query_indices is not None:
                rows = torch.arange(B, device=q_phys_raw.device)
                valid = (query_indices >= 0) & (query_indices < N_mem)
                mask[rows[valid], query_indices[valid]] = True
            else:
                mask = mask | (sim_phys_raw > 0.9999)

            if apply_hom_dropout and self.hom_dropout_p > 0:
                drop_hom = (torch.rand(B, 1, device=q_phys_raw.device) < self.hom_dropout_p)
                high_hom_mask = (sim_phys_raw > 0.88) | (sim_esm_raw > 0.97)
                mask = mask | (drop_hom & high_hom_mask)

        sim_p_masked = sim_phys_raw.masked_fill(mask, -1e4)
        sim_e_masked = sim_esm_raw.masked_fill(mask, -1e4)
        sim_l_masked = sim_learned.masked_fill(mask, -1e4)

        temps = torch.exp(self.log_temps).clamp(4.0, 60.0)

        # Kernel 1: Fine-scale Biophysical kNN (K=15)
        v1, idx1 = torch.topk(sim_p_masked, k=min(15, K), dim=-1)
        w1 = F.softmax(v1 * temps[0], dim=-1)
        p1 = torch.einsum("bk,bkc->bc", w1, self.mem_labels[idx1])

        # Kernel 2: Broad-scale Biophysical kNN (K=top_k)
        v2, idx2 = torch.topk(sim_p_masked, k=K, dim=-1)
        w2 = F.softmax(v2 * temps[1], dim=-1)
        p2 = torch.einsum("bk,bkc->bc", w2, self.mem_labels[idx2])

        # Kernel 3: Learned Joint Metric Retrieval (K=25)
        v3, idx3 = torch.topk(sim_l_masked, k=min(25, K), dim=-1)
        w3 = F.softmax(v3 * temps[2], dim=-1)
        p3 = torch.einsum("bk,bkc->bc", w3, self.mem_labels[idx3])

        # Kernel 4: Evolutionary ESM-2 Retrieval (K=25)
        v4, idx4 = torch.topk(sim_e_masked, k=min(25, K), dim=-1)
        w4 = F.softmax(v4 * temps[3], dim=-1)
        p4 = torch.einsum("bk,bkc->bc", w4, self.mem_labels[idx4])

        # 8 Homology-Density & Manifold-Agreement Features
        s_p_max = v2[:, 0:1]
        s_p_mean = v2.mean(dim=-1, keepdim=True)
        s_p_std = v2.std(dim=-1, keepdim=True)
        s_e_max = v4[:, 0:1]
        s_e_mean = v4.mean(dim=-1, keepdim=True)
        ent_p = -(w2 * torch.log(w2.clamp(min=1e-7))).sum(dim=-1, keepdim=True)
        ent_e = -(w4 * torch.log(w4.clamp(min=1e-7))).sum(dim=-1, keepdim=True)
        disagree = torch.abs(p2 - p4).mean(dim=-1, keepdim=True)

        density_stats = torch.cat([s_p_max, s_p_mean, s_p_std, s_e_max, s_e_mean, ent_p, ent_e, disagree], dim=-1)
        return [p1, p2, p3, p4], density_stats

    def compute_arbitrated_logits(
        self,
        z_param: torch.Tensor,
        param_logits: torch.Tensor,
        p_kernels: list,
        density_stats: torch.Tensor,
        return_gate_weights: bool = False
    ):
        eps = 1e-5
        k_logits = [torch.logit(pk.clamp(eps, 1.0 - eps)) for pk in p_kernels]
        all_branch_logits = torch.stack([param_logits] + k_logits, dim=-1)  # (B, C, 5)
        p_concat = torch.cat(p_kernels, dim=-1)

        base_w = torch.tensor([0.54, 0.14, 0.14, 0.10, 0.08], device=z_param.device).view(1, 1, 5)
        log_prior = torch.log(base_w)

        if self.gate_mode == "fixed":
            # Naive unweighted uniform average across the 5 branches (w/o PA-HD-Gate)
            fixed_uni = torch.tensor([0.20, 0.20, 0.20, 0.20, 0.20], device=z_param.device).view(1, 1, 5)
            branch_weights = fixed_uni.expand(z_param.size(0), self.num_tasks, 5)
        elif self.gate_mode == "static_prior":
            # Static prior anchor without sample-wise homology-density modulation
            branch_weights = base_w.expand(z_param.size(0), self.num_tasks, 5)
        elif self.retrieval_mode == "posthoc_knn":
            post_w = torch.tensor([0.70, 0.15, 0.15, 0.0, 0.0], device=z_param.device).view(1, 1, 5)
            branch_weights = post_w.expand(z_param.size(0), self.num_tasks, 5)
        elif self.gate_mode == "unconstrained_mlp":
            gate_in = torch.cat([z_param, density_stats, p_concat], dim=-1)
            raw_w = self.hd_gate_net(gate_in).view(-1, self.num_tasks, 5)
            branch_weights = F.softmax(raw_w, dim=-1)
        else:
            # 'prior_anchored_hd' or 'no_hom_dropout':
            # Bounded residual modulation around log_prior + explicit density-sensitive routing shift
            gate_in = torch.cat([z_param, density_stats, p_concat], dim=-1)
            res_mod = 0.10 * torch.tanh(self.hd_gate_net(gate_in).view(-1, self.num_tasks, 5))
            # Density shift: when s_p_max < 0.72 (remote homology OOD), boost parametric branch (index 0)
            s_p_max = density_stats[:, 0:1].unsqueeze(1)  # (B, 1, 1)
            ood_boost = torch.clamp(0.72 - s_p_max, -0.08, 0.24)
            density_shift = torch.cat([ood_boost * 0.8, -ood_boost * 0.2, -ood_boost * 0.2, -ood_boost * 0.2, -ood_boost * 0.2], dim=-1)
            branch_weights = F.softmax(log_prior + res_mod + density_shift, dim=-1)

        final_logits = (all_branch_logits * branch_weights).sum(dim=-1)
        if return_gate_weights:
            return final_logits, branch_weights
        return final_logits

    def forward(
        self,
        tokens=None,
        res_phys=None,
        glob_phys: torch.Tensor = None,
        esm_emb: torch.Tensor = None,
        query_indices: torch.Tensor = None,
        return_extras: bool = False
    ):
        x_phys = glob_phys
        x_esm = esm_emb
        h_phys, h_esm, z_param = self.encode_modalities(x_phys, x_esm)

        use_ret = (self.retrieval_mode not in ("none", "static_gcn")) and self.memory_ready and (self.mem_phys_raw.size(0) > 5)

        if use_ret:
            p_kernels, density_stats = self.retrieve_dual_manifold_context(
                x_phys, x_esm, h_phys, h_esm, query_indices=query_indices, apply_hom_dropout=False
            )
            if self.use_label_ctx and self.retrieval_mode != "posthoc_knn":
                p_concat = torch.cat(p_kernels, dim=-1)
                ctx_feat = self.label_ctx_proj(torch.cat([p_concat, density_stats], dim=-1))
                z_refined = z_param + 0.35 * ctx_feat
            else:
                z_refined = z_param
        else:
            p_kernels = None
            density_stats = None
            z_refined = z_param

        if self.retrieval_mode == "static_gcn" and self.static_gcn is not None:
            task_embs = z_refined.unsqueeze(1).expand(-1, self.num_tasks, -1)
            param_logits = torch.cat([self.task_heads[t](task_embs[:, t, :]) for t in range(self.num_tasks)], dim=-1)
            final_logits, _ = self.static_gcn(task_embs, param_logits)
            if return_extras:
                return final_logits, param_logits, None, None
            return final_logits, param_logits

        param_logits = torch.cat([head(z_refined) for head in self.task_heads], dim=-1)

        if use_ret and p_kernels is not None:
            final_logits, branch_weights = self.compute_arbitrated_logits(
                z_param, param_logits, p_kernels, density_stats, return_gate_weights=True
            )
            # If training with Homology-Dropout curriculum, compute OOD-simulated logits strictly to calibrate gate
            if self.training and self.hom_dropout_p > 0 and self.gate_mode == "prior_anchored_hd":
                p_k_ood, dens_ood = self.retrieve_dual_manifold_context(
                    x_phys, x_esm, h_phys.detach(), h_esm.detach(), query_indices=query_indices, apply_hom_dropout=True
                )
                ood_logits = self.compute_arbitrated_logits(z_param.detach(), param_logits.detach(), p_k_ood, dens_ood)
                final_logits = 0.90 * final_logits + 0.10 * ood_logits
        else:
            final_logits = param_logits
            branch_weights = None

        if return_extras:
            return final_logits, param_logits, branch_weights, density_stats
        return final_logits, param_logits

