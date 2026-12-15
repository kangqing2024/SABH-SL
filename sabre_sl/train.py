import torch, math
from torch import nn
from torch.nn import functional as F
from scipy import sparse
from sklearn.metrics import average_precision_score as ap
import numpy as np
from sklearn.metrics import roc_auc_score
from .metrics import pairs, compute_internal_metrics
from pathlib import Path
import pandas as pd


def tensors(data, device):
    return torch.as_tensor(data, device=device)


class BioNeighborSampler:
    def __init__(self, indptr, indices, n):
        self.indptr = indptr
        self.indices = indices
        self.n = n
        self.adj = sparse.csr_matrix(
            (np.ones(len(indices), dtype=np.float32), indices, indptr), shape=(n, n)
        )
        self.valid_nodes = np.flatnonzero(np.diff(indptr) > 0)

    def sample_batch(self, rng, n_anchors=256):
        anchors = rng.choice(self.valid_nodes, size=n_anchors, replace=False)
        starts = self.indptr[anchors]
        counts = self.indptr[anchors + 1] - starts
        offsets = (rng.random(n_anchors) * counts).astype(np.int64)
        nbrs = self.indices[starts + offsets]
        nodes = np.unique(np.concatenate([anchors, nbrs]))
        sub_adj = self.adj[nodes][:, nodes].toarray()
        np.fill_diagonal(sub_adj, 0.0)
        return nodes, sub_adj


def contrastive_loss(h1, h2, adj_mask, mode="ncla", tau=0.5):
    """Compute NT-Xent or NCLA Neighbor Contrastive Loss on a batch of B nodes."""
    z1 = F.normalize(h1, dim=-1)
    z2 = F.normalize(h2, dim=-1)
    B = z1.size(0)
    eye = torch.eye(B, device=z1.device, dtype=torch.bool)

    sim12 = torch.mm(z1, z2.t()) / tau
    sim11 = torch.mm(z1, z1.t()) / tau
    sim22 = torch.mm(z2, z2.t()) / tau

    # Numerical stability
    def directional(s_cross, s_same):
        # Mask out self in same-view
        s_same_masked = s_same.masked_fill(eye, -1e9)
        if mode == "nt_xent":
            # Positive: only self across views; Negatives: all j!=i in both views
            logits = torch.cat([s_cross, s_same_masked], dim=1)
            max_val = logits.max(dim=1, keepdim=True).values
            exp_all = torch.exp(logits - max_val)
            pos_exp = torch.exp(s_cross.diag() - max_val.squeeze(1))
            denom = exp_all.sum(dim=1)
            return -torch.log(
                (pos_exp / denom.clamp_min(1e-12)).clamp_min(1e-12)
            ).mean()
        elif mode == "ncla":
            # Positives: self across views + bio-neighbors in both views
            pos_cross = eye | adj_mask
            pos_same = adj_mask  # already has zero diagonal
            logits = torch.cat([s_cross, s_same_masked], dim=1)
            max_val = logits.max(dim=1, keepdim=True).values
            exp_cross = torch.exp(s_cross - max_val)
            exp_same = torch.exp(s_same_masked - max_val)
            pos_sum = (exp_cross * pos_cross.float()).sum(dim=1) + (
                exp_same * pos_same.float()
            ).sum(dim=1)
            denom = exp_cross.sum(dim=1) + exp_same.sum(dim=1)
            return -torch.log(
                (pos_sum / denom.clamp_min(1e-12)).clamp_min(1e-12)
            ).mean()
        else:
            raise ValueError(mode)

    return 0.5 * (directional(sim12, sim11) + directional(sim12.t(), sim22))


def edge_softmax(logits, dst, n_nodes):
    """Numerically stable segment softmax grouped by dst node."""
    max_per_dst = torch.full((n_nodes,), -1e9, device=logits.device, dtype=logits.dtype)
    max_per_dst.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
    exp_l = torch.exp((logits - max_per_dst[dst]).clamp(-20.0, 20.0))
    sum_per_dst = torch.zeros((n_nodes,), device=logits.device, dtype=logits.dtype)
    sum_per_dst.index_add_(0, dst, exp_l)
    return exp_l / sum_per_dst[dst].clamp_min(1e-12)


def mean_aggregate(h, src, dst, n_nodes, edge_weight=None):
    out = torch.zeros_like(h)
    if edge_weight is None:
        out.index_add_(0, dst, h[src])
        deg = torch.zeros((n_nodes,), device=h.device, dtype=h.dtype)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
        return out / deg.clamp_min(1.0).unsqueeze(1)
    else:
        out.index_add_(0, dst, h[src] * edge_weight.unsqueeze(1))
        return out


def cosine_beta_schedule(timesteps=50, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-4, 0.999)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class LNetBlock(nn.Module):
    def __init__(self, dim, time_dim=16):
        super().__init__()
        self.fc1 = nn.Linear(dim + time_dim, dim)
        self.ln = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x, t_emb):
        h = F.silu(self.ln(self.fc1(torch.cat([x, t_emb], dim=-1))))
        return x + self.fc2(h)


class LNetDiffusion(nn.Module):
    """Lightweight 4-layer linear denoising network (L-Net) from SimDiff."""

    def __init__(self, dim=128, timesteps=50, time_dim=16):
        super().__init__()
        self.timesteps = timesteps
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )

        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.blocks = nn.ModuleList([LNetBlock(dim, time_dim) for _ in range(4)])
        self.out_proj = nn.Linear(dim, dim)

    def predict_eps(self, x_t, t):
        t_emb = self.time_emb(t)
        h = x_t
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_proj(h)

    def diffusion_loss(self, x0):
        B = x0.size(0)
        t = torch.randint(0, self.timesteps, (B,), device=x0.device)
        eps = torch.randn_like(x0)
        a_t = self.sqrt_alphas_cumprod[t].unsqueeze(1)
        s_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1)
        x_t = a_t * x0 + s_t * eps
        pred_eps = self.predict_eps(x_t, t)
        return F.mse_loss(pred_eps, eps)

    def augment(self, x0, t_min=3, t_max=12):
        """Partial forward noising + L-Net denoising to generate manifold-consistent augmented latents."""
        B = x0.size(0)
        t = torch.randint(t_min, t_max, (B,), device=x0.device)
        eps = torch.randn_like(x0)
        a_t = self.sqrt_alphas_cumprod[t].unsqueeze(1)
        s_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1)
        x_t = a_t * x0 + s_t * eps
        pred_eps = self.predict_eps(x_t, t)
        x0_hat = (x_t - s_t * pred_eps) / a_t.clamp_min(1e-5)
        return x0_hat


def ncla_cross_loss(z1, z2, adj_mask, tau=0.4):
    """Cross-group contrastive loss where self + biological neighbors are positives."""
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    B = z1.size(0)
    eye = torch.eye(B, device=z1.device, dtype=torch.bool)
    pos_mask = eye | adj_mask

    def one_dir(sim):
        max_v = sim.max(dim=1, keepdim=True).values
        exp_s = torch.exp(sim - max_v)
        pos_sum = (exp_s * pos_mask.float()).sum(dim=1)
        denom = exp_s.sum(dim=1)
        return -torch.log((pos_sum / denom.clamp_min(1e-12)).clamp_min(1e-12)).mean()

    sim12 = torch.mm(z1, z2.t()) / tau
    return 0.5 * (one_dir(sim12) + one_dir(sim12.t()))


def signed_axis_score(a, b, offset, k_half=32):
    """Generalized signed-axis bilinear score: 1 bias + k_half attractive - k_half repulsive."""
    prod = a[:, 1:] * b[:, 1:]
    return (
        offset + a[:, 0] + b[:, 0] + prod[:, :k_half].sum(1) - prod[:, k_half:].sum(1)
    )


def pairwise_ranking_loss(scores, labels, q_idx, n_global=4096):
    """Global pairwise AUC loss + within-query pairwise ranking loss."""
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    s_pos = scores[pos_mask]
    s_neg = scores[neg_mask]
    if len(s_pos) == 0 or len(s_neg) == 0:
        return scores.new_tensor(0.0)
    # 1. Global pairwise AUC soft-margin loss
    idx_p = torch.randint(0, len(s_pos), (n_global,), device=scores.device)
    idx_n = torch.randint(0, len(s_neg), (n_global,), device=scores.device)
    l_global = F.softplus(-(s_pos[idx_p] - s_neg[idx_n])).mean()

    # 2. Within-query pairwise ranking loss (optimizes query Macro AP & P@10)
    # Match negatives sharing the same query gene where possible via sorted hash
    q_pos = q_idx[pos_mask]
    q_neg = q_idx[neg_mask]
    # Fast GPU within-query sampling: sort negatives by query ID and binary-search
    order = torch.argsort(q_neg)
    q_neg_s = q_neg[order]
    s_neg_s = s_neg[order]
    left = torch.searchsorted(q_neg_s, q_pos, right=False)
    right = torch.searchsorted(q_neg_s, q_pos, right=True)
    cnt = right - left
    valid = cnt > 0
    if valid.any():
        lv = left[valid]
        cv = cnt[valid]
        off = (
            (torch.rand(len(lv), device=scores.device) * cv.float())
            .long()
            .clamp_max(cv - 1)
        )
        s_q_neg = s_neg_s[lv + off]
        s_q_pos = s_pos[valid]
        l_query = F.softplus(-(s_q_pos - s_q_neg)).mean()
    else:
        l_query = scores.new_tensor(0.0)
    return 0.22 * l_global + 0.18 * l_query


def endpoint_reg(z, p_idx):
    a, b = z[p_idx[:, 0]], z[p_idx[:, 1]]
    return 0.005 * (
        a[:, 1:].square().sum(1).mean() + b[:, 1:].square().sum(1).mean()
    ) + 0.005 * (a[:, 0].square().mean() + b[:, 0].square().mean())


class SabreSL(nn.Module):
    def __init__(
        self,
        n_genes,
        n_modules,
        d_esm=128,
        d_sem=256,
        d_pos=131,
        d_ctx=64,
        d_ws=128,
        d_gat=64,
        k_half=32,
        equal_gates=True,
        use_chronos=True,
        use_lnet=True,
        concat_fusion=False,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.k_half = k_half
        self.d_end = 1 + 2 * k_half
        self.equal_gates = equal_gates
        self.use_chronos = use_chronos
        self.use_lnet = use_lnet
        self.concat_fusion = concat_fusion

        # Subspace 1: Pathway/Module
        self.mod_end = nn.Parameter(torch.randn(n_modules, self.d_end) * 0.025)
        self.mod_id = nn.Parameter(torch.randn(n_genes, self.d_end) * 0.025)
        self.mod_deg = nn.Linear(3, self.d_end, bias=False)
        nn.init.zeros_(self.mod_deg.weight)
        self.mod_off = nn.Parameter(torch.tensor(-1.1))
        self.mod_cl_proj = nn.Sequential(
            nn.Linear(2 * k_half, 32), nn.ELU(), nn.Linear(32, 32)
        )

        # Subspace 2: Bio-Graph 2-Head NCLA-GAT
        self.pos_lin = nn.Linear(d_pos, self.d_end, bias=False)
        nn.init.normal_(self.pos_lin.weight, std=0.025)
        self.gat_in = nn.Linear(d_pos, d_gat)
        self.w_v1 = nn.Linear(d_gat, d_gat, bias=False)
        self.w_v2 = nn.Linear(d_gat, d_gat, bias=False)
        self.att_src_1 = nn.Parameter(torch.randn(d_gat) * 0.1)
        self.att_dst_1 = nn.Parameter(torch.randn(d_gat) * 0.1)
        self.att_src_2 = nn.Parameter(torch.randn(d_gat) * 0.1)
        self.att_dst_2 = nn.Parameter(torch.randn(d_gat) * 0.1)
        self.gat_end = nn.Linear(d_gat, self.d_end)
        self.gat_id = nn.Parameter(torch.randn(n_genes, self.d_end) * 0.025)
        self.gat_deg = nn.Linear(3, self.d_end, bias=False)
        nn.init.zeros_(self.gat_deg.weight)
        self.gat_off = nn.Parameter(torch.tensor(-1.1))
        self.gat_cl_proj = nn.Sequential(
            nn.Linear(d_gat, 64), nn.ELU(), nn.Linear(64, 64)
        )

        # Subspace 3: Shared Workspace + 4-Layer L-Net
        self.proj_esm = nn.Sequential(nn.Linear(d_esm, d_ws), nn.LayerNorm(d_ws))
        self.proj_sem = nn.Sequential(nn.Linear(d_sem, d_ws), nn.LayerNorm(d_ws))
        self.proj_topo = nn.Sequential(
            nn.Linear(d_pos + d_gat, d_ws), nn.LayerNorm(d_ws)
        )
        self.lnet = LNetDiffusion(dim=d_ws, timesteps=50, time_dim=16)
        self.ws_cl_proj = nn.Sequential(
            nn.Linear(d_ws, 64), nn.ELU(), nn.Linear(64, 64)
        )
        self.ws_end = nn.Sequential(
            nn.Linear(d_ws, 96), nn.ELU(), nn.Dropout(0.20), nn.Linear(96, self.d_end)
        )
        self.ws_id = nn.Parameter(torch.randn(n_genes, self.d_end) * 0.02)
        self.ws_off = nn.Parameter(torch.tensor(-1.1))

        # Subspace 4: Independent Cell-Context Bypass
        self.ctx_end = nn.Sequential(
            nn.Linear(d_ctx, 64), nn.ELU(), nn.Dropout(0.20), nn.Linear(64, self.d_end)
        )
        self.ctx_id = nn.Parameter(torch.randn(n_genes, self.d_end) * 0.02)
        self.ctx_off = nn.Parameter(torch.tensor(-1.1))

        if self.concat_fusion:
            self.concat_proj = nn.Linear(4 * self.d_end, 1 + 4 * 2 * k_half)
            self.concat_off = nn.Parameter(torch.tensor(-1.1))

        self.gate_logits = nn.Parameter(torch.tensor([0.8, 0.6, 0.5, 0.2]))
        self.final_bias = nn.Parameter(torch.tensor(0.0))

    def _gat_view(self, h, src, dst, w_lin, att_src, att_dst):
        hw = w_lin(h)
        e = F.leaky_relu((hw[src] * att_src).sum(-1) + (hw[dst] * att_dst).sum(-1), 0.2)
        alpha = edge_softmax(e, dst, self.n_genes)
        return F.elu(mean_aggregate(hw, src, dst, self.n_genes, edge_weight=alpha))

    def encode_subspaces(
        self,
        x_esm,
        m_esm,
        x_sem,
        m_sem,
        x_pos,
        modules,
        src,
        dst,
        x_ctx,
        m_ctx,
        deg,
        seen,
        training=False,
    ):
        z_mod = (
            torch.sparse.mm(modules, self.mod_end)
            + self.mod_id * seen.unsqueeze(1)
            + self.mod_deg(deg)
        )

        h0 = F.elu(self.gat_in(x_pos))
        g1 = self._gat_view(h0, src, dst, self.w_v1, self.att_src_1, self.att_dst_1)
        g2 = self._gat_view(h0, src, dst, self.w_v2, self.att_src_2, self.att_dst_2)
        g_avg = 0.5 * (g1 + g2)
        z_gat = (
            self.pos_lin(x_pos)
            + 0.35 * self.gat_end(g_avg)
            + self.gat_id * seen.unsqueeze(1)
            + self.gat_deg(deg)
        )

        h_esm = self.proj_esm(x_esm) * m_esm.unsqueeze(1)
        h_sem = self.proj_sem(x_sem) * m_sem.unsqueeze(1)
        h_topo = self.proj_topo(torch.cat([x_pos, g_avg.detach()], dim=1))
        denom = (1.0 + m_esm + m_sem).unsqueeze(1)
        h_ws = (h_topo + h_esm + h_sem) / denom

        if self.use_lnet and not training:
            missing = (m_esm < 0.5) | (m_sem < 0.5)
            if missing.any():
                t_fix = torch.full(
                    (missing.sum(),), 5, device=h_ws.device, dtype=torch.long
                )
                a_t = self.lnet.sqrt_alphas_cumprod[t_fix].unsqueeze(1)
                s_t = self.lnet.sqrt_one_minus_alphas_cumprod[t_fix].unsqueeze(1)
                hm = h_ws[missing]
                pred_eps = self.lnet.predict_eps(a_t * hm, t_fix)
                h_den = (a_t * hm - s_t * pred_eps) / a_t.clamp_min(1e-5)
                h_ws = h_ws.clone()
                h_ws[missing] = 0.7 * hm + 0.3 * h_den

        z_ws = self.ws_end(h_ws) + self.ws_id * seen.unsqueeze(1)
        if self.use_chronos:
            z_ctx = self.ctx_end(x_ctx) * m_ctx.unsqueeze(
                1
            ) + self.ctx_id * seen.unsqueeze(1)
        else:
            z_ctx = torch.zeros_like(z_ws)

        return (z_mod, z_gat, z_ws, z_ctx), (h_esm, h_sem, h_topo, h_ws, g1, g2)

    def score_subspaces(self, z_tuple, q, p):
        z_mod, z_gat, z_ws, z_ctx = z_tuple
        s_mod = signed_axis_score(z_mod[q], z_mod[p], self.mod_off, self.k_half)
        s_gat = signed_axis_score(z_gat[q], z_gat[p], self.gat_off, self.k_half)
        s_ws = signed_axis_score(z_ws[q], z_ws[p], self.ws_off, self.k_half)
        s_ctx = signed_axis_score(z_ctx[q], z_ctx[p], self.ctx_off, self.k_half)

        if self.concat_fusion:
            z_cat = self.concat_proj(torch.cat([z_mod, z_gat, z_ws, z_ctx], dim=1))
            s_total = signed_axis_score(
                z_cat[q], z_cat[p], self.concat_off, 4 * self.k_half
            )
            return s_total, (s_mod, s_gat, s_ws, s_ctx)

        if not self.use_chronos:
            if self.equal_gates:
                s_total = (s_mod + s_gat + s_ws) / 3.0 + self.final_bias
            else:
                w = F.softmax(self.gate_logits[:3], dim=0)
                s_total = w[0] * s_mod + w[1] * s_gat + w[2] * s_ws + self.final_bias
            return s_total, (s_mod, s_gat, s_ws, s_ctx)

        if self.equal_gates:
            s_total = 0.25 * (s_mod + s_gat + s_ws + s_ctx) + self.final_bias
        else:
            w = F.softmax(self.gate_logits, dim=0)
            s_total = (
                w[0] * s_mod
                + w[1] * s_gat
                + w[2] * s_ws
                + w[3] * s_ctx
                + self.final_bias
            )
        return s_total, (s_mod, s_gat, s_ws, s_ctx)


def run_variant_cv2(bundle, device, sampler, cfg, seeds=(883, 911)):
    x_esm, m_esm, x_sem, m_sem, x_pos, modules, src, dst, x_ctx, m_ctx, deg = bundle
    n_genes = x_pos.size(0)
    n_modules = modules.shape[1]
    rows = []

    for proto, fold in ALL_FOLDS:
        sp = get_split(proto, fold)
        tr_p, tr_y = pairs(sp, "train")
        va_p, va_y = pairs(sp, "val", True)
        te_p, te_y = pairs(sp, "test", True)

        seen = np.isin(np.arange(n_genes), tr_p)
        seen_t = tensors(seen.astype(np.float32), device)
        p_t = torch.as_tensor(tr_p, device=device, dtype=torch.long)
        y_t = tensors(tr_y.astype(np.float32), device)
        va_t = torch.as_tensor(va_p, device=device, dtype=torch.long)
        te_t = torch.as_tensor(te_p, device=device, dtype=torch.long)

        preds_ens = []
        for seed in seeds:
            torch.manual_seed(seed + fold)
            rng = np.random.default_rng(seed + fold)
            model = Model(
                n_genes=n_genes,
                n_modules=n_modules,
                d_esm=x_esm.size(1),
                d_sem=x_sem.size(1),
                d_pos=x_pos.size(1),
                d_ctx=x_ctx.size(1),
                k_half=cfg["k_half"],
                equal_gates=cfg["equal_gates"],
                use_chronos=cfg["use_chronos"],
                use_lnet=cfg["use_lnet"],
                concat_fusion=cfg["concat_fusion"],
            ).to(device)

            fast_names = {
                "mod_end",
                "mod_id",
                "mod_deg.weight",
                "pos_lin.weight",
                "gat_id",
                "gat_deg.weight",
            }
            opt = torch.optim.AdamW(
                [
                    {
                        "params": [
                            pr
                            for nm, pr in model.named_parameters()
                            if nm in fast_names
                        ],
                        "lr": 0.014,
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            pr
                            for nm, pr in model.named_parameters()
                            if nm not in fast_names
                        ],
                        "lr": 0.005,
                        "weight_decay": 1e-3,
                    },
                ]
            )

            best_score, best_ep, best_state = -1.0, 0, None
            for epoch in range(1, 211):
                model.train()
                z_tuple, (h_esm, h_sem, h_topo, h_ws, g1, g2) = model.encode_subspaces(
                    x_esm,
                    m_esm,
                    x_sem,
                    m_sem,
                    x_pos,
                    modules,
                    src,
                    dst,
                    x_ctx,
                    m_ctx,
                    deg,
                    seen_t,
                    training=True,
                )
                s_tot, (s_mod, s_gat, s_ws, s_ctx) = model.score_subspaces(
                    z_tuple, p_t[:, 0], p_t[:, 1]
                )

                loss = F.binary_cross_entropy_with_logits(s_tot, y_t)
                if cfg["use_rank"]:
                    loss = loss + pairwise_ranking_loss(s_tot, y_t, p_t[:, 0])
                if cfg["use_aux"]:
                    aux = (
                        F.binary_cross_entropy_with_logits(s_mod, y_t)
                        + F.binary_cross_entropy_with_logits(s_gat, y_t)
                        + F.binary_cross_entropy_with_logits(s_ws, y_t)
                    )
                    if cfg["use_chronos"]:
                        aux = aux + 0.5 * F.binary_cross_entropy_with_logits(s_ctx, y_t)
                    loss = loss + 0.5 * aux

                for idx_z, z_s in enumerate(z_tuple):
                    if idx_z == 3 and not cfg["use_chronos"]:
                        continue
                    loss = loss + endpoint_reg(z_s, p_t)

                if cfg["use_lnet"]:
                    diff_idx = torch.as_tensor(
                        rng.choice(n_genes, size=1024, replace=False),
                        device=device,
                        dtype=torch.long,
                    )
                    loss = loss + 0.12 * model.lnet.diffusion_loss(
                        h_ws[diff_idx].detach()
                    )
                    if epoch >= 8:
                        with torch.no_grad():
                            h_den = model.lnet.augment(h_ws.detach(), t_min=3, t_max=12)
                        h_aug = 0.5 * h_ws + 0.5 * h_den
                        z_ws_aug = model.ws_end(h_aug) + model.ws_id * seen_t.unsqueeze(
                            1
                        )
                        s_ws_aug = signed_axis_score(
                            z_ws_aug[p_t[:, 0]],
                            z_ws_aug[p_t[:, 1]],
                            model.ws_off,
                            cfg["k_half"],
                        )
                        loss = loss + 0.4 * F.binary_cross_entropy_with_logits(
                            s_ws_aug, y_t
                        )

                if cfg["use_ncla"]:
                    nodes, sub_adj = sampler.sample_batch(rng, n_anchors=256)
                    nodes_t = torch.as_tensor(nodes, device=device, dtype=torch.long)
                    adj_t = torch.as_tensor(
                        sub_adj > 0, device=device, dtype=torch.bool
                    )
                    mod_v1 = torch.sparse.mm(
                        modules, F.dropout(model.mod_end, 0.15, True)
                    )[nodes_t, 1:]
                    mod_v2 = torch.sparse.mm(
                        modules, F.dropout(model.mod_end, 0.15, True)
                    )[nodes_t, 1:]
                    l_mod_cl = contrastive_loss(
                        model.mod_cl_proj(mod_v1),
                        model.mod_cl_proj(mod_v2),
                        adj_t,
                        mode="ncla",
                        tau=0.5,
                    )
                    l_gat_cl = contrastive_loss(
                        model.gat_cl_proj(g1[nodes_t]),
                        model.gat_cl_proj(g2[nodes_t]),
                        adj_t,
                        mode="ncla",
                        tau=0.5,
                    )
                    me = m_esm[nodes_t].unsqueeze(1)
                    ms = m_sem[nodes_t].unsqueeze(1)
                    sem_grp = (h_esm[nodes_t] * me + h_sem[nodes_t] * ms) / (
                        me + ms
                    ).clamp_min(1.0)
                    valid = (me.squeeze(1) + ms.squeeze(1)) > 0.5
                    l_cross = ncla_cross_loss(
                        model.ws_cl_proj(sem_grp[valid]),
                        model.ws_cl_proj(h_topo[nodes_t][valid]),
                        adj_t[valid][:, valid],
                        tau=0.4,
                    )
                    loss = loss + 0.04 * (l_mod_cl + l_gat_cl + l_cross)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()

                model.eval()
                with torch.no_grad():
                    zv, _ = model.encode_subspaces(
                        x_esm,
                        m_esm,
                        x_sem,
                        m_sem,
                        x_pos,
                        modules,
                        src,
                        dst,
                        x_ctx,
                        m_ctx,
                        deg,
                        seen_t,
                        training=False,
                    )
                    vs, _ = model.score_subspaces(zv, va_t[:, 0], va_t[:, 1])
                    vs_np = vs.cpu().numpy()
                    comb = 0.6 * ap(va_y, vs_np) + 0.4 * roc_auc_score(va_y, vs_np)
                    if comb > best_score + 1e-6:
                        best_score, best_ep = comb, epoch
                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                        }
                    if epoch >= 60 and epoch - best_ep >= 35:
                        break

            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                zt, _ = model.encode_subspaces(
                    x_esm,
                    m_esm,
                    x_sem,
                    m_sem,
                    x_pos,
                    modules,
                    src,
                    dst,
                    x_ctx,
                    m_ctx,
                    deg,
                    seen_t,
                    training=False,
                )
                ts, _ = model.score_subspaces(zt, te_t[:, 0], te_t[:, 1])
                preds_ens.append(ts.cpu().numpy())

        m = compute_internal_metrics(
            te_y, np.mean(preds_ens, axis=0), te_p[:, 0], te_p[:, 1], sp["train_pos"]
        )
        m.update({"variant": cfg["name"], "protocol": proto, "fold": fold})
        rows.append(m)
    return rows


class FusionControl(SabreSL):
    def __init__(self, **kw):
        super().__init__(**kw)
        assert not self.use_lnet and self.k_half == 32
        # Keep initialization of shared parameters identical to the archived baseline.
        if name == "Concat-MLP":
            self.mlp = nn.Sequential(
                nn.Linear(780, 128),
                nn.LayerNorm(128),
                nn.ELU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )
            self.rand = None
        elif name == "Gated Fusion":
            self.node_gate = nn.Sequential(
                nn.Linear(260, 32), nn.ELU(), nn.Linear(32, 4)
            )
            self.fuse_off = nn.Parameter(torch.tensor(-1.1))
        self.checked = False

    def score_subspaces(self, z, q, p):
        if name == "Concat-Bilinear":
            out, parts = super().score_subspaces(z, q, p)
        else:
            _, parts = super().score_subspaces(z, q, p)
            cat = torch.cat(z, dim=1)
            if name == "Gated Fusion":
                w = self.node_gate(cat).softmax(dim=1)
                u = (torch.stack(z, dim=1) * w.unsqueeze(-1)).sum(1)
                out = signed_axis_score(u[q], u[p], self.fuse_off, 32)
            else:
                a, b = cat[q], cat[p]
                feat = torch.cat([a + b, (a - b).abs(), a * b], dim=1)
                if self.training:
                    # MLP dropout must not shift the shared RNG for ranking and contrastive losses.
                    with torch.random.fork_rng(devices=[0]):
                        if self.rand is None:
                            torch.cuda.manual_seed(torch.initial_seed() + 100000)
                        else:
                            torch.cuda.set_rng_state(self.rand)
                        out = self.mlp(feat).flatten()
                        self.rand = torch.cuda.get_rng_state()
                else:
                    out = self.mlp(feat).flatten()
        if not self.checked and not self.training:
            self.checked = True
            assert all(t.shape[1] == 65 for t in z)
            rev = self.score_subspaces(z, p[:128], q[:128])[0]
            torch.testing.assert_close(out[:128], rev, rtol=1e-5, atol=2e-6)
        return out, parts

    def load_state_dict(self, *args, **kw):
        assert self.checked
        return super().load_state_dict(*args, **kw)


def get_split(proto, fold):
    pre = f"{proto}_{fold}_"
    return {
        k[len(pre) :]: data[k]
        for k in data.files
        if k.startswith(pre) and not k.endswith("score")
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("features")
    p.add_argument(
        "--model",
        choices=[
            "SABRE-SL",
            "Concat-Bilinear",
            "Gated Fusion",
            "Concat-MLP",
            "no-aux",
            "no-chronos",
            "no-ncla",
            "no-rank",
        ],
        default="SABRE-SL",
    )
    p.add_argument("--audit", type=Path, default=Path("data/audit_data.npz"))
    args = p.parse_args()
    name = args.model
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = np.load(args.audit)
    z = np.load(args.features)
    sampler = BioNeighborSampler(z["indptr"], z["indices"], 6375)
    bundle = [
        (
            torch.tensor(z[k], device=device)
            if k != "modules"
            else torch.sparse_coo_tensor(
                torch.tensor(z["mi"], device=device),
                torch.tensor(z["mv"], device=device),
                tuple(z["ms"]),
                device=device,
            ).coalesce()
        )
        for k in [
            "esm",
            "me",
            "sem",
            "msm",
            "pos",
            "modules",
            "src",
            "dst",
            "ctx",
            "mc",
            "deg",
        ]
    ]
    ALL_FOLDS = [(a, i) for a in ["CV2", "repeat", "fresh"] for i in range(1, 4)]
    Model = (
        FusionControl
        if name in ["Concat-Bilinear", "Gated Fusion", "Concat-MLP"]
        else SabreSL
    )
    cfg = dict(
        name=name,
        k_half=32,
        equal_gates=True,
        use_rank=name != "no-rank",
        use_aux=name != "no-aux",
        use_ncla=name != "no-ncla",
        use_lnet=False,
        use_chronos=name != "no-chronos",
        concat_fusion=name == "Concat-Bilinear",
    )
    print(
        pd.DataFrame(run_variant_cv2(bundle, device, sampler, cfg)).to_string(
            index=False
        )
    )
