"""JHBR5 value and policy networks in PyTorch.

Real-valued semantics that the engine's integer pipeline reproduces
(nnue/value_net.cc, nnue/policy_net.cc):

  value:  acc_g = W_g[active] summed + b_g            (three groups, A mirrored & shared)
          act_g = clamp(acc_g[:h],0,1) * clamp(acc_g[h:],0,1)
          s = ValueBucket(board) in [0, VALUE_STACKS)
          x = L2[s](cat(act_us, act_them, act_b)); y = L3[s](screlu(x))
          z = L4[s](screlu(y)) + pst[active_b_slots]
          softmax(z) -> (W, D, L)
  policy: hl = pairwise(W_p[active] + b_p)
          logit(m) = out_w[bucket(m)] . hl + out_b[bucket(m)]

Every feature index, phase bucket, and move bucket comes from the engine
through the `jhbr5` module; this file contains no mapping arithmetic.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import jhbr5
from triton_policy import sparse_policy_readout

QA_CLIP = 127.0 / 128.0        # i8 weights at scale 128
BIAS_CLIP = 64.0               # i16 biases at scale 128 (headroom)
L2_CLIP = 32767.0 / 1024.0     # i16 weights at the largest calibrated QB
PST_CLIP = 8.0                 # clamped PST skip weight (Q_PST=256)
POLICY_OUT_BIAS_CLIP = 32767.0 / 128.0


def screlu(x):
    return torch.clamp(x, 0.0, 1.0) ** 2


def pairwise(x):
    h = x.shape[1] // 2
    return torch.clamp(x[:, :h], 0.0, 1.0) * torch.clamp(x[:, h:], 0.0, 1.0)


class SparseGroup(nn.Module):
    """EmbeddingBag(sum) + bias; `off` has n+1 entries (include_last_offset)."""

    def __init__(self, num_inputs, l1, typical_active, sparse=False):
        super().__init__()
        self.emb = nn.EmbeddingBag(num_inputs, l1, mode="sum", include_last_offset=True, sparse=sparse)
        self.bias = nn.Parameter(torch.zeros(l1))
        bound = 1.0 / math.sqrt(typical_active)
        nn.init.uniform_(self.emb.weight, -bound, bound)

    def forward(self, idx, off):
        return self.emb(idx, off) + self.bias


class ValueNet(nn.Module):
    def __init__(self, l1=1024, factorise=True, sparse=False, use_mlh=False,
                 group_b_inputs=None, l2=None, l3=None, use_l2_skip=False):
        super().__init__()
        self.l1 = l1
        self.l2 = l2 or jhbr5.VALUE_L2
        self.l3 = l3 or jhbr5.VALUE_L3
        self.factorise = factorise
        self.use_mlh = use_mlh
        self.use_l2_skip = use_l2_skip
        self.group_b_inputs = group_b_inputs or jhbr5.GROUP_B_INPUTS
        self.num_stacks = jhbr5.VALUE_STACKS
        self.a = SparseGroup(jhbr5.GROUP_A_INPUTS, l1, 39, sparse)
        self.b = SparseGroup(self.group_b_inputs, l1, 136, sparse)
        # Factorisers for Group A (folded into `a` at export).
        self.p = nn.EmbeddingBag(jhbr5.NUM_SLOTS, l1, mode="sum", include_last_offset=True, sparse=sparse) if factorise else None
        self.kp = nn.EmbeddingBag(jhbr5.KPREL_INPUTS, l1, mode="sum", include_last_offset=True, sparse=sparse,
                                  padding_idx=jhbr5.KPREL_INPUTS - 1) if factorise else None
        if self.p is not None:
            nn.init.zeros_(self.p.weight)
            nn.init.zeros_(self.kp.weight)
        # Restricted & clamped PST skip: covers only board+hand slots [0, NUM_SLOTS).
        self.pst = nn.EmbeddingBag(jhbr5.NUM_SLOTS, 3, mode="sum", include_last_offset=True, sparse=sparse)
        nn.init.zeros_(self.pst.weight)

        # Phase-conditioned output stacks (S = VALUE_STACKS), trained as shared + stack_delta
        # and folded into [S, ...] tensors at export.
        S = self.num_stacks
        half3 = 3 * l1 // 2
        self.l2_shared = nn.Linear(half3, self.l2)
        self.l2_delta_w = nn.Parameter(torch.zeros(S, self.l2, half3))
        self.l2_delta_b = nn.Parameter(torch.zeros(S, self.l2))

        self.l3_shared = nn.Linear(self.l2, self.l3)
        self.l3_delta_w = nn.Parameter(torch.zeros(S, self.l3, self.l2))
        self.l3_delta_b = nn.Parameter(torch.zeros(S, self.l3))

        self.l4_shared = nn.Linear(self.l3, 3)
        self.l4_delta_w = nn.Parameter(torch.zeros(S, 3, self.l3))
        self.l4_delta_b = nn.Parameter(torch.zeros(S, 3))

        if use_l2_skip:
            self.l2_skip_shared = nn.Linear(self.l2, 3, bias=False)
            self.l2_skip_delta_w = nn.Parameter(torch.zeros(S, 3, self.l2))
            nn.init.zeros_(self.l2_skip_shared.weight)
        else:
            self.l2_skip_shared = None
            self.l2_skip_delta_w = None

        if use_mlh:
            self.mlh_shared = nn.Linear(self.l3, 1)
            self.mlh_delta_w = nn.Parameter(torch.zeros(S, 1, self.l3))
            self.mlh_delta_b = nn.Parameter(torch.zeros(S, 1))
            # Initialize bias near 0.60 (~60 plies remaining) for fast convergence.
            nn.init.constant_(self.mlh_shared.bias, 0.60)
        else:
            self.mlh_shared = None
            self.mlh_delta_w = None
            self.mlh_delta_b = None

    def group_a(self, idx, off, kp_idx=None):
        acc = self.a(idx, off)
        if self.p is not None:
            acc = acc + self.p(idx % jhbr5.NUM_SLOTS, off)
            if kp_idx is None:
                kp_idx = torch.from_numpy(jhbr5.kprel_index(idx.cpu().numpy())).to(idx.device)
            acc = acc + self.kp(kp_idx, off)
        return acc

    def forward_with_mlh(self, batch):
        acc_us = self.group_a(batch["a_us_idx"], batch["a_us_off"], batch.get("a_us_kp"))
        acc_them = self.group_a(batch["a_them_idx"], batch["a_them_off"], batch.get("a_them_kp"))
        acc_b = self.b(batch["b_idx"], batch["b_off"])
        h = torch.cat([pairwise(acc_us), pairwise(acc_them), pairwise(acc_b)], dim=1)

        B = h.shape[0]
        S = self.num_stacks
        v_bucket = batch["v_bucket"]
        ar = torch.arange(B, device=h.device)

        w2 = (self.l2_shared.weight.unsqueeze(0) + self.l2_delta_w).reshape(S * self.l2, h.shape[1])
        b2 = (self.l2_shared.bias.unsqueeze(0) + self.l2_delta_b).reshape(S * self.l2)
        x = F.linear(h, w2, b2).view(B, S, self.l2)[ar, v_bucket]
        sx = screlu(x)

        w3 = (self.l3_shared.weight.unsqueeze(0) + self.l3_delta_w).reshape(S * self.l3, self.l2)
        b3 = (self.l3_shared.bias.unsqueeze(0) + self.l3_delta_b).reshape(S * self.l3)
        y = F.linear(sx, w3, b3).view(B, S, self.l3)[ar, v_bucket]
        sy = screlu(y)

        w4 = (self.l4_shared.weight.unsqueeze(0) + self.l4_delta_w).reshape(S * 3, self.l3)
        b4 = (self.l4_shared.bias.unsqueeze(0) + self.l4_delta_b).reshape(S * 3)
        z = F.linear(sy, w4, b4).view(B, S, 3)[ar, v_bucket]
        if self.l2_skip_shared is not None:
            ws = (self.l2_skip_shared.weight.unsqueeze(0) + self.l2_skip_delta_w).reshape(S * 3, self.l2)
            z = z + F.linear(sx, ws).view(B, S, 3)[ar, v_bucket]
        z = z + self.pst(batch["b_slot_idx"], batch["b_slot_off"])

        mlh = None
        if self.mlh_shared is not None:
            wm = (self.mlh_shared.weight.unsqueeze(0) + self.mlh_delta_w).reshape(S, self.l3)
            bm = (self.mlh_shared.bias.unsqueeze(0) + self.mlh_delta_b).reshape(S)
            mlh = F.linear(sy, wm, bm)[ar, v_bucket].float()
        return z.float(), mlh

    def forward(self, batch):
        z, _ = self.forward_with_mlh(batch)
        return z  # logits in order W, D, L

    @torch.no_grad()
    def clip_weights(self):
        self.a.emb.weight.clamp_(-QA_CLIP, QA_CLIP)
        self.b.emb.weight.clamp_(-QA_CLIP, QA_CLIP)
        if self.p is not None:
            self.p.weight.clamp_(-QA_CLIP / 2, QA_CLIP / 2)
            self.kp.weight.clamp_(-QA_CLIP / 2, QA_CLIP / 2)
        self.a.bias.clamp_(-BIAS_CLIP, BIAS_CLIP)
        self.b.bias.clamp_(-BIAS_CLIP, BIAS_CLIP)
        self.pst.weight.clamp_(-PST_CLIP, PST_CLIP)
        self.l2_shared.weight.clamp_(-L2_CLIP, L2_CLIP)
        self.l2_shared.bias.clamp_(-L2_CLIP, L2_CLIP)
        self.l2_delta_w.clamp_(-L2_CLIP / 2, L2_CLIP / 2)
        self.l2_delta_b.clamp_(-L2_CLIP / 2, L2_CLIP / 2)

    @torch.no_grad()
    def folded_a_weight(self):
        """Group A table with the factorisers folded in: [GROUP_A_INPUTS, l1]."""
        w = self.a.emb.weight.detach().clone()
        if self.p is not None:
            w = (w.view(jhbr5.KING_BUCKETS, jhbr5.NUM_SLOTS, self.l1) + self.p.weight.detach()[None]).reshape(-1, self.l1)
            kp_idx = torch.from_numpy(jhbr5.kprel_index(np.arange(jhbr5.GROUP_A_INPUTS, dtype=np.int64)))
            kp = self.kp.weight.detach()
            for start in range(0, w.shape[0], 16384):
                sl = slice(start, min(start + 16384, w.shape[0]))
                w[sl] += kp[kp_idx[sl].to(kp.device)].to(w.device)
        return w.clamp(-QA_CLIP, QA_CLIP)

    @torch.no_grad()
    def folded_l2(self):
        w = (self.l2_shared.weight.detach().unsqueeze(0) + self.l2_delta_w.detach()).clamp(-L2_CLIP, L2_CLIP)
        b = (self.l2_shared.bias.detach().unsqueeze(0) + self.l2_delta_b.detach()).clamp(-L2_CLIP, L2_CLIP)
        return w, b

    @torch.no_grad()
    def folded_l3(self):
        w = self.l3_shared.weight.detach().unsqueeze(0) + self.l3_delta_w.detach()
        b = self.l3_shared.bias.detach().unsqueeze(0) + self.l3_delta_b.detach()
        return w, b

    @torch.no_grad()
    def folded_l4(self):
        w = self.l4_shared.weight.detach().unsqueeze(0) + self.l4_delta_w.detach()
        b = self.l4_shared.bias.detach().unsqueeze(0) + self.l4_delta_b.detach()
        return w, b

    @torch.no_grad()
    def folded_l2_skip(self):
        if self.l2_skip_shared is None:
            return None
        return self.l2_skip_shared.weight.detach().unsqueeze(0) + self.l2_skip_delta_w.detach()

    @torch.no_grad()
    def folded_mlh(self):
        if self.mlh_shared is None:
            return None, None
        w = self.mlh_shared.weight.detach().unsqueeze(0) + self.mlh_delta_w.detach()
        b = self.mlh_shared.bias.detach().unsqueeze(0) + self.mlh_delta_b.detach()
        return w, b


class PolicyNet(nn.Module):
    def __init__(self, l1=4096, see=True, factorise=True, sparse=False):
        super().__init__()
        self.l1 = l1
        self.see = see
        self.factorise = factorise
        self.rows = jhbr5.NUM_BUCKETS_SEE if see else jhbr5.NUM_BUCKETS
        self.hidden = SparseGroup(jhbr5.POLICY_INPUTS, l1, 85, sparse)
        self.out_w = nn.Embedding(self.rows, l1 // 2, sparse=sparse)
        self.out_b = nn.Embedding(self.rows, 1, sparse=sparse)
        if factorise:
            self.base_out_w = nn.Embedding(jhbr5.BASE_BUCKETS, l1 // 2, sparse=sparse)
            self.base_out_b = nn.Embedding(jhbr5.BASE_BUCKETS, 1, sparse=sparse)
            nn.init.uniform_(self.base_out_w.weight, -1.0 / math.sqrt(l1 // 2), 1.0 / math.sqrt(l1 // 2))
            nn.init.zeros_(self.base_out_b.weight)
            nn.init.zeros_(self.out_w.weight)
            nn.init.zeros_(self.out_b.weight)
            base_map = torch.from_numpy(jhbr5.base_bucket_of(np.arange(self.rows, dtype=np.int64)))
            self.register_buffer("base_map", base_map, persistent=False)
        else:
            self.base_out_w = None
            self.base_out_b = None
            nn.init.uniform_(self.out_w.weight, -1.0 / math.sqrt(l1 // 2), 1.0 / math.sqrt(l1 // 2))
            nn.init.zeros_(self.out_b.weight)

    readout_chunk = 32768

    def effective_out(self):
        if self.base_out_w is not None:
            w = self.out_w.weight + self.base_out_w.weight[self.base_map]
            b = (self.out_b.weight + self.base_out_b.weight[self.base_map]).squeeze(1)
            return w, b
        return self.out_w.weight, self.out_b.weight.squeeze(1)

    @torch.no_grad()
    def folded_out(self):
        w, b = self.effective_out()
        return w.detach().clamp(-QA_CLIP, QA_CLIP), b.detach().clamp(-POLICY_OUT_BIAS_CLIP, POLICY_OUT_BIAS_CLIP)

    def forward(self, batch):
        """Returns flat fp32 logits over all legal moves of the batch and segment ids."""
        hl = pairwise(self.hidden(batch["p_idx"], batch["p_off"]))
        seg = batch["mv_seg"]
        buckets = batch["mv_bucket"]
        w, b = self.effective_out()
        # Match autocast dtype cleanly if bf16 AMP is active
        if w.dtype != hl.dtype:
            w = w.to(hl.dtype)
            b = b.to(hl.dtype)
        logits = sparse_policy_readout(hl, w, b, buckets, seg, batch.get("mv_off"),
                                       chunk_size=self.readout_chunk)
        return logits.float(), seg

    @torch.no_grad()
    def clip_weights(self):
        self.hidden.emb.weight.clamp_(-QA_CLIP, QA_CLIP)
        self.hidden.bias.clamp_(-BIAS_CLIP, BIAS_CLIP)
        if self.base_out_w is not None:
            self.base_out_w.weight.clamp_(-QA_CLIP, QA_CLIP)
            self.base_out_b.weight.clamp_(-POLICY_OUT_BIAS_CLIP, POLICY_OUT_BIAS_CLIP)
            self.out_w.weight.clamp_(-QA_CLIP, QA_CLIP)
            self.out_b.weight.clamp_(-POLICY_OUT_BIAS_CLIP, POLICY_OUT_BIAS_CLIP)
        else:
            self.out_w.weight.clamp_(-QA_CLIP, QA_CLIP)
            self.out_b.weight.clamp_(-POLICY_OUT_BIAS_CLIP, POLICY_OUT_BIAS_CLIP)


def segment_log_softmax(logits, seg, n):
    """log-softmax of `logits` within segments (positions) given segment ids."""
    logits = logits.float()
    seg_max = torch.full((n,), -1e30, device=logits.device, dtype=torch.float32)
    seg_max = seg_max.scatter_reduce(0, seg, logits, reduce="amax", include_self=True)
    shifted = logits - seg_max[seg]
    denom = torch.zeros(n, device=logits.device, dtype=torch.float32).index_add_(0, seg, shifted.exp())
    return shifted - torch.log(denom.clamp(min=1e-30)[seg])


def wdl_from_score(score_cp, scale=340.0, offset=270.0):
    """Score (cp, stm) -> (W, D, L) with the nnue-pytorch/BulletOu win-rate model shape."""
    score_cp = score_cp.float()
    w = torch.sigmoid((score_cp - offset) / scale)
    l = torch.sigmoid((-score_cp - offset) / scale)
    d = torch.clamp(1.0 - w - l, min=0.0)
    t = torch.stack([w, d, l], dim=1)
    return t / t.sum(dim=1, keepdim=True)


def value_target(batch, lam, scale, offset):
    soft = wdl_from_score(batch["score"], scale, offset)
    r = batch["result"].float()
    hard = torch.stack([(r > 0.5).float(), (r.abs() < 0.5).float(), (r < -0.5).float()], dim=1)
    if "flags" in batch:
        # Perturbed / off-PV positions (flag bit 32) have no played-out game outcome,
        # so train them purely on the teacher WDL (lam = 1.0) without draw bias.
        no_outcome = ((batch["flags"].to(torch.int64) & 32) != 0).unsqueeze(1)
        eff_lam = torch.where(no_outcome, torch.ones_like(soft[:, :1]),
                              torch.full_like(soft[:, :1], float(lam)))
        return eff_lam * soft + (1.0 - eff_lam) * hard
    return lam * soft + (1.0 - lam) * hard


def value_loss(logits, target):
    return -(target * torch.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()


def mlh_loss(pred_mlh, plies_left):
    """Smooth-L1 loss on predicted remaining plies / 100 for records with plies_left > 0.
    Record convention: plies_left == 0 means unknown/absent; k >= 1 encodes (k - 1) plies left."""
    mask = plies_left > 0
    if not mask.any():
        return pred_mlh.sum() * 0.0
    target = (plies_left[mask].float() - 1.0).clamp(0.0, 250.0) / 100.0
    return F.smooth_l1_loss(pred_mlh[mask].float(), target, beta=0.1)


def policy_loss(logits, seg, visits, n, temp=1.0, kl=True):
    """KL divergence (or cross-entropy) against normalised visit/policy targets."""
    v = visits.float()
    if temp != 1.0:
        pos = v > 0
        v = torch.where(pos, v.clamp(min=1e-12).pow(1.0 / temp), torch.zeros_like(v))
    total = torch.zeros(n, device=logits.device, dtype=torch.float32).index_add_(0, seg, v)
    target = v / total.clamp(min=1e-9)[seg]
    logp = segment_log_softmax(logits, seg, n)
    if kl:
        log_t = torch.where(target > 0, torch.log(target.clamp(min=1e-12)), torch.zeros_like(target))
        return (target * (log_t - logp)).sum() / n
    return -(target * logp).sum() / n
