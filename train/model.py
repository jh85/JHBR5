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
DENSE_W_CLIP = 127.0 / jhbr5.DENSE_QW  # i8 dense weights at scale 64 ([-1.984375, +1.984375])
DENSE_ACT_MAX = 127.0 / jhbr5.QA       # non-negative i8 dense activations in [0, 127/128]
BIAS_CLIP = 64.0               # i16 biases at scale 128 (headroom)
L2_CLIP = 32767.0 / 1024.0     # i16 weights at the largest calibrated QB
PST_CLIP = 8.0                 # clamped PST skip weight (Q_PST=256)
POLICY_OUT_BIAS_CLIP = 32767.0 / 128.0


def screlu(x):
    return torch.clamp(x, 0.0, 1.0) ** 2


def pairwise(x):
    h = x.shape[1] // 2
    return torch.clamp(x[:, :h], 0.0, 1.0) * torch.clamp(x[:, h:], 0.0, 1.0)


def fq_act(x):
    """Straight-through fake-quantization to [0, 127] / 128 (portable ARM/x86 INT8)."""
    xc = torch.clamp(x, 0.0, DENSE_ACT_MAX)
    q = torch.floor(xc * jhbr5.QA + 0.5).clamp(0.0, 127.0) / jhbr5.QA
    return xc + (q - xc).detach()


def fq_weight(w):
    """Straight-through fake-quantization to [-127, 127] / DENSE_QW."""
    wc = torch.clamp(w, -DENSE_W_CLIP, DENSE_W_CLIP)
    q = torch.round(wc * jhbr5.DENSE_QW).clamp(-127.0, 127.0) / jhbr5.DENSE_QW
    return wc + (q - wc).detach()


def fq_screlu(x, qat=True):
    s = screlu(x)
    return fq_act(s) if qat else s


def fq_res_crelu(x, delta, qat=True):
    y = x + delta
    return fq_act(y) if qat else torch.clamp(y, 0.0, DENSE_ACT_MAX)


class PhaseResBlock(nn.Module):
    """Phase-conditioned 2-layer INT8 residual block:
       mid = SCReLU(W1[s] @ x + b1[s])
       out = CReLU(x + W2[s] @ mid + b2[s])
    Trained as shared + per-stack delta, folded into [S, L2, L2] at export.
    """

    def __init__(self, width, num_stacks):
        super().__init__()
        self.width = width
        self.num_stacks = num_stacks
        self.w1_shared = nn.Linear(width, width)
        self.w1_delta_w = nn.Parameter(torch.zeros(num_stacks, width, width))
        self.w1_delta_b = nn.Parameter(torch.zeros(num_stacks, width))
        self.w2_shared = nn.Linear(width, width)
        self.w2_delta_w = nn.Parameter(torch.zeros(num_stacks, width, width))
        self.w2_delta_b = nn.Parameter(torch.zeros(num_stacks, width))
        # Near-identity init so deeper residual trunks train cleanly from step 0.
        nn.init.normal_(self.w2_shared.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.w2_shared.bias)

    def forward(self, x, v_bucket, ar, qat=True):
        B = x.shape[0]
        S = self.num_stacks
        D = self.width
        w1 = (self.w1_shared.weight.unsqueeze(0) + self.w1_delta_w).reshape(S * D, D)
        b1 = (self.w1_shared.bias.unsqueeze(0) + self.w1_delta_b).reshape(S * D)
        if qat:
            w1 = fq_weight(w1)
        mid = F.linear(x, w1, b1).view(B, S, D)[ar, v_bucket]
        mid = fq_screlu(mid, qat=qat)

        w2 = (self.w2_shared.weight.unsqueeze(0) + self.w2_delta_w).reshape(S * D, D)
        b2 = (self.w2_shared.bias.unsqueeze(0) + self.w2_delta_b).reshape(S * D)
        if qat:
            w2 = fq_weight(w2)
        delta = F.linear(mid, w2, b2).view(B, S, D)[ar, v_bucket]
        return fq_res_crelu(x, delta, qat=qat)

    @torch.no_grad()
    def clip_weights(self):
        self.w1_shared.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
        self.w1_delta_w.clamp_(-DENSE_W_CLIP / 2, DENSE_W_CLIP / 2)
        self.w2_shared.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
        self.w2_delta_w.clamp_(-DENSE_W_CLIP / 2, DENSE_W_CLIP / 2)

    @torch.no_grad()
    def folded(self):
        w1 = (self.w1_shared.weight.detach().unsqueeze(0) + self.w1_delta_w.detach()).clamp(-DENSE_W_CLIP, DENSE_W_CLIP)
        b1 = self.w1_shared.bias.detach().unsqueeze(0) + self.w1_delta_b.detach()
        w2 = (self.w2_shared.weight.detach().unsqueeze(0) + self.w2_delta_w.detach()).clamp(-DENSE_W_CLIP, DENSE_W_CLIP)
        b2 = self.w2_shared.bias.detach().unsqueeze(0) + self.w2_delta_b.detach()
        return w1, b1, w2, b2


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
                 group_b_inputs=None, l2=None, l3=None, use_l2_skip=False,
                 int8_trunk=False, num_res_blocks=2, qat=True):
        super().__init__()
        self.l1 = l1
        self.int8_trunk = int8_trunk
        self.qat = qat
        self.num_res_blocks = num_res_blocks if int8_trunk else 0
        self.l2 = l2 or (256 if int8_trunk else jhbr5.VALUE_L2)
        self.l3 = num_res_blocks if int8_trunk else (l3 or jhbr5.VALUE_L3)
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

        if int8_trunk:
            self.res_blocks = nn.ModuleList(
                [PhaseResBlock(self.l2, S) for _ in range(self.num_res_blocks)]
            )
            self.l3_shared = None
            self.l3_delta_w = None
            self.l3_delta_b = None
            head_in = self.l2
        else:
            self.res_blocks = None
            self.l3_shared = nn.Linear(self.l2, self.l3)
            self.l3_delta_w = nn.Parameter(torch.zeros(S, self.l3, self.l2))
            self.l3_delta_b = nn.Parameter(torch.zeros(S, self.l3))
            head_in = self.l3

        self.l4_shared = nn.Linear(head_in, 3)
        self.l4_delta_w = nn.Parameter(torch.zeros(S, 3, head_in))
        self.l4_delta_b = nn.Parameter(torch.zeros(S, 3))

        if use_l2_skip:
            self.l2_skip_shared = nn.Linear(self.l2, 3, bias=False)
            self.l2_skip_delta_w = nn.Parameter(torch.zeros(S, 3, self.l2))
            nn.init.zeros_(self.l2_skip_shared.weight)
        else:
            self.l2_skip_shared = None
            self.l2_skip_delta_w = None

        if use_mlh:
            self.mlh_shared = nn.Linear(head_in, 1)
            self.mlh_delta_w = nn.Parameter(torch.zeros(S, 1, head_in))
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

        if self.int8_trunk:
            if self.qat:
                h = fq_act(h)
            w2 = (self.l2_shared.weight.unsqueeze(0) + self.l2_delta_w).reshape(S * self.l2, h.shape[1])
            b2 = (self.l2_shared.bias.unsqueeze(0) + self.l2_delta_b).reshape(S * self.l2)
            if self.qat:
                w2 = fq_weight(w2)
            x = F.linear(h, w2, b2).view(B, S, self.l2)[ar, v_bucket]
            sx = fq_screlu(x, qat=self.qat)
            sy = sx
            for blk in self.res_blocks:
                sy = blk(sy, v_bucket, ar, qat=self.qat)
            head_in = self.l2
        else:
            w2 = (self.l2_shared.weight.unsqueeze(0) + self.l2_delta_w).reshape(S * self.l2, h.shape[1])
            b2 = (self.l2_shared.bias.unsqueeze(0) + self.l2_delta_b).reshape(S * self.l2)
            x = F.linear(h, w2, b2).view(B, S, self.l2)[ar, v_bucket]
            sx = screlu(x)

            w3 = (self.l3_shared.weight.unsqueeze(0) + self.l3_delta_w).reshape(S * self.l3, self.l2)
            b3 = (self.l3_shared.bias.unsqueeze(0) + self.l3_delta_b).reshape(S * self.l3)
            y = F.linear(sx, w3, b3).view(B, S, self.l3)[ar, v_bucket]
            sy = screlu(y)
            head_in = self.l3

        w4 = (self.l4_shared.weight.unsqueeze(0) + self.l4_delta_w).reshape(S * 3, head_in)
        b4 = (self.l4_shared.bias.unsqueeze(0) + self.l4_delta_b).reshape(S * 3)
        z = F.linear(sy, w4, b4).view(B, S, 3)[ar, v_bucket]
        if self.l2_skip_shared is not None:
            ws = (self.l2_skip_shared.weight.unsqueeze(0) + self.l2_skip_delta_w).reshape(S * 3, self.l2)
            z = z + F.linear(sx, ws).view(B, S, 3)[ar, v_bucket]
        z = z + self.pst(batch["b_slot_idx"], batch["b_slot_off"])

        mlh = None
        if self.mlh_shared is not None:
            wm = (self.mlh_shared.weight.unsqueeze(0) + self.mlh_delta_w).reshape(S, head_in)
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
        if self.int8_trunk:
            self.l2_shared.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
            self.l2_delta_w.clamp_(-DENSE_W_CLIP / 2, DENSE_W_CLIP / 2)
            for blk in self.res_blocks:
                blk.clip_weights()
        else:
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
        clip = DENSE_W_CLIP if self.int8_trunk else L2_CLIP
        w = (self.l2_shared.weight.detach().unsqueeze(0) + self.l2_delta_w.detach()).clamp(-clip, clip)
        b = self.l2_shared.bias.detach().unsqueeze(0) + self.l2_delta_b.detach()
        if not self.int8_trunk:
            b = b.clamp(-L2_CLIP, L2_CLIP)
        return w, b

    @torch.no_grad()
    def folded_l3(self):
        if self.l3_shared is None:
            return None, None
        w = self.l3_shared.weight.detach().unsqueeze(0) + self.l3_delta_w.detach()
        b = self.l3_shared.bias.detach().unsqueeze(0) + self.l3_delta_b.detach()
        return w, b

    @torch.no_grad()
    def folded_res_block(self, r):
        return self.res_blocks[r].folded()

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


_BOARD_SLOTS = jhbr5.NUM_SLOTS - 76       # 2268 = 2 * 14 * 81
_POLICY_BOARD_END = _BOARD_SLOTS * 4      # 9072
_POLICY_HAND_END = _POLICY_BOARD_END + 76 # 9148


class SpatialMixerBlock(nn.Module):
    """INT8-quantizable 81-square Spatial Token-Mixer + 3x3 Local Conv + Channel-Mixer."""

    def __init__(self, channels=48, expand=2):
        super().__init__()
        self.channels = channels
        self.hidden = channels * expand
        self.tok_lin = nn.Linear(81, 81)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.ch1 = nn.Linear(channels, self.hidden)
        self.ch2 = nn.Linear(self.hidden, channels)
        nn.init.normal_(self.tok_lin.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.tok_lin.bias)
        nn.init.normal_(self.dw_conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.dw_conv.bias)
        nn.init.normal_(self.ch2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.ch2.bias)

    def forward(self, x, qat=True):
        B, S, C = x.shape
        wt = fq_weight(self.tok_lin.weight) if qat else self.tok_lin.weight
        xt = F.linear(x.transpose(1, 2), wt, self.tok_lin.bias).transpose(1, 2)
        wd = fq_weight(self.dw_conv.weight) if qat else self.dw_conv.weight
        xd = F.conv2d(x.transpose(1, 2).reshape(B, C, 9, 9), wd, self.dw_conv.bias, padding=1, groups=C)
        xd = xd.reshape(B, C, 81).transpose(1, 2)
        h = fq_res_crelu(x, xt + xd, qat=qat)

        w1 = fq_weight(self.ch1.weight) if qat else self.ch1.weight
        mid = fq_screlu(F.linear(h, w1, self.ch1.bias), qat=qat)
        w2 = fq_weight(self.ch2.weight) if qat else self.ch2.weight
        delta = F.linear(mid, w2, self.ch2.bias)
        return fq_res_crelu(h, delta, qat=qat)

    @torch.no_grad()
    def clip_weights(self):
        self.tok_lin.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
        self.dw_conv.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
        self.ch1.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
        self.ch2.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)

    @torch.no_grad()
    def folded(self):
        return (
            self.tok_lin.weight.detach().clamp(-DENSE_W_CLIP, DENSE_W_CLIP),
            self.tok_lin.bias.detach(),
            self.dw_conv.weight.detach().reshape(self.channels, 9).clamp(-DENSE_W_CLIP, DENSE_W_CLIP),
            self.dw_conv.bias.detach(),
            self.ch1.weight.detach().clamp(-DENSE_W_CLIP, DENSE_W_CLIP),
            self.ch1.bias.detach(),
            self.ch2.weight.detach().clamp(-DENSE_W_CLIP, DENSE_W_CLIP),
            self.ch2.bias.detach(),
        )


class FS7SpatialValueNet(nn.Module):
    """FS7 Hybrid ValueNet: Lean HalfKA+GroupB (L1=1024) + 81-square INT8 Spatial Token-Mixer."""

    def __init__(self, l1=1024, sparse_dim=128, sp_channels=48, sp_blocks=3,
                 fuse_h=128, factorise=True, use_mlh=True, qat=True,
                 group_b_inputs=None):
        super().__init__()
        self.l1 = l1
        self.sparse_dim = sparse_dim
        self.l2 = sparse_dim
        self.sp_channels = sp_channels
        self.sp_blocks_n = sp_blocks
        self.fuse_h = fuse_h
        self.l3 = fuse_h
        self.spatial_trunk = True
        self.int8_trunk = False
        self.factorise = factorise
        self.use_mlh = use_mlh
        self.use_l2_skip = True
        self.qat = qat
        self.num_stacks = jhbr5.VALUE_STACKS
        self.group_b_inputs = group_b_inputs or jhbr5.GROUP_B_INPUTS

        self.a = SparseGroup(jhbr5.GROUP_A_INPUTS, l1, 39)
        self.b = SparseGroup(self.group_b_inputs, l1, 136)
        self.p = nn.EmbeddingBag(jhbr5.NUM_SLOTS, l1, mode="sum", include_last_offset=True) if factorise else None
        self.kp = nn.EmbeddingBag(jhbr5.KPREL_INPUTS, l1, mode="sum", include_last_offset=True,
                                  padding_idx=jhbr5.KPREL_INPUTS - 1) if factorise else None
        if self.p is not None:
            nn.init.zeros_(self.p.weight)
            nn.init.zeros_(self.kp.weight)
        self.pst = nn.EmbeddingBag(jhbr5.NUM_SLOTS, 3, mode="sum", include_last_offset=True)
        nn.init.zeros_(self.pst.weight)

        half3 = 3 * l1 // 2
        S = self.num_stacks
        self.sp_proj_shared = nn.Linear(half3, sparse_dim)
        self.sp_proj_delta_w = nn.Parameter(torch.zeros(S, sparse_dim, half3))
        self.sp_proj_delta_b = nn.Parameter(torch.zeros(S, sparse_dim))

        self.sq_emb = nn.Embedding(113, sp_channels)
        self.pos_emb = nn.Parameter(torch.zeros(1, 81, sp_channels))
        self.hand_emb = nn.EmbeddingBag(76, sp_channels, mode="sum", include_last_offset=True)
        self.ctx_inputs = jhbr5.POLICY_INPUTS - _POLICY_HAND_END
        self.ctx_emb = nn.EmbeddingBag(self.ctx_inputs, sp_channels, mode="sum", include_last_offset=True)
        nn.init.normal_(self.sq_emb.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.05)
        nn.init.normal_(self.hand_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.ctx_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([SpatialMixerBlock(sp_channels, expand=2) for _ in range(sp_blocks)])

        fuse_in = sparse_dim + 4 * sp_channels
        self.fuse_shared = nn.Linear(fuse_in, fuse_h)
        self.fuse_delta_w = nn.Parameter(torch.zeros(S, fuse_h, fuse_in))
        self.fuse_delta_b = nn.Parameter(torch.zeros(S, fuse_h))

        self.l4_shared = nn.Linear(fuse_h, 3)
        self.l4_delta_w = nn.Parameter(torch.zeros(S, 3, fuse_h))
        self.l4_delta_b = nn.Parameter(torch.zeros(S, 3))

        self.skip_shared = nn.Linear(sparse_dim, 3, bias=False)
        self.skip_delta_w = nn.Parameter(torch.zeros(S, 3, sparse_dim))
        nn.init.zeros_(self.skip_shared.weight)

        if use_mlh:
            self.mlh_shared = nn.Linear(fuse_h, 1)
            self.mlh_delta_w = nn.Parameter(torch.zeros(S, 1, fuse_h))
            self.mlh_delta_b = nn.Parameter(torch.zeros(S, 1))
            nn.init.constant_(self.mlh_shared.bias, 0.60)
        else:
            self.mlh_shared = None
            self.mlh_delta_w = None
            self.mlh_delta_b = None

    def _build_spatial_grid(self, p_idx, p_off, B):
        device = p_idx.device
        counts = p_off[1:] - p_off[:-1]
        seg = torch.repeat_interleave(torch.arange(B, device=device), counts)

        m_board = p_idx < _POLICY_BOARD_END
        bp = p_idx[m_board]
        bseg = seg[m_board]
        flags = bp // _BOARD_SLOTS
        rem = bp % _BOARD_SLOTS
        piece_id = rem // 81
        msq = rem % 81
        tok_id = piece_id * 4 + flags

        grid_ids = torch.full((B, 81), 112, dtype=torch.long, device=device)
        grid_ids[bseg, msq] = tok_id

        own_ksq = torch.zeros(B, dtype=torch.long, device=device)
        opp_ksq = torch.zeros(B, dtype=torch.long, device=device)
        m_ok = (piece_id == 0)
        m_ek = (piece_id == 14)
        if m_ok.any():
            own_ksq[bseg[m_ok]] = msq[m_ok]
        if m_ek.any():
            opp_ksq[bseg[m_ek]] = msq[m_ek]

        m_hand = (p_idx >= _POLICY_BOARD_END) & (p_idx < _POLICY_HAND_END)
        h_idx = p_idx[m_hand] - _POLICY_BOARD_END
        h_seg = seg[m_hand]
        h_cnt = torch.zeros(B, dtype=torch.long, device=device)
        h_cnt.index_add_(0, h_seg, torch.ones_like(h_seg))
        h_off = torch.zeros(B + 1, dtype=torch.long, device=device)
        h_off[1:] = h_cnt.cumsum(0)
        hand_vec = self.hand_emb(h_idx, h_off)

        m_ctx = p_idx >= _POLICY_HAND_END
        c_idx = p_idx[m_ctx] - _POLICY_HAND_END
        c_seg = seg[m_ctx]
        c_cnt = torch.zeros(B, dtype=torch.long, device=device)
        c_cnt.index_add_(0, c_seg, torch.ones_like(c_seg))
        c_off = torch.zeros(B + 1, dtype=torch.long, device=device)
        c_off[1:] = c_cnt.cumsum(0)
        ctx_vec = self.ctx_emb(c_idx, c_off)

        x = self.sq_emb(grid_ids) + self.pos_emb + (hand_vec + ctx_vec).unsqueeze(1)
        x = fq_act(x) if self.qat else torch.clamp(x, 0.0, DENSE_ACT_MAX)
        return x, own_ksq, opp_ksq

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
        h_sp = torch.cat([pairwise(acc_us), pairwise(acc_them), pairwise(acc_b)], dim=1)
        if self.qat:
            h_sp = fq_act(h_sp)

        B = h_sp.shape[0]
        S = self.num_stacks
        v_bucket = batch["v_bucket"]
        ar = torch.arange(B, device=h_sp.device)

        ws = (self.sp_proj_shared.weight.unsqueeze(0) + self.sp_proj_delta_w).reshape(S * self.sparse_dim, h_sp.shape[1])
        bs = (self.sp_proj_shared.bias.unsqueeze(0) + self.sp_proj_delta_b).reshape(S * self.sparse_dim)
        if self.qat:
            ws = fq_weight(ws)
        s_feat = fq_screlu(F.linear(h_sp, ws, bs).view(B, S, self.sparse_dim)[ar, v_bucket], qat=self.qat)

        x, own_ksq, opp_ksq = self._build_spatial_grid(batch["p_idx"], batch["p_off"], B)
        for blk in self.blocks:
            x = blk(x, qat=self.qat)

        g_mean = x.mean(dim=1)
        g_max = x.amax(dim=1)
        k_own = x[ar, own_ksq]
        k_opp = x[ar, opp_ksq]
        if self.qat:
            g_mean = fq_act(g_mean)

        fused_in = torch.cat([s_feat, g_mean, g_max, k_own, k_opp], dim=1)
        wf = (self.fuse_shared.weight.unsqueeze(0) + self.fuse_delta_w).reshape(S * self.fuse_h, fused_in.shape[1])
        bf = (self.fuse_shared.bias.unsqueeze(0) + self.fuse_delta_b).reshape(S * self.fuse_h)
        if self.qat:
            wf = fq_weight(wf)
        fh = fq_screlu(F.linear(fused_in, wf, bf).view(B, S, self.fuse_h)[ar, v_bucket], qat=self.qat)

        w4 = (self.l4_shared.weight.unsqueeze(0) + self.l4_delta_w).reshape(S * 3, self.fuse_h)
        b4 = (self.l4_shared.bias.unsqueeze(0) + self.l4_delta_b).reshape(S * 3)
        z = F.linear(fh, w4, b4).view(B, S, 3)[ar, v_bucket]

        wsk = (self.skip_shared.weight.unsqueeze(0) + self.skip_delta_w).reshape(S * 3, self.sparse_dim)
        z = z + F.linear(s_feat, wsk).view(B, S, 3)[ar, v_bucket]
        z = z + self.pst(batch["b_slot_idx"], batch["b_slot_off"])

        mlh = None
        if self.mlh_shared is not None:
            wm = (self.mlh_shared.weight.unsqueeze(0) + self.mlh_delta_w).reshape(S, self.fuse_h)
            bm = (self.mlh_shared.bias.unsqueeze(0) + self.mlh_delta_b).reshape(S)
            mlh = F.linear(fh, wm, bm)[ar, v_bucket].float()
        return z.float(), mlh

    def forward(self, batch):
        z, _ = self.forward_with_mlh(batch)
        return z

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
        self.sp_proj_shared.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
        self.sp_proj_delta_w.clamp_(-DENSE_W_CLIP / 2, DENSE_W_CLIP / 2)
        self.fuse_shared.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
        self.fuse_delta_w.clamp_(-DENSE_W_CLIP / 2, DENSE_W_CLIP / 2)
        for blk in self.blocks:
            blk.clip_weights()

    @torch.no_grad()
    def folded_a_weight(self):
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
        w = (self.sp_proj_shared.weight.detach().unsqueeze(0) + self.sp_proj_delta_w.detach()).clamp(-DENSE_W_CLIP, DENSE_W_CLIP)
        b = self.sp_proj_shared.bias.detach().unsqueeze(0) + self.sp_proj_delta_b.detach()
        return w, b

    @torch.no_grad()
    def folded_fuse(self):
        w = (self.fuse_shared.weight.detach().unsqueeze(0) + self.fuse_delta_w.detach()).clamp(-DENSE_W_CLIP, DENSE_W_CLIP)
        b = self.fuse_shared.bias.detach().unsqueeze(0) + self.fuse_delta_b.detach()
        return w, b

    @torch.no_grad()
    def folded_l4(self):
        w = self.l4_shared.weight.detach().unsqueeze(0) + self.l4_delta_w.detach()
        b = self.l4_shared.bias.detach().unsqueeze(0) + self.l4_delta_b.detach()
        return w, b

    @torch.no_grad()
    def folded_l2_skip(self):
        return self.skip_shared.weight.detach().unsqueeze(0) + self.skip_delta_w.detach()

    @torch.no_grad()
    def folded_mlh(self):
        if self.mlh_shared is None:
            return None, None
        w = self.mlh_shared.weight.detach().unsqueeze(0) + self.mlh_delta_w.detach()
        b = self.mlh_shared.bias.detach().unsqueeze(0) + self.mlh_delta_b.detach()
        return w, b

    @torch.no_grad()
    def folded_spatial_block(self, b):
        return self.blocks[b].folded()


class PolicyNet(nn.Module):
    def __init__(self, l1=4096, see=True, factorise=True, sparse=False,
                 h1=0, h2=0, use_move_feats=False, qat=True):
        super().__init__()
        self.l1 = l1
        self.see = see
        self.factorise = factorise
        self.h1 = h1
        self.h2 = h2
        self.deep_trunk = (h1 > 0 and h2 > 0)
        self.use_move_feats = bool(use_move_feats and self.deep_trunk)
        self.qat = qat
        self.rows = jhbr5.NUM_BUCKETS_SEE if see else jhbr5.NUM_BUCKETS
        self.hidden = SparseGroup(jhbr5.POLICY_INPUTS, l1, 85, sparse)
        if self.deep_trunk:
            self.h1_lin = nn.Linear(l1 // 2, h1)
            self.h2_lin = nn.Linear(h1, h2)
            out_dim = h2
            if self.use_move_feats:
                self.mv_head = nn.Linear(h2, jhbr5.POLICY_MOVE_FEATS)
                self.register_buffer(
                    "_feat_shifts",
                    torch.arange(jhbr5.POLICY_MOVE_FEATS, dtype=torch.int32),
                    persistent=False,
                )
            else:
                self.mv_head = None
        else:
            self.h1_lin = None
            self.h2_lin = None
            self.mv_head = None
            out_dim = l1 // 2
        self.out_w = nn.Embedding(self.rows, out_dim, sparse=sparse)
        self.out_b = nn.Embedding(self.rows, 1, sparse=sparse)
        if factorise:
            self.base_out_w = nn.Embedding(jhbr5.BASE_BUCKETS, out_dim, sparse=sparse)
            self.base_out_b = nn.Embedding(jhbr5.BASE_BUCKETS, 1, sparse=sparse)
            nn.init.uniform_(self.base_out_w.weight, -1.0 / math.sqrt(out_dim), 1.0 / math.sqrt(out_dim))
            nn.init.zeros_(self.base_out_b.weight)
            nn.init.zeros_(self.out_w.weight)
            nn.init.zeros_(self.out_b.weight)
            base_map = torch.from_numpy(jhbr5.base_bucket_of(np.arange(self.rows, dtype=np.int64)))
            self.register_buffer("base_map", base_map, persistent=False)
        else:
            self.base_out_w = None
            self.base_out_b = None
            nn.init.uniform_(self.out_w.weight, -1.0 / math.sqrt(out_dim), 1.0 / math.sqrt(out_dim))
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
        if self.deep_trunk:
            return w.detach().clamp(-DENSE_W_CLIP, DENSE_W_CLIP), b.detach()
        return w.detach().clamp(-QA_CLIP, QA_CLIP), b.detach().clamp(-POLICY_OUT_BIAS_CLIP, POLICY_OUT_BIAS_CLIP)

    def trunk_hidden(self, p_idx, p_off):
        hl = pairwise(self.hidden(p_idx, p_off))
        if not self.deep_trunk:
            return hl
        if self.qat:
            hl = fq_act(hl)
        w1 = fq_weight(self.h1_lin.weight) if self.qat else self.h1_lin.weight
        h1 = fq_screlu(F.linear(hl, w1, self.h1_lin.bias), qat=self.qat)
        w2 = fq_weight(self.h2_lin.weight) if self.qat else self.h2_lin.weight
        h2 = fq_screlu(F.linear(h1, w2, self.h2_lin.bias), qat=self.qat)
        return h2

    def forward(self, batch):
        """Returns flat fp32 logits over all legal moves of the batch and segment ids."""
        hl = self.trunk_hidden(batch["p_idx"], batch["p_off"])
        seg = batch["mv_seg"]
        buckets = batch["mv_bucket"]
        w, b = self.effective_out()
        if self.deep_trunk and self.qat:
            w = fq_weight(w)
        # Match autocast dtype cleanly if bf16 AMP is active
        if w.dtype != hl.dtype:
            w = w.to(hl.dtype)
            b = b.to(hl.dtype)
        logits = sparse_policy_readout(hl, w, b, buckets, seg, batch.get("mv_off"),
                                       chunk_size=self.readout_chunk)
        if self.use_move_feats:
            wm = fq_weight(self.mv_head.weight) if self.qat else self.mv_head.weight
            bm = self.mv_head.bias
            if wm.dtype != hl.dtype:
                wm = wm.to(hl.dtype)
                bm = bm.to(hl.dtype)
            feat_scores = F.linear(hl, wm, bm)  # [B, POLICY_MOVE_FEATS]
            masks = batch["mv_tact_mask"].to(torch.int32)
            bits = ((masks.unsqueeze(1) >> self._feat_shifts) & 1).to(feat_scores.dtype)
            logits = logits + (feat_scores[seg] * bits).sum(dim=1)
        return logits.float(), seg

    @torch.no_grad()
    def clip_weights(self):
        self.hidden.emb.weight.clamp_(-QA_CLIP, QA_CLIP)
        self.hidden.bias.clamp_(-BIAS_CLIP, BIAS_CLIP)
        if self.deep_trunk:
            self.h1_lin.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
            self.h2_lin.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
            if self.mv_head is not None:
                self.mv_head.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
            if self.base_out_w is not None:
                self.base_out_w.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
                self.out_w.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
            else:
                self.out_w.weight.clamp_(-DENSE_W_CLIP, DENSE_W_CLIP)
            return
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
