"""Fused Triton sparse gather-dot policy readout for RTX 3090 (bf16/fp32).

Computes for M legal moves across B positions (with hidden vectors hl[B, D]
and output weights W[R, D], bias b[R]):

    logit[m] = dot(W[buckets[m]], hl[seg[m]]) + b[buckets[m]]

without materializing any [M, D] intermediate tensor in HBM. Falls back cleanly
to chunked PyTorch when running on CPU or when Triton is unavailable.
"""
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _readout_fwd_kernel(
        hl_ptr, w_ptr, b_ptr, buckets_ptr, seg_ptr, out_ptr,
        M, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        if m >= M:
            return
        p = tl.load(seg_ptr + m).to(tl.int64)
        bk = tl.load(buckets_ptr + m).to(tl.int64)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        hl_row = hl_ptr + p * D
        w_row = w_ptr + bk * D
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            h = tl.load(hl_row + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_row + offs, mask=mask, other=0.0).to(tl.float32)
            acc += h * w
        val = tl.sum(acc, axis=0) + tl.load(b_ptr + bk).to(tl.float32)
        tl.store(out_ptr + m, val)

    @triton.jit
    def _readout_bwd_dhl_kernel(
        dlogits_ptr, w_ptr, buckets_ptr, mv_off_ptr, dhl_ptr,
        B, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        p = tl.program_id(0)
        d_blk = tl.program_id(1)
        if p >= B:
            return
        offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        start = tl.load(mv_off_ptr + p).to(tl.int64)
        end = tl.load(mv_off_ptr + p + 1).to(tl.int64)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for m in range(start, end):
            dl = tl.load(dlogits_ptr + m).to(tl.float32)
            bk = tl.load(buckets_ptr + m).to(tl.int64)
            w = tl.load(w_ptr + bk * D + offs, mask=mask, other=0.0).to(tl.float32)
            acc += dl * w
        tl.store(dhl_ptr + p.to(tl.int64) * D + offs, acc, mask=mask)

    @triton.jit
    def _readout_bwd_dw_kernel(
        dlogits_ptr, hl_ptr, buckets_ptr, seg_ptr, dw_ptr,
        M, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        d_blk = tl.program_id(1)
        if m >= M:
            return
        dl = tl.load(dlogits_ptr + m).to(tl.float32)
        if dl == 0.0:
            return
        p = tl.load(seg_ptr + m).to(tl.int64)
        bk = tl.load(buckets_ptr + m).to(tl.int64)
        offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(hl_ptr + p * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(dw_ptr + bk * D + offs, dl * h, mask=mask)


class _TritonSparseReadout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hl, w, b, buckets, seg, mv_off):
        hl_c = hl.contiguous()
        w_c = w.contiguous()
        b_c = b.contiguous()
        buckets_c = buckets.contiguous()
        seg_c = seg.contiguous()
        mv_off_c = mv_off.contiguous()

        M = buckets_c.shape[0]
        D = hl_c.shape[1]
        out = torch.empty((M,), device=hl_c.device, dtype=torch.float32)
        if M > 0:
            BLOCK_D = 256 if D >= 256 else 128
            _readout_fwd_kernel[(M,)](
                hl_c, w_c, b_c, buckets_c, seg_c, out,
                M, D=D, BLOCK_D=BLOCK_D, num_warps=4,
            )
        ctx.save_for_backward(hl_c, w_c, buckets_c, seg_c, mv_off_c)
        ctx.num_rows = w_c.shape[0]
        ctx.b_dtype = b_c.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hl_c, w_c, buckets_c, seg_c, mv_off_c = ctx.saved_tensors
        grad_out_c = grad_out.contiguous().to(torch.float32)
        B, D = hl_c.shape
        M = buckets_c.shape[0]
        BLOCK_D = 256 if D >= 256 else 128
        n_d_blocks = (D + BLOCK_D - 1) // BLOCK_D

        d_hl = None
        if ctx.needs_input_grad[0]:
            d_hl_fp32 = torch.empty((B, D), device=hl_c.device, dtype=torch.float32)
            if B > 0:
                _readout_bwd_dhl_kernel[(B, n_d_blocks)](
                    grad_out_c, w_c, buckets_c, mv_off_c, d_hl_fp32,
                    B, D=D, BLOCK_D=BLOCK_D, num_warps=4,
                )
            d_hl = d_hl_fp32.to(hl_c.dtype)

        d_w = None
        if ctx.needs_input_grad[1]:
            d_w_fp32 = torch.zeros((ctx.num_rows, D), device=w_c.device, dtype=torch.float32)
            if M > 0:
                _readout_bwd_dw_kernel[(M, n_d_blocks)](
                    grad_out_c, hl_c, buckets_c, seg_c, d_w_fp32,
                    M, D=D, BLOCK_D=BLOCK_D, num_warps=4,
                )
            d_w = d_w_fp32.to(w_c.dtype)

        d_b = None
        if ctx.needs_input_grad[2]:
            d_b_fp32 = torch.zeros((ctx.num_rows,), device=hl_c.device, dtype=torch.float32)
            if M > 0:
                d_b_fp32.index_add_(0, buckets_c, grad_out_c)
            d_b = d_b_fp32.to(ctx.b_dtype)

        return d_hl, d_w, d_b, None, None, None


def sparse_policy_readout(hl, w, b, buckets, seg, mv_off=None, chunk_size=32768):
    """Fused Triton readout on CUDA (when mv_off is available), else chunked PyTorch."""
    if HAS_TRITON and hl.is_cuda and mv_off is not None:
        return _TritonSparseReadout.apply(hl, w, b, buckets, seg, mv_off)

    total = buckets.shape[0]
    if total <= chunk_size:
        return (w[buckets] * hl[seg]).sum(dim=1) + b[buckets]

    def _chunk(bk, h, s):
        return (w[bk] * h[s]).sum(dim=1) + b[bk]

    use_ckpt = torch.is_grad_enabled() and (hl.requires_grad or w.requires_grad or b.requires_grad)
    parts = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        if use_ckpt:
            parts.append(torch.utils.checkpoint.checkpoint(
                _chunk, buckets[start:end], hl, seg[start:end], use_reentrant=False))
        else:
            parts.append(_chunk(buckets[start:end], hl, seg[start:end]))
    return torch.cat(parts)
