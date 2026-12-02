# SPDX-License-Identifier: Apache-2.0
"""Fused Triton decode/prefill kernels for Looped Hy4-Flash iHC WorkspaceEntry, Mixer, and LoopCD-Hidden.

Eliminates ~180 small elementwise kernel launches per T=3 decode step by fusing
4-stream ``group_size=3072`` RMSNorms, per-stream anchor RMS matching, and pass-gated
linear combinations directly in Triton registers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton


@triton.jit
def _hy4_ws_norm_pair_kernel(
    S_ptr,
    A_ptr,
    Ws_ptr,
    Wa_ptr,
    Cat_ptr,
    Ns_ptr,
    RmsA_ptr,
    stride_in,
    stride_cat,
    HC_MULT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fuse ``norm_s(s_prev)``, ``norm_a(anchor)``, ``rms_a``, and ``cat([ns, na], -1)`` in one kernel."""
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    total_d = HC_MULT * GROUP_SIZE
    in_base = row * stride_in + grp * GROUP_SIZE
    cat_ns_base = row * stride_cat + grp * GROUP_SIZE
    cat_na_base = row * stride_cat + total_d + grp * GROUP_SIZE

    acc_s = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc_a = tl.zeros((BLOCK_G,), dtype=tl.float32)
    for off in tl.range(0, GROUP_SIZE, BLOCK_G):
        cols = off + tl.arange(0, BLOCK_G)
        mask = cols < GROUP_SIZE
        sv = tl.load(S_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        av = tl.load(A_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        acc_s += sv * sv
        acc_a += av * av

    inv_s = tl.rsqrt(tl.sum(acc_s, axis=0) / GROUP_SIZE + EPS)
    rms_a = tl.sqrt(tl.sum(acc_a, axis=0) / GROUP_SIZE + EPS)
    inv_a = 1.0 / rms_a
    tl.store(RmsA_ptr + row * HC_MULT + grp, rms_a)

    for off in tl.range(0, GROUP_SIZE, BLOCK_G):
        cols = off + tl.arange(0, BLOCK_G)
        mask = cols < GROUP_SIZE
        sv = tl.load(S_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        av = tl.load(A_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        ws = tl.load(Ws_ptr + grp * GROUP_SIZE + cols, mask=mask, other=1.0).to(tl.float32)
        wa = tl.load(Wa_ptr + grp * GROUP_SIZE + cols, mask=mask, other=1.0).to(tl.float32)
        ns = sv * inv_s * ws
        na = av * inv_a * wa
        tl.store(Ns_ptr + in_base + cols, ns, mask=mask)
        tl.store(Cat_ptr + cat_ns_base + cols, ns.to(tl.bfloat16), mask=mask)
        tl.store(Cat_ptr + cat_na_base + cols, na.to(tl.bfloat16), mask=mask)


@triton.jit
def _hy4_ws_epilogue_kernel(
    A_ptr,
    Ns_ptr,
    Delta_ptr,
    RmsA_ptr,
    TanhGs_ptr,
    Gm_ptr,
    Out_ptr,
    stride_row,
    HC_MULT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    cols = blk * BLOCK_D + tl.arange(0, BLOCK_D)
    total_d = HC_MULT * GROUP_SIZE
    mask = cols < total_d
    grp = cols // GROUP_SIZE

    a = tl.load(A_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    ns = tl.load(Ns_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    delta = tl.load(Delta_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    rms_a = tl.load(RmsA_ptr + row * HC_MULT + grp, mask=mask, other=1.0).to(tl.float32)
    t_gs = tl.load(TanhGs_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gm = tl.load(Gm_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    s_hat = ns * rms_a
    out = a + t_gs * (s_hat - a) + gm * delta
    tl.store(Out_ptr + row * stride_row + cols, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _hy4_mixer_norm_kernel(
    M_ptr,
    W_ptr,
    Nm_ptr,
    stride_row,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    base = row * stride_row + grp * GROUP_SIZE
    acc = tl.zeros((BLOCK_G,), dtype=tl.float32)
    for off in tl.range(0, GROUP_SIZE, BLOCK_G):
        cols = off + tl.arange(0, BLOCK_G)
        mask = cols < GROUP_SIZE
        mv = tl.load(M_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        acc += mv * mv
    inv = tl.rsqrt(tl.sum(acc, axis=0) / GROUP_SIZE + EPS)
    for off in tl.range(0, GROUP_SIZE, BLOCK_G):
        cols = off + tl.arange(0, BLOCK_G)
        mask = cols < GROUP_SIZE
        mv = tl.load(M_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(W_ptr + grp * GROUP_SIZE + cols, mask=mask, other=1.0).to(tl.float32)
        tl.store(Nm_ptr + base + cols, (mv * inv * wv).to(tl.bfloat16), mask=mask)


@triton.jit
def _hy4_mixer_epilogue_kernel(
    X_ptr,
    Delta_ptr,
    Gamma_ptr,
    Dkappa_ptr,
    Out_ptr,
    stride_row,
    TOTAL_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    cols = blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < TOTAL_D
    x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(Delta_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gamma_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dk = tl.load(Dkappa_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = x + g * d - dk * x
    tl.store(Out_ptr + row * stride_row + cols, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _hy4_loopcd_hidden_kernel(
    Final_ptr,
    Ref_ptr,
    Omega_ptr,
    Out_ptr,
    stride_row,
    RMS_MATCH: tl.constexpr,
    EPS: tl.constexpr,
    TOTAL_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    omega = tl.load(Omega_ptr + row).to(tl.float32)
    base = row * stride_row
    if omega == 0.0:
        for off in tl.range(0, TOTAL_D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < TOTAL_D
            v = tl.load(Final_ptr + base + cols, mask=mask, other=0.0)
            tl.store(Out_ptr + base + cols, v, mask=mask)
        return

    if RMS_MATCH:
        acc_raw = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_fin = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for off in tl.range(0, TOTAL_D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < TOTAL_D
            mf = tl.load(Final_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            mr = tl.load(Ref_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            raw = mf + omega * (mf - mr)
            acc_raw += raw * raw
            acc_fin += mf * mf
        rms_raw = tl.sqrt(tl.sum(acc_raw, axis=0) / TOTAL_D + EPS)
        rms_fin = tl.sqrt(tl.sum(acc_fin, axis=0) / TOTAL_D + EPS)
        scale = rms_fin / rms_raw
    else:
        scale = 1.0

    for off in tl.range(0, TOTAL_D, BLOCK_D):
        cols = off + tl.arange(0, BLOCK_D)
        mask = cols < TOTAL_D
        mf = tl.load(Final_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        mr = tl.load(Ref_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        out = (mf + omega * (mf - mr)) * scale
        tl.store(Out_ptr + base + cols, out.to(tl.bfloat16), mask=mask)


def fused_ihc_workspace_entry(
    anchor: torch.Tensor,
    s_prev: torch.Tensor,
    norm_s_weight: torch.Tensor,
    norm_a_weight: torch.Tensor,
    entry_a: torch.Tensor,
    entry_b: torch.Tensor,
    tanh_gs: torch.Tensor,
    gm: torch.Tensor,
    *,
    hc_mult: int = 4,
    group_size: int = 3072,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_shape = anchor.shape
    total_d = hc_mult * group_size
    a2 = anchor.contiguous().view(-1, total_d)
    s2 = s_prev.contiguous().view(-1, total_d)
    rows = a2.shape[0]
    if rows == 0:
        return anchor

    cat = torch.empty((rows, 2 * total_d), dtype=torch.bfloat16, device=anchor.device)
    ns = torch.empty((rows, total_d), dtype=torch.float32, device=anchor.device)
    rms_a = torch.empty((rows, hc_mult), dtype=torch.float32, device=anchor.device)
    out = torch.empty_like(a2)

    _hy4_ws_norm_pair_kernel[(rows, hc_mult)](
        s2,
        a2,
        norm_s_weight,
        norm_a_weight,
        cat,
        ns,
        rms_a,
        total_d,
        2 * total_d,
        HC_MULT=hc_mult,
        GROUP_SIZE=group_size,
        BLOCK_G=1024,
        EPS=float(eps),
        num_warps=4,
    )
    delta = F.linear(F.linear(cat, entry_a), entry_b)
    _hy4_ws_epilogue_kernel[(rows, triton.cdiv(total_d, 1024))](
        a2,
        ns,
        delta,
        rms_a,
        tanh_gs,
        gm,
        out,
        total_d,
        HC_MULT=hc_mult,
        GROUP_SIZE=group_size,
        BLOCK_D=1024,
        num_warps=4,
    )
    return out.view(orig_shape)


def fused_ihc_cross_pass_mixer(
    x: torch.Tensor,
    m_prev: torch.Tensor,
    norm_weight: torch.Tensor,
    mix_a: torch.Tensor,
    mix_b: torch.Tensor,
    gamma: torch.Tensor,
    dkappa: torch.Tensor,
    *,
    hc_mult: int = 4,
    group_size: int = 3072,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_shape = x.shape
    total_d = hc_mult * group_size
    x2 = x.contiguous().view(-1, total_d)
    m2 = m_prev.contiguous().view(-1, total_d)
    rows = x2.shape[0]
    if rows == 0:
        return x

    nm = torch.empty((rows, total_d), dtype=torch.bfloat16, device=x.device)
    out = torch.empty_like(x2)
    _hy4_mixer_norm_kernel[(rows, hc_mult)](
        m2,
        norm_weight,
        nm,
        total_d,
        GROUP_SIZE=group_size,
        BLOCK_G=1024,
        EPS=float(eps),
        num_warps=4,
    )
    delta = F.linear(F.linear(nm, mix_a), mix_b)
    _hy4_mixer_epilogue_kernel[(rows, triton.cdiv(total_d, 1024))](
        x2,
        delta,
        gamma,
        dkappa,
        out,
        total_d,
        TOTAL_D=total_d,
        BLOCK_D=1024,
        num_warps=4,
    )
    return out.view(orig_shape)


def fused_hy4_loopcd_hidden(
    m_final: torch.Tensor,
    m_ref: torch.Tensor,
    omega_per_token: torch.Tensor,
    *,
    rms_match: bool = True,
    eps: float = 1e-5,
) -> torch.Tensor:
    orig_shape = m_final.shape
    total_d = orig_shape[-1]
    f2 = m_final.contiguous().view(-1, total_d)
    r2 = m_ref.contiguous().view(-1, total_d)
    rows = f2.shape[0]
    if rows == 0:
        return m_final
    out = torch.empty_like(f2)
    _hy4_loopcd_hidden_kernel[(rows,)](
        f2,
        r2,
        omega_per_token,
        out,
        total_d,
        RMS_MATCH=bool(rms_match),
        EPS=float(eps),
        TOTAL_D=total_d,
        BLOCK_D=1024,
        num_warps=8,
    )
    return out.view(orig_shape)
