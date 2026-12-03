# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Merlin Contributors
"""Topology- & DCP2-aware Looped Transformer runtime for NVIDIA ``HYV4Flash`` serving.

Supports:
  - Cross-PP [21, 21] (or [18, 24]) loop execution across ``TP2xPP2xDCP2`` (``hy4flash-4x48g-tp2pp2-sm86-looped``)
    and ``TP4xPP2xDCP2`` (``hy4flash-octo-3090-looped``)
  - ``core_end <= 25`` DFly2 locality enforcement so all 5 DFly2 KV/index source layers
    ``[25, 29, 33, 37, 41]`` remain single-pass in Coda on ``PP1``
  - Pass-0 ``FlashEngram.prepare`` caching on ``L11`` & ``L21`` (zero host-RAM reads on ``p >= 1``)
  - ``LoopSegmentedCUDAGraph`` FULL decode capture + fused ``hy4_loop_kernels``
  - ``<think:opensource>`` (``120029``) -> ``</think:opensource>`` (``120030``) ``LoopThinkingSpanTracker``
  - Post-``BF16_GEMM`` TP-aware ``Hy4SlicedLoRALinear`` + zero-overhead ``kv_b_proj`` ``W_UK_T/W_UV`` folding
  - ``VLLM_LOOPED_DFLY_CKPT`` sidecar overlay & ``/collective_rpc`` hot-swap (``reload_loop_adapters``, ``set_loop_cd_omega``)
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.utils.torch_utils import direct_register_custom_op, vllm_lib

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Environment / runtime configuration
# ---------------------------------------------------------------------------

ENV_LOOPED_CKPT = "VLLM_LOOPED_CKPT"
ENV_LOOPED_ZERO_INIT = "VLLM_LOOPED_ZERO_INIT"
ENV_LOOPED_PASSES = "VLLM_LOOPED_PASSES"
ENV_LOOPED_MODE = "VLLM_LOOPED_MODE"
ENV_LOOPED_CORE_START = "VLLM_LOOPED_CORE_START"
ENV_LOOPED_CORE_END = "VLLM_LOOPED_CORE_END"
ENV_LOOPED_ABLATE = "VLLM_LOOPED_ABLATE"
ENV_LOOP_CD_OMEGA = "VLLM_LOOP_CD_OMEGA"
ENV_LOOP_CD_REF = "VLLM_LOOP_CD_REF"
ENV_LOOP_CD_RMS_MATCH = "VLLM_LOOP_CD_RMS_MATCH"
ENV_LOOP_CD_THINKING = "VLLM_LOOP_CD_THINKING"
ENV_LOOPED_FP32_LORA = "VLLM_LOOPED_FP32_LORA"
ENV_LOOPED_DFLY_CKPT = "VLLM_LOOPED_DFLY_CKPT"

THINK_START_TOKEN_ID = 120029  # <think:opensource>
THINK_END_TOKEN_ID = 120030    # </think:opensource>
DFLY_SOURCE_LAYERS = (25, 29, 33, 37, 41)

LOOP_PP_HANDOFF_OP_NAME = "vllm::hy4_flash_loop_pp_handoff"

OP_SEND_PASS0 = 0
OP_SEND_TENSOR = 1
OP_RECV_TENSOR = 2

_DUMMY_RUN_ACTIVE = False


def set_loop_dummy_run(flag: bool) -> None:
    global _DUMMY_RUN_ACTIVE
    _DUMMY_RUN_ACTIVE = bool(flag)


def get_loop_dummy_run() -> bool:
    return _DUMMY_RUN_ACTIVE


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def clamp_slot(idx: int, n_slots: int, max_slot: int | None = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def get_loop_inner_model(model: nn.Module | None) -> nn.Module | None:
    """Return the inner ``HYV4FlashModel`` holding loop adapters and static buffers."""
    if model is None:
        return None
    lm = getattr(model, "language_model", None)
    if lm is not None and hasattr(lm, "model"):
        inner = lm.model
    else:
        inner = getattr(model, "model", model)
    if inner is not None and getattr(inner, "loop_cfg", None) is not None:
        return inner
    return None


def is_looped_hy4flash_enabled() -> bool:
    if os.environ.get(ENV_LOOPED_CKPT, "").strip():
        return True
    if _parse_bool_env(ENV_LOOPED_ZERO_INIT, False):
        return True
    raw_passes = os.environ.get(ENV_LOOPED_PASSES, "").strip()
    return bool(raw_passes and int(raw_passes) > 1)


@dataclasses.dataclass
class Hy4LoopRuntimeConfig:
    ckpt_path: str | None = None
    zero_init: bool = False
    core_start: int = 9
    core_end: int = 25
    num_passes: int = 3
    mode: str = "gated_workspace"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "mla_and_latent_moe"
    lora_moe_router: bool = True
    router_lora_rank: int = 16
    coda_lora_rank: int = 16
    coda_lora_layers: int = 8
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    max_passes: int = 8
    t_max: int | None = None
    ablate: bool = False
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True

    @property
    def max_extra_passes(self) -> int:
        return (self.max_passes - 1) if self.per_pass_conditioning else 0

    @property
    def max_trained_slot(self) -> int | None:
        if self.t_max is not None and int(self.t_max) >= 2:
            return max(0, int(self.t_max) - 2)
        return None

    @classmethod
    def from_env(cls) -> Hy4LoopRuntimeConfig | None:
        if not is_looped_hy4flash_enabled():
            return None
        ckpt = os.environ.get(ENV_LOOPED_CKPT, "").strip() or None
        zero_init = _parse_bool_env(ENV_LOOPED_ZERO_INIT, False)
        fields_dict: dict[str, Any] = {"ckpt_path": ckpt, "zero_init": zero_init}

        if ckpt is not None:
            json_path = Path(ckpt).with_suffix(".json")
            if json_path.is_file():
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                raw_lc = meta.get("loop_config") if isinstance(meta.get("loop_config"), dict) else meta
                raw_tmax = raw_lc.get("t_max", raw_lc.get("T_max", meta.get("T_max")))
                if raw_tmax is not None:
                    fields_dict["t_max"] = int(raw_tmax)
                for f in dataclasses.fields(cls):
                    if f.name in raw_lc and raw_lc[f.name] is not None and f.name not in ("ckpt_path", "zero_init"):
                        fields_dict[f.name] = raw_lc[f.name]

        if v := os.environ.get(ENV_LOOPED_PASSES, "").strip():
            fields_dict["num_passes"] = int(v)
        if v := os.environ.get(ENV_LOOPED_MODE, "").strip():
            fields_dict["mode"] = v
        if v := os.environ.get(ENV_LOOPED_CORE_START, "").strip():
            fields_dict["core_start"] = int(v)
        if v := os.environ.get(ENV_LOOPED_CORE_END, "").strip():
            fields_dict["core_end"] = int(v)
        if v := os.environ.get(ENV_LOOPED_ABLATE, "").strip():
            fields_dict["ablate"] = _parse_bool_env(ENV_LOOPED_ABLATE, False)
        if v := os.environ.get(ENV_LOOP_CD_OMEGA, "").strip():
            fields_dict["loop_cd_omega"] = float(v)
        if v := os.environ.get(ENV_LOOP_CD_REF, "").strip():
            fields_dict["loop_cd_ref"] = v
        if v := os.environ.get(ENV_LOOP_CD_RMS_MATCH, "").strip():
            fields_dict["loop_cd_rms_match"] = _parse_bool_env(ENV_LOOP_CD_RMS_MATCH, True)
        if v := os.environ.get(ENV_LOOP_CD_THINKING, "").strip():
            fields_dict["loop_cd_thinking"] = _parse_bool_env(ENV_LOOP_CD_THINKING, True)
        if v := os.environ.get(ENV_LOOPED_FP32_LORA, "").strip():
            fields_dict["fp32_lora_eval"] = _parse_bool_env(ENV_LOOPED_FP32_LORA, False)

        cfg = cls(**fields_dict)
        if cfg.core_end > min(DFLY_SOURCE_LAYERS):
            raise ValueError(
                f"DFly2 locality violation: core_end={cfg.core_end} overlaps DFly2 source layers "
                f"{DFLY_SOURCE_LAYERS} (require core_end <= {min(DFLY_SOURCE_LAYERS)})"
            )
        if cfg.num_passes > cfg.max_passes:
            cfg.max_passes = cfg.num_passes
        return cfg


# ---------------------------------------------------------------------------
# Pipeline Topology & Segmented CUDA Graph
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LoopPPTopology:
    pp_rank: int
    pp_size: int
    core_start: int
    core_end: int
    num_passes: int
    stage_ranges: tuple[tuple[int, int], ...]
    core_stages: tuple[int, ...]
    core_first_stage: int
    core_last_stage: int
    local_start: int
    local_end: int
    local_prelude_ids: tuple[int, ...]
    local_core_ids: tuple[int, ...]
    local_coda_ids: tuple[int, ...]

    @property
    def is_core_stage(self) -> bool:
        return bool(self.local_core_ids)

    @property
    def is_cross_pp_core(self) -> bool:
        return len(self.core_stages) > 1

    @property
    def skips_worker_pp_send(self) -> bool:
        return (
            self.pp_size > 1
            and self.num_passes > 1
            and self.is_cross_pp_core
            and self.is_core_stage
            and self.pp_rank < self.core_last_stage
        )

    @property
    def needs_loop_comm(self) -> bool:
        return (
            self.pp_size > 1
            and self.num_passes > 1
            and self.is_cross_pp_core
            and self.is_core_stage
        )


def compute_loop_pp_topology(
    pp_rank: int,
    pp_size: int,
    stage_ranges: Sequence[tuple[int, int]],
    core_start: int,
    core_end: int,
    num_passes: int,
) -> LoopPPTopology:
    ranges = tuple((int(s), int(e)) for s, e in stage_ranges)
    core_stages = tuple(
        r for r, (rs, re) in enumerate(ranges) if max(rs, core_start) < min(re, core_end)
    )
    if not core_stages:
        raise ValueError(f"Core [{core_start}, {core_end}) does not overlap any PP stage {ranges}")
    ls, le = ranges[pp_rank]
    prelude_ids = tuple(idx for idx in range(ls, le) if idx < core_start)
    core_ids = tuple(idx for idx in range(ls, le) if core_start <= idx < core_end)
    coda_ids = tuple(idx for idx in range(ls, le) if idx >= core_end)
    return LoopPPTopology(
        pp_rank=int(pp_rank),
        pp_size=int(pp_size),
        core_start=int(core_start),
        core_end=int(core_end),
        num_passes=int(num_passes),
        stage_ranges=ranges,
        core_stages=core_stages,
        core_first_stage=core_stages[0],
        core_last_stage=core_stages[-1],
        local_start=ls,
        local_end=le,
        local_prelude_ids=prelude_ids,
        local_core_ids=core_ids,
        local_coda_ids=coda_ids,
    )


def is_cross_pp_looping_active(pp_size: int, num_hidden_layers: int = 42) -> bool:
    if int(pp_size) <= 1 or not is_looped_hy4flash_enabled():
        return False
    cfg = Hy4LoopRuntimeConfig.from_env()
    if cfg is None or cfg.num_passes <= 1:
        return False
    from vllm.distributed.utils import get_pp_indices

    stage_ranges = [
        get_pp_indices(int(num_hidden_layers), r, int(pp_size))
        for r in range(int(pp_size))
    ]
    topo = compute_loop_pp_topology(
        pp_rank=0,
        pp_size=int(pp_size),
        stage_ranges=stage_ranges,
        core_start=cfg.core_start,
        core_end=cfg.core_end,
        num_passes=cfg.num_passes,
    )
    return bool(topo.is_cross_pp_core)


def model_skips_worker_pp_send(model: nn.Module | None) -> bool:
    inner = get_loop_inner_model(model)
    topo = getattr(inner, "loop_topo", None) if inner is not None else None
    return bool(topo is not None and topo.skips_worker_pp_send)


def model_receives_pass0_static_p2p(model: nn.Module | None) -> bool:
    inner = get_loop_inner_model(model)
    topo = getattr(inner, "loop_topo", None) if inner is not None else None
    return bool(
        topo is not None
        and topo.needs_loop_comm
        and topo.pp_rank > topo.core_first_stage
    )


def extra_pass_tag(extra_idx: int) -> str:
    """Digit-free pass tag (`loop_pass_b`, `loop_pass_c`, ...) preserving single integer in layer prefix."""
    val = int(extra_idx) + 1
    chars: list[str] = []
    while True:
        chars.append(chr(ord("a") + (val % 26)))
        val //= 26
        if val == 0:
            break
    return "loop_pass_" + "".join(reversed(chars))


_ACTIVE_SEGMENTED_CG: LoopSegmentedCUDAGraph | None = None


def get_active_loop_segmented_cg() -> LoopSegmentedCUDAGraph | None:
    return _ACTIVE_SEGMENTED_CG


@contextlib.contextmanager
def _maybe_stream(stream: torch.cuda.Stream | None):
    if stream is not None and stream != torch.cuda.current_stream(stream.device):
        with torch.cuda.stream(stream):
            yield
    else:
        yield


class LoopSegmentedCUDAGraph:
    """Per-pass CUDA-graph runner that breaks capture/replay ONLY at Cross-PP P2P handoffs."""

    def __init__(self) -> None:
        self._ops: list[tuple[str, Any]] = []
        self._pool: Any = None
        self._current_graph: torch.cuda.CUDAGraph | None = None
        self._capturing = False

    @property
    def is_capturing(self) -> bool:
        return self._capturing

    @property
    def num_segments(self) -> int:
        return sum(1 for kind, _ in self._ops if kind == "graph")

    @property
    def num_handoffs(self) -> int:
        return sum(1 for kind, _ in self._ops if kind == "handoff")

    def _begin_segment(self) -> None:
        g = torch.cuda.CUDAGraph()
        g.capture_begin(pool=self._pool)
        self._current_graph = g

    def _end_segment(self) -> None:
        if self._current_graph is not None:
            self._current_graph.capture_end()
            self._ops.append(("graph", self._current_graph))
            self._current_graph = None

    def record_handoff(self, fn: Callable[..., Any], *args: Any) -> Any:
        from vllm.model_executor.offloader.base import get_offloader

        get_offloader().join_after_forward()
        self._end_segment()
        out = fn(*args)
        self._ops.append(("handoff", (fn, args)))
        self._begin_segment()
        return out

    def capture(
        self,
        run_fn: Callable[[], Any],
        pool: Any,
        stream: torch.cuda.Stream | None = None,
    ) -> Any:
        global _ACTIVE_SEGMENTED_CG
        if _ACTIVE_SEGMENTED_CG is not None:
            raise RuntimeError("Nested LoopSegmentedCUDAGraph capture is unsupported")
        self._ops.clear()
        self._pool = pool
        self._capturing = True
        _ACTIVE_SEGMENTED_CG = self
        try:
            with _maybe_stream(stream):
                self._begin_segment()
                out = run_fn()
                from vllm.model_executor.offloader.base import get_offloader

                get_offloader().join_after_forward()
                self._end_segment()
            return out
        except BaseException:
            if self._current_graph is not None:
                try:
                    self._current_graph.capture_end()
                except Exception:
                    pass
                self._current_graph = None
            raise
        finally:
            self._capturing = False
            _ACTIVE_SEGMENTED_CG = None

    def replay(self) -> None:
        for kind, payload in self._ops:
            if kind == "graph":
                payload.replay()
            else:
                fn, args = payload
                fn(*args)


def hy4_flash_loop_pp_handoff_impl(
    send_tensor: torch.Tensor,
    recv_buf: torch.Tensor,
    op_kind: int,
    peer_stage: int,
) -> None:
    if get_loop_dummy_run():
        if (
            op_kind == OP_RECV_TENSOR
            and recv_buf.numel() > 0
            and send_tensor.data_ptr() != recv_buf.data_ptr()
        ):
            n = min(send_tensor.shape[0], recv_buf.shape[0])
            w = min(send_tensor.shape[-1], recv_buf.shape[-1])
            recv_buf[:n, :w].copy_(send_tensor[:n, :w])
        return

    pp = get_pp_group()
    if pp.world_size <= 1:
        if op_kind == OP_RECV_TENSOR and send_tensor.data_ptr() != recv_buf.data_ptr():
            recv_buf[: send_tensor.shape[0]].copy_(send_tensor)
        return

    if op_kind == OP_SEND_PASS0:
        pp.send_tensor_dict(
            {"hidden_states": send_tensor if send_tensor.is_contiguous() else send_tensor.contiguous()},
            dst=int(peer_stage),
            all_gather_group=get_tp_group(),
        )
    elif op_kind == OP_SEND_TENSOR:
        buf = send_tensor if send_tensor.is_contiguous() else send_tensor.contiguous()
        handle = torch.distributed.isend(buf, dst=pp.ranks[int(peer_stage)], group=pp.device_group)
        handle.wait()
    elif op_kind == OP_RECV_TENSOR:
        handle = torch.distributed.irecv(recv_buf, src=pp.ranks[int(peer_stage)], group=pp.device_group)
        handle.wait()
    else:
        raise ValueError(f"Unknown Cross-PP op_kind={op_kind}")


@eager_break_during_capture
def hy4_flash_loop_pp_handoff(
    send_tensor: torch.Tensor,
    recv_buf: torch.Tensor,
    op_kind: int,
    peer_stage: int,
) -> None:
    seg_cg = get_active_loop_segmented_cg()
    if seg_cg is not None and seg_cg.is_capturing and torch.cuda.is_current_stream_capturing():
        seg_cg.record_handoff(
            hy4_flash_loop_pp_handoff_impl,
            send_tensor,
            recv_buf,
            int(op_kind),
            int(peer_stage),
        )
        return
    hy4_flash_loop_pp_handoff_impl(send_tensor, recv_buf, int(op_kind), int(peer_stage))


def hy4_flash_loop_pp_handoff_fake(
    send_tensor: torch.Tensor,
    recv_buf: torch.Tensor,
    op_kind: int,
    peer_stage: int,
) -> None:
    return None


if not hasattr(torch.ops.vllm, "hy4_flash_loop_pp_handoff"):
    direct_register_custom_op(
        op_name="hy4_flash_loop_pp_handoff",
        op_func=hy4_flash_loop_pp_handoff,
        mutates_args=["recv_buf"],
        fake_impl=hy4_flash_loop_pp_handoff_fake,
        target_lib=vllm_lib,
    )


def _exec_pp_handoff(
    send_tensor: torch.Tensor,
    recv_buf: torch.Tensor,
    op_kind: int,
    peer_stage: int,
) -> None:
    torch.ops.vllm.hy4_flash_loop_pp_handoff(
        send_tensor, recv_buf, int(op_kind), int(peer_stage)
    )


# ---------------------------------------------------------------------------
# Thinking Span Tracker (<think:opensource> 120029 .. </think:opensource> 120030)
# ---------------------------------------------------------------------------


class LoopThinkingSpanTracker:
    """Zero-host-sync GPU-resident tracker for `<think:opensource>` (120029) -> `</think:opensource>` (120030) spans."""

    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        think_start_id: int = THINK_START_TOKEN_ID,
        think_end_id: int = THINK_END_TOKEN_ID,
    ) -> None:
        self.max_num_reqs = int(max_num_reqs)
        self.device = device
        self.think_start_id = int(think_start_id)
        self.think_end_id = int(think_end_id)
        # Slot max_num_reqs acts as a sink slot for masked/invalid entries.
        self.req_in_think = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.bool, device=device
        )

    def on_remove_request(self, req_index: int) -> None:
        if 0 <= int(req_index) < self.max_num_reqs:
            self.req_in_think[int(req_index)] = False

    def _scan_tokens_cpu(self, state: bool, tokens: Sequence[int]) -> bool:
        s = state
        for tid in tokens:
            t = int(tid)
            if t == self.think_start_id:
                s = True
            elif t == self.think_end_id:
                s = False
        return s

    def on_add_request(self, req_index: int, prefill_token_ids: Sequence[int]) -> None:
        if 0 <= int(req_index) < self.max_num_reqs:
            self.req_in_think[int(req_index)] = self._scan_tokens_cpu(
                False, prefill_token_ids
            )

    def on_postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
    ) -> None:
        if sampled_tokens.numel() == 0 or idx_mapping.numel() == 0:
            return
        req_idx = idx_mapping.to(torch.int64)
        valid_req = (req_idx >= 0) & (req_idx < self.max_num_reqs)
        safe_req = torch.where(valid_req, req_idx, self.max_num_reqs)
        state = self.req_in_think[safe_req]
        samp2 = sampled_tokens.unsqueeze(-1) if sampled_tokens.ndim == 1 else sampled_tokens
        width = samp2.shape[1]
        for j in range(width):
            step_active = valid_req & (num_sampled > j)
            tok = samp2[:, j]
            state = torch.where(
                step_active & (tok == self.think_start_id),
                True,
                torch.where(step_active & (tok == self.think_end_id), False, state),
            )
        self.req_in_think[safe_req] = torch.where(valid_req, state, False)
        self.req_in_think[self.max_num_reqs] = False

    def fill_omega_buffer(
        self,
        omega_buf: torch.Tensor,
        omega: float,
        loop_cd_thinking: bool,
        input_batch: Any,
        decode_query_len: int,
    ) -> None:
        n_pad = int(input_batch.num_tokens_after_padding)
        n_real = int(getattr(input_batch, "num_tokens", n_pad))
        omega_buf[:n_pad].zero_()
        omega_f = float(omega)
        if omega_f == 0.0 or n_real == 0:
            return
        if not loop_cd_thinking:
            omega_buf[:n_real].fill_(omega_f)
            return

        is_decode_np = ~input_batch.is_prefilling_np
        if not bool(is_decode_np.any()):
            return

        num_reqs = int(input_batch.num_reqs)
        dev = omega_buf.device
        q_s = input_batch.query_start_loc[:num_reqs].to(torch.int64)
        q_e = input_batch.query_start_loc[1 : num_reqs + 1].to(torch.int64)
        req_idx = input_batch.idx_mapping[:num_reqs].to(torch.int64)
        valid_req = (req_idx >= 0) & (req_idx < self.max_num_reqs)
        if input_batch.has_prefill:
            is_decode_req = (
                torch.as_tensor(is_decode_np[:num_reqs], device=dev, dtype=torch.bool)
                & valid_req
            )
        else:
            is_decode_req = valid_req
        safe_req = torch.where(is_decode_req, req_idx, self.max_num_reqs)
        state = self.req_in_think[safe_req]
        trash_pos = torch.tensor(n_pad, dtype=torch.int64, device=dev)
        n_steps = max(1, int(decode_query_len))
        for j in range(n_steps):
            pos = q_s + j
            in_bounds = is_decode_req & (pos < q_e)
            safe_pos = torch.where(in_bounds, pos, trash_pos)
            if j > 0:
                tok = input_batch.input_ids[torch.where(in_bounds, pos, 0)]
                state = torch.where(
                    in_bounds & (tok == self.think_start_id),
                    True,
                    torch.where(in_bounds & (tok == self.think_end_id), False, state),
                )
            vals = torch.where(in_bounds & state, omega_f, 0.0).to(omega_buf.dtype)
            omega_buf[safe_pos] = vals


# ---------------------------------------------------------------------------
# Fused Pre-Folded Inference Modules & Post-BF16_GEMM SlicedLoRALinear
# ---------------------------------------------------------------------------


class IHCPreFoldedWorkspaceEntry(nn.Module):
    def __init__(
        self,
        hidden_size: int = 3072,
        hc_mult: int = 4,
        entry_rank: int = 128,
        max_extra_passes: int = 7,
        eps: float = 1e-6,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.hc_hidden = self.hc_mult * self.hidden_size
        self.entry_rank = int(entry_rank)
        self.eps = float(eps)

        self.norm_s_weight = nn.Parameter(
            torch.ones(self.hc_hidden, dtype=torch.float32, device=device), requires_grad=False
        )
        self.norm_a_weight = nn.Parameter(
            torch.ones(self.hc_hidden, dtype=torch.float32, device=device), requires_grad=False
        )
        self.entry_a = nn.Parameter(
            torch.zeros(self.entry_rank, 2 * self.hc_hidden, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.entry_b = nn.Parameter(
            torch.zeros(self.hc_hidden, self.entry_rank, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        n_slots = max(1, int(max_extra_passes))
        # Pre-folded per-extra-pass tanh(gs) and gm buffers so replay reads static pointers!
        self.tanh_gs_per_pass = nn.Parameter(
            torch.zeros(n_slots, self.hc_hidden, dtype=torch.float32, device=device), requires_grad=False
        )
        self.gm_per_pass = nn.Parameter(
            torch.zeros(n_slots, self.hc_hidden, dtype=torch.float32, device=device), requires_grad=False
        )
        # Raw checkpoint tensors kept on CPU for re-folding if T changes
        self._raw_gates: dict[str, torch.Tensor] = {}

    def load_canonical(
        self,
        tensors: dict[str, torch.Tensor],
        num_passes: int,
        max_slot: int | None,
    ) -> int:
        cnt = 0
        with torch.no_grad():
            if "workspace_entry.norm_s.weight" in tensors:
                self.norm_s_weight.copy_(tensors["workspace_entry.norm_s.weight"].to(self.norm_s_weight.device, torch.float32))
                cnt += 1
            if "workspace_entry.norm_a.weight" in tensors:
                self.norm_a_weight.copy_(tensors["workspace_entry.norm_a.weight"].to(self.norm_a_weight.device, torch.float32))
                cnt += 1
            if "workspace_entry.entry_a" in tensors:
                self.entry_a.copy_(tensors["workspace_entry.entry_a"].to(self.entry_a.device, torch.bfloat16))
                cnt += 1
            if "workspace_entry.entry_b" in tensors:
                self.entry_b.copy_(tensors["workspace_entry.entry_b"].to(self.entry_b.device, torch.bfloat16))
                cnt += 1
            for gk in (
                "g_state_base",
                "g_mix_base",
                "g_state_pass",
                "g_state_rem",
                "g_mix_pass",
                "g_mix_rem",
            ):
                fk = f"workspace_entry.{gk}"
                if fk in tensors:
                    self._raw_gates[gk] = tensors[fk].detach().cpu().float()
                    cnt += 1
            self.refold_gates(num_passes, max_slot)
        return cnt

    def refold_gates(self, num_passes: int, max_slot: int | None) -> None:
        if not self._raw_gates:
            self.tanh_gs_per_pass.zero_()
            self.gm_per_pass.zero_()
            return
        gs_b = self._raw_gates["g_state_base"]
        gm_b = self._raw_gates["g_mix_base"]
        gs_p = self._raw_gates.get("g_state_pass")
        gs_r = self._raw_gates.get("g_state_rem")
        gm_p = self._raw_gates.get("g_mix_pass")
        gm_r = self._raw_gates.get("g_mix_rem")
        T = int(num_passes)
        with torch.no_grad():
            self.tanh_gs_per_pass.zero_()
            self.gm_per_pass.zero_()
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                gs = gs_b.clone()
                gm = gm_b.clone()
                if gs_p is not None and gs_r is not None:
                    pi = clamp_slot(p_idx, gs_p.shape[0], max_slot)
                    ri = clamp_slot(rem_idx, gs_r.shape[0], max_slot)
                    gs = gs + gs_p[pi] + gs_r[ri]
                    gm = gm + gm_p[pi] + gm_r[ri]
                if p_idx < self.tanh_gs_per_pass.shape[0]:
                    self.tanh_gs_per_pass[p_idx].copy_(torch.tanh(gs).to(self.tanh_gs_per_pass.device))
                    self.gm_per_pass[p_idx].copy_(gm.to(self.gm_per_pass.device))

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor, extra_pass_idx: int) -> torch.Tensor:
        from vllm.merlin.hy4_loop_kernels import fused_ihc_workspace_entry

        slot = min(int(extra_pass_idx), self.tanh_gs_per_pass.shape[0] - 1)
        return fused_ihc_workspace_entry(
            anchor,
            s_prev,
            self.norm_s_weight,
            self.norm_a_weight,
            self.entry_a,
            self.entry_b,
            self.tanh_gs_per_pass[slot],
            self.gm_per_pass[slot],
            hc_mult=self.hc_mult,
            group_size=self.hidden_size,
            eps=self.eps,
        )


class IHCPreFoldedCrossPassMixer(nn.Module):
    def __init__(
        self,
        hidden_size: int = 3072,
        hc_mult: int = 4,
        mixer_rank: int = 128,
        max_extra_passes: int = 7,
        eps: float = 1e-6,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.hc_hidden = self.hc_mult * self.hidden_size
        self.mixer_rank = int(mixer_rank)
        self.eps = float(eps)

        self.norm_weight = nn.Parameter(
            torch.ones(self.hc_hidden, dtype=torch.float32, device=device), requires_grad=False
        )
        self.mix_a = nn.Parameter(
            torch.zeros(self.mixer_rank, self.hc_hidden, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.mix_b = nn.Parameter(
            torch.zeros(self.hc_hidden, self.mixer_rank, dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        n_slots = max(1, int(max_extra_passes))
        self.gamma_per_pass = nn.Parameter(
            torch.zeros(n_slots, self.hc_hidden, dtype=torch.float32, device=device), requires_grad=False
        )
        self.dkappa_per_pass = nn.Parameter(
            torch.zeros(n_slots, self.hc_hidden, dtype=torch.float32, device=device), requires_grad=False
        )
        self._raw_gates: dict[str, torch.Tensor] = {}

    def load_canonical(
        self,
        tensors: dict[str, torch.Tensor],
        prefix: str,
        num_passes: int,
        max_slot: int | None,
    ) -> int:
        cnt = 0
        with torch.no_grad():
            if f"{prefix}.norm.weight" in tensors:
                self.norm_weight.copy_(tensors[f"{prefix}.norm.weight"].to(self.norm_weight.device, torch.float32))
                cnt += 1
            if f"{prefix}.mix_a" in tensors:
                self.mix_a.copy_(tensors[f"{prefix}.mix_a"].to(self.mix_a.device, torch.bfloat16))
                cnt += 1
            if f"{prefix}.mix_b" in tensors:
                self.mix_b.copy_(tensors[f"{prefix}.mix_b"].to(self.mix_b.device, torch.bfloat16))
                cnt += 1
            for gk in ("gamma", "delta_kappa", "gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                fk = f"{prefix}.{gk}"
                if fk in tensors:
                    self._raw_gates[gk] = tensors[fk].detach().cpu().float()
                    cnt += 1
            self.refold_gates(num_passes, max_slot)
        return cnt

    def refold_gates(self, num_passes: int, max_slot: int | None) -> None:
        if not self._raw_gates:
            self.gamma_per_pass.zero_()
            self.dkappa_per_pass.zero_()
            return
        g_b = self._raw_gates["gamma"]
        dk_b = self._raw_gates["delta_kappa"]
        g_p = self._raw_gates.get("gamma_pass")
        g_r = self._raw_gates.get("gamma_rem")
        dk_p = self._raw_gates.get("dkappa_pass")
        dk_r = self._raw_gates.get("dkappa_rem")
        T = int(num_passes)
        with torch.no_grad():
            self.gamma_per_pass.zero_()
            self.dkappa_per_pass.zero_()
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                g = g_b.clone()
                dk = dk_b.clone()
                if g_p is not None and g_r is not None:
                    pi = clamp_slot(p_idx, g_p.shape[0], max_slot)
                    ri = clamp_slot(rem_idx, g_r.shape[0], max_slot)
                    g = g + g_p[pi] + g_r[ri]
                    dk = dk + dk_p[pi] + dk_r[ri]
                if p_idx < self.gamma_per_pass.shape[0]:
                    self.gamma_per_pass[p_idx].copy_(g.to(self.gamma_per_pass.device))
                    self.dkappa_per_pass[p_idx].copy_(dk.to(self.dkappa_per_pass.device))

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor, extra_pass_idx: int) -> torch.Tensor:
        from vllm.merlin.hy4_loop_kernels import fused_ihc_cross_pass_mixer

        slot = min(int(extra_pass_idx), self.gamma_per_pass.shape[0] - 1)
        return fused_ihc_cross_pass_mixer(
            x,
            m_prev,
            self.norm_weight,
            self.mix_a,
            self.mix_b,
            self.gamma_per_pass[slot],
            self.dkappa_per_pass[slot],
            hc_mult=self.hc_mult,
            group_size=self.hidden_size,
            eps=self.eps,
        )


class Hy4SlicedLoRALinear(nn.Module):
    """Static pass-bound TP-aware LoRA wrapper preserving ``MERLIN_HY4_BF16_GEMM`` and ``MERLIN_HY4_PAIR_REDUCE``.

    Pre-folds ``scale * (1 + pass_delta[pi] + rem_delta[ri])`` directly into ``lora_b`` at load/hot-swap
    time so CUDA graph replay executes ONLY 2 tiny GEMMs (``[M, K] -> [M, R] -> [M, N]``) with zero
    elementwise gate ops!
    """

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        in_features_full: int,
        out_features_full: int,
        rank: int = 16,
        alpha: float = 32.0,
        sharding: str = "replicated",  # "replicated" | "column" | "merged_column_2" | "row"
        tp_rank: int = 0,
        tp_size: int = 1,
        reduce_results: bool = True,
        fp32_lora: bool = False,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.sharding = sharding
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.reduce_results = bool(reduce_results)
        self.fp32_lora = bool(fp32_lora)
        self.rank = int(rank)
        self.scale = (float(alpha) / float(rank)) if (rank > 0 and alpha > 0) else 1.0

        # Preserve Merlin MoE & linear inspection attributes
        self.merlin_pair_reduce = getattr(base_layer, "merlin_pair_reduce", False)
        self.reduce_commutative = getattr(base_layer, "reduce_commutative", False)
        self.prefix = getattr(base_layer, "prefix", "")
        self.output_sizes = getattr(base_layer, "output_sizes", [])

        in_local = in_features_full // tp_size if sharding == "row" else in_features_full
        out_local = (
            out_features_full // tp_size
            if sharding in ("column", "merged_column_2")
            else out_features_full
        )
        n_branches = 2 if sharding == "merged_column_2" else 1
        self.n_branches = n_branches
        dt = torch.float32 if fp32_lora else torch.bfloat16

        self.lora_a = nn.Parameter(
            torch.zeros(n_branches * rank, in_local, dtype=dt, device=device), requires_grad=False
        )
        self.lora_b_folded = nn.Parameter(
            torch.zeros(out_local, n_branches * rank, dtype=dt, device=device), requires_grad=False
        )

    @property
    def weight(self):
        return getattr(self.base_layer, "weight", None)

    def load_single_folded(
        self,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        pass_delta: torch.Tensor | None,
        rem_delta: torch.Tensor | None,
        *,
        p_idx: int,
        rem_idx: int,
        max_slot: int | None,
    ) -> None:
        with torch.no_grad():
            gate = torch.ones(self.rank, dtype=torch.float32)
            if pass_delta is not None and rem_delta is not None:
                pi = clamp_slot(p_idx, pass_delta.shape[0], max_slot)
                ri = clamp_slot(rem_idx, rem_delta.shape[0], max_slot)
                gate = 1.0 + pass_delta[pi].cpu().float() + rem_delta[ri].cpu().float()

            if self.sharding == "replicated":
                a_s = lora_a.cpu().float()
                b_s = lora_b.cpu().float()
            elif self.sharding == "column":
                a_s = lora_a.cpu().float()
                c = lora_b.shape[0] // self.tp_size
                b_s = lora_b[self.tp_rank * c : (self.tp_rank + 1) * c].cpu().float()
            elif self.sharding == "row":
                c = lora_a.shape[1] // self.tp_size
                a_s = lora_a[:, self.tp_rank * c : (self.tp_rank + 1) * c].cpu().float()
                b_s = lora_b.cpu().float()
            else:
                raise ValueError(f"Invalid sharding {self.sharding}")

            b_folded = b_s * (gate.unsqueeze(0) * self.scale)
            self.lora_a.copy_(a_s.to(device=self.lora_a.device, dtype=self.lora_a.dtype))
            self.lora_b_folded.copy_(
                b_folded.to(device=self.lora_b_folded.device, dtype=self.lora_b_folded.dtype)
            )

    def load_merged_2_folded(
        self,
        ga: torch.Tensor,
        gb: torch.Tensor,
        gpd: torch.Tensor | None,
        grd: torch.Tensor | None,
        ua: torch.Tensor,
        ub: torch.Tensor,
        upd: torch.Tensor | None,
        urd: torch.Tensor | None,
        *,
        p_idx: int,
        rem_idx: int,
        max_slot: int | None,
    ) -> None:
        with torch.no_grad():
            gg = torch.ones(self.rank, dtype=torch.float32)
            ug = torch.ones(self.rank, dtype=torch.float32)
            if gpd is not None and grd is not None:
                pi = clamp_slot(p_idx, gpd.shape[0], max_slot)
                ri = clamp_slot(rem_idx, grd.shape[0], max_slot)
                gg = 1.0 + gpd[pi].cpu().float() + grd[ri].cpu().float()
            if upd is not None and urd is not None:
                pi = clamp_slot(p_idx, upd.shape[0], max_slot)
                ri = clamp_slot(rem_idx, urd.shape[0], max_slot)
                ug = 1.0 + upd[pi].cpu().float() + urd[ri].cpu().float()

            gc = gb.shape[0] // self.tp_size
            uc = ub.shape[0] // self.tp_size
            gb_s = gb[self.tp_rank * gc : (self.tp_rank + 1) * gc].cpu().float() * (gg.unsqueeze(0) * self.scale)
            ub_s = ub[self.tp_rank * uc : (self.tp_rank + 1) * uc].cpu().float() * (ug.unsqueeze(0) * self.scale)

            a_cat = torch.cat([ga.cpu().float(), ua.cpu().float()], dim=0)
            b_blk = torch.zeros((gc + uc, 2 * self.rank), dtype=torch.float32)
            b_blk[:gc, : self.rank] = gb_s
            b_blk[gc:, self.rank :] = ub_s
            self.lora_a.copy_(a_cat.to(device=self.lora_a.device, dtype=self.lora_a.dtype))
            self.lora_b_folded.copy_(
                b_blk.to(device=self.lora_b_folded.device, dtype=self.lora_b_folded.dtype)
            )

    def forward(self, x: torch.Tensor, *args, **kwargs):
        base_out = self.base_layer(x, *args, **kwargs)
        is_tup = isinstance(base_out, tuple)
        y = base_out[0] if is_tup else base_out

        if self.fp32_lora:
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b_folded)
        else:
            dt = self.lora_a.dtype
            delta = F.linear(F.linear(x.to(dt), self.lora_a), self.lora_b_folded)

        if self.sharding == "row" and self.tp_size > 1 and self.reduce_results:
            delta = tensor_model_parallel_all_reduce(delta)

        y = y + delta.to(y.dtype)
        if is_tup:
            return (y, *base_out[1:])
        return y


# ---------------------------------------------------------------------------
# Extra-Pass Shell Construction & LoRA Wiring on HYV4FlashModel
# ---------------------------------------------------------------------------


def is_loop_runtime_parameter_name(name: str) -> bool:
    return (
        ".loop_workspace_entry." in f".{name}"
        or ".loop_mixers." in f".{name}"
        or ".loop_extra_passes." in f".{name}"
        or ".lora_a" in name
        or ".lora_b_folded" in name
    )


def _wrap_pass_lora_set(
    *,
    base_layer_mod: nn.Module,
    config: Any,
    loop_cfg: Hy4LoopRuntimeConfig,
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    is_coda: bool = False,
) -> dict[str, Any]:
    """Create a dictionary of ``Hy4SlicedLoRALinear`` wrappers for one pass over ``base_layer_mod``."""
    rank = loop_cfg.coda_lora_rank if is_coda else loop_cfg.lora_rank
    alpha = loop_cfg.lora_alpha
    fp32 = loop_cfg.fp32_lora_eval
    attn = base_layer_mod.self_attn
    n_heads = attn.num_heads

    handles: dict[str, Any] = {}
    handles["self_attn.q_a_proj"] = Hy4SlicedLoRALinear(
        attn.q_a_proj,
        in_features_full=config.hidden_size,
        out_features_full=config.q_lora_rank,
        rank=rank,
        alpha=alpha,
        sharding="replicated",
        tp_rank=tp_rank,
        tp_size=tp_size,
        fp32_lora=fp32,
        device=device,
    )
    handles["self_attn.kv_a_proj_with_mqa"] = Hy4SlicedLoRALinear(
        attn.kv_a_proj_with_mqa,
        in_features_full=config.hidden_size,
        out_features_full=config.kv_lora_rank + attn.qk_rope_head_dim,
        rank=rank,
        alpha=alpha,
        sharding="replicated",
        tp_rank=tp_rank,
        tp_size=tp_size,
        fp32_lora=fp32,
        device=device,
    )
    handles["self_attn.q_b_proj"] = Hy4SlicedLoRALinear(
        attn.q_b_proj,
        in_features_full=config.q_lora_rank,
        out_features_full=n_heads * attn.qk_head_dim,
        rank=rank,
        alpha=alpha,
        sharding="column",
        tp_rank=tp_rank,
        tp_size=tp_size,
        fp32_lora=fp32,
        device=device,
    )
    handles["self_attn.linear_gate"] = Hy4SlicedLoRALinear(
        attn.linear_gate,
        in_features_full=config.hidden_size,
        out_features_full=n_heads * attn.v_head_dim,
        rank=rank,
        alpha=alpha,
        sharding="column",
        tp_rank=tp_rank,
        tp_size=tp_size,
        fp32_lora=fp32,
        device=device,
    )
    handles["self_attn.o_proj"] = Hy4SlicedLoRALinear(
        attn.o_proj,
        in_features_full=n_heads * attn.v_head_dim,
        out_features_full=config.hidden_size,
        rank=rank,
        alpha=alpha,
        sharding="row",
        tp_rank=tp_rank,
        tp_size=tp_size,
        reduce_results=True,
        fp32_lora=fp32,
        device=device,
    )

    mlp = base_layer_mod.mlp
    if getattr(mlp, "shared_experts", None) is not None:
        inter_se = config.moe_intermediate_size * config.n_shared_experts
        handles["mlp.shared_experts.gate_up_proj"] = Hy4SlicedLoRALinear(
            mlp.shared_experts.gate_up_proj,
            in_features_full=config.hidden_size,
            out_features_full=2 * inter_se,
            rank=rank,
            alpha=alpha,
            sharding="merged_column_2",
            tp_rank=tp_rank,
            tp_size=tp_size,
            fp32_lora=fp32,
            device=device,
        )
        handles["mlp.shared_experts.down_proj"] = Hy4SlicedLoRALinear(
            mlp.shared_experts.down_proj,
            in_features_full=inter_se,
            out_features_full=config.hidden_size,
            rank=rank,
            alpha=alpha,
            sharding="row",
            tp_rank=tp_rank,
            tp_size=tp_size,
            reduce_results=False,  # FusedMoE sums shared_experts + routed_experts once across TP!
            fp32_lora=fp32,
            device=device,
        )
    if getattr(mlp, "routed_expert_down_proj", None) is not None:
        handles["mlp.routed_expert_down_proj"] = Hy4SlicedLoRALinear(
            mlp.routed_expert_down_proj,
            in_features_full=config.hidden_size,
            out_features_full=config.routed_expert_hidden_size,
            rank=rank,
            alpha=alpha,
            sharding="replicated",
            tp_rank=tp_rank,
            tp_size=tp_size,
            fp32_lora=fp32,
            device=device,
        )
        handles["mlp.routed_expert_up_proj"] = Hy4SlicedLoRALinear(
            mlp.routed_expert_up_proj,
            in_features_full=config.routed_expert_hidden_size,
            out_features_full=config.hidden_size,
            rank=rank,
            alpha=alpha,
            sharding="replicated",
            tp_rank=tp_rank,
            tp_size=tp_size,
            fp32_lora=fp32,
            device=device,
        )
    if getattr(mlp, "gate", None) is not None and loop_cfg.lora_moe_router and loop_cfg.router_lora_rank > 0:
        r_rank = loop_cfg.router_lora_rank
        handles["mlp.gate"] = Hy4SlicedLoRALinear(
            mlp.gate,
            in_features_full=config.hidden_size,
            out_features_full=config.num_experts,
            rank=r_rank,
            alpha=float(r_rank) * 2.0 if alpha > 0 else 0.0,
            sharding="replicated",
            tp_rank=tp_rank,
            tp_size=tp_size,
            fp32_lora=True,  # Router gate emits FP32 logits!
            device=device,
        )
    return handles


class _ExtraPassAttnShell(nn.Module):
    def __init__(self, owner: ExtraPassHy4LayerShell) -> None:
        super().__init__()
        self._owner_ref = [owner]

    @property
    def post_proj_norm(self):
        return self._owner_ref[0].base_layer.self_attn.post_proj_norm

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        skip_post_norm: bool = False,
    ) -> torch.Tensor:
        return self._owner_ref[0]._forward_attn(
            positions, hidden_states, skip_post_norm=skip_post_norm
        )


class _ExtraPassMlpShell(nn.Module):
    def __init__(self, owner: ExtraPassHy4LayerShell) -> None:
        super().__init__()
        self._owner_ref = [owner]

    @property
    def combine_output_norm(self):
        return getattr(self._owner_ref[0].base_layer.mlp, "combine_output_norm", None)

    @property
    def post_fc2_norm(self):
        return getattr(self._owner_ref[0].base_layer.mlp, "post_fc2_norm", None)

    def forward(self, hidden_states: torch.Tensor, skip_norm: bool = False) -> torch.Tensor:
        return self._owner_ref[0]._forward_mlp(hidden_states, skip_norm=skip_norm)


class ExtraPassHy4LayerShell(nn.Module):
    """Per-pass shell (`loop_pass_b`, `loop_pass_c`, ...) owning distinct KV/IndexPool caches and pass LoRAs
    while sharing all frozen base weights (including 512 INT4 experts, iHC, norms, and Engram) with Pass 0.
    """

    def __init__(
        self,
        *,
        base_layer: nn.Module,
        vllm_config: Any,
        config: Any,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor,
        pass_prefix: str,
        loop_cfg: Hy4LoopRuntimeConfig,
        tp_rank: int,
        tp_size: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        from vllm.models.hy_v4_flash.backend import build_attention_parts

        self.layer_idx = int(layer_idx)
        self._base_layer_ref = [base_layer]
        self._config_ref = config
        self._loop_cfg = loop_cfg
        self._tp_rank = int(tp_rank)
        self._tp_size = int(tp_size)
        self._device = device
        self.enable_ihc = getattr(base_layer, "enable_ihc", True)
        base_attn = base_layer.self_attn

        # Own a small per-pass kv_b_proj so W_UK_T / W_UV fold pass-specific kv_b_proj LoRA with 0 runtime FLOPs!
        self.kv_b_proj = ColumnParallelLinear(
            base_attn.kv_lora_rank,
            base_attn.num_heads * (base_attn.qk_nope_head_dim + base_attn.v_head_dim),
            bias=False,
            quant_config=None,
            prefix=f"{pass_prefix}.self_attn.kv_b_proj",
        )
        parts = build_attention_parts(
            vllm_config=vllm_config,
            config=config,
            layer_idx=layer_idx,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{pass_prefix}.self_attn",
            kv_b_proj=self.kv_b_proj,
            sinks=base_attn.learnable_sink_param,
            quant_config=vllm_config.quant_config,
        )
        if base_attn._hy4_bf16_gemm if hasattr(base_attn, "_hy4_bf16_gemm") else False:
            parts.mla_attn._hy4_bf16_gemm = True
        elif hasattr(base_attn.mla_attn, "_hy4_bf16_gemm"):
            parts.mla_attn._hy4_bf16_gemm = base_attn.mla_attn._hy4_bf16_gemm

        # Share IndexPool projection weights with Pass-0 indexer while keeping independent k_cache & tail_cache!
        if parts.indexer is not None and base_attn.indexer is not None and hasattr(base_attn.indexer, "query_projection"):
            for attr in (
                "query_projection",
                "head_weight_projection",
                "token_key_projection",
                "token_key_norm",
                "key_value_projection",
                "key_gate_projection",
                "key_norm",
                "intra_group_ape",
            ):
                if hasattr(base_attn.indexer, attr):
                    setattr(parts.indexer, attr, getattr(base_attn.indexer, attr))

        self.indexer = parts.indexer
        self.mla_attn = parts.mla_attn
        self.mla_output_buffer = base_attn.mla_output_buffer
        self._residual_fusion = base_attn._residual_fusion
        self.self_attn = _ExtraPassAttnShell(self)
        self.mlp = _ExtraPassMlpShell(self)
        self.lora_handles = nn.ModuleDict()
        self._moe_runner_ref: list[Any] = []

    @property
    def base_layer(self) -> nn.Module:
        return self._base_layer_ref[0]

    @property
    def hc_attn_layer(self):
        return self.base_layer.hc_attn_layer

    @property
    def hc_mlp_layer(self):
        return self.base_layer.hc_mlp_layer

    @property
    def input_layernorm(self):
        return self.base_layer.input_layernorm

    @property
    def post_attention_layernorm(self):
        return self.base_layer.post_attention_layernorm

    def attach_lora_and_moe(self) -> None:
        if len(self.lora_handles) > 0:
            return
        base_layer = self.base_layer
        self.lora_handles = nn.ModuleDict(
            {
                k.replace(".", "__"): v
                for k, v in _wrap_pass_lora_set(
                    base_layer_mod=base_layer,
                    config=self._config_ref,
                    loop_cfg=self._loop_cfg,
                    tp_rank=self._tp_rank,
                    tp_size=self._tp_size,
                    device=self._device,
                    is_coda=False,
                ).items()
            }
        )
        base_mlp = base_layer.mlp
        shared_shell = nn.Module()
        shared_shell.gate_up_proj = self.lora_handles["mlp__shared_experts__gate_up_proj"]
        shared_shell.down_proj = self.lora_handles["mlp__shared_experts__down_proj"]
        shared_shell.act_fn = base_mlp.shared_experts.act_fn

        runner_clone = copy.copy(base_mlp.experts)
        runner_clone._modules = dict(base_mlp.experts._modules)
        runner_clone.routed_input_transform = self.lora_handles["mlp__routed_expert_down_proj"]
        runner_clone.routed_output_transform = self.lora_handles["mlp__routed_expert_up_proj"]
        runner_clone.shared_experts = shared_shell
        self._moe_runner_ref = [runner_clone]

    def sync_base_kv_b_proj(self) -> None:
        with torch.no_grad():
            self.kv_b_proj.weight.copy_(self.base_layer.self_attn.kv_b_proj.weight)
        self.mla_attn.process_weights_after_loading(torch.bfloat16)

    def _forward_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        skip_post_norm: bool = False,
    ) -> torch.Tensor:
        base_attn = self.base_layer.self_attn
        lh = self.lora_handles
        q_c = base_attn.q_a_layernorm(lh["self_attn__q_a_proj"](hidden_states)[0])
        q = lh["self_attn__q_b_proj"](q_c)[0].reshape(-1, base_attn.num_local_heads, base_attn.qk_head_dim)
        kv = lh["self_attn__kv_a_proj_with_mqa"](hidden_states)[0]
        kv_c, k_pe = kv.split((base_attn.kv_lora_rank, base_attn.qk_rope_head_dim), -1)
        kv_c = base_attn.kv_a_layernorm(kv_c)
        k_pe = k_pe.unsqueeze(1)
        q[..., base_attn.qk_nope_head_dim :], k_pe = base_attn.rotary_emb(
            positions, q[..., base_attn.qk_nope_head_dim :], k_pe
        )
        out = torch.empty(
            (hidden_states.shape[0], base_attn.num_local_heads * base_attn.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._indexer_and_attn(hidden_states, q_c, positions, q, kv_c, k_pe, out, base_attn.rotary_emb)
        gate_out = lh["self_attn__linear_gate"](hidden_states)[0]
        if self._residual_fusion is None:
            out = out * gate_out.sigmoid()
        else:
            out = self._residual_fusion.attention_gate(out, gate_out, enabled=True)
        out = lh["self_attn__o_proj"](out)[0]
        if skip_post_norm:
            return out
        return base_attn.post_proj_norm(out) if base_attn.post_proj_norm is not None else out

    @eager_break_during_capture
    def _indexer_and_attn(self, hidden, q_c, positions, q, kv_c, k_pe, out, rotary_emb):
        if self.indexer is not None:
            self.indexer(hidden, q_c, positions, rotary_emb)
        impl = getattr(self.mla_attn, "impl", None)
        ready = getattr(impl, "record_logical_topk_ready", None)
        if ready is not None:
            ready()
        if self.mla_output_buffer:
            self.mla_attn(q, kv_c, k_pe, output_shape=out.shape, output=out)
        else:
            out.copy_(self.mla_attn(q, kv_c, k_pe, output_shape=out.shape))

    def _forward_mlp(self, hidden_states: torch.Tensor, skip_norm: bool = False) -> torch.Tensor:
        base_mlp = self.base_layer.mlp
        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, orig_shape[-1])
        if "mlp__gate" in self.lora_handles:
            router_logits, _ = self.lora_handles["mlp__gate"](x)
        else:
            router_logits, _ = base_mlp.gate(x)
        out = self._moe_runner_ref[0](hidden_states=x, router_logits=router_logits).view(orig_shape)
        if skip_norm:
            return out
        return base_mlp.combine_output_norm(out) if base_mlp.combine_output_norm is not None else out

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        from vllm.merlin import hy4_chain_fuse as _chain_fuse
        from vllm.merlin import hy4_ihc_fuse

        bl = self.base_layer
        if _chain_fuse.IHC and hidden_states.is_cuda:
            x3 = bl.hc_attn_layer.prepare_input(hidden_states)
            if (
                x3.dtype == torch.bfloat16
                and x3.shape[1:] == (4, 3072)
                and hy4_ihc_fuse.layer_supported(self, x3)
            ):
                return _chain_fuse.forward_layer(self, positions, x3)
        if hy4_ihc_fuse.fuse_requested() and hidden_states.is_cuda:
            x3 = bl.hc_attn_layer.prepare_input(hidden_states)
            if hy4_ihc_fuse.layer_supported(self, x3):
                return hy4_ihc_fuse.forward_layer(self, positions, x3)

        hs = bl.hc_attn_layer.prepare_input(hidden_states)
        h_a, post_a, res_a = bl.hc_attn_layer.pre(hs)
        h_a = bl.input_layernorm(h_a)
        a_out = self._forward_attn(positions, h_a)
        hs = bl.hc_attn_layer.post(a_out, res_a, post_a)

        hs = bl.hc_mlp_layer.prepare_input(hs)
        h_m, post_m, res_m = bl.hc_mlp_layer.pre(hs)
        h_m = bl.post_attention_layernorm(h_m)
        m_out = self._forward_mlp(h_m)
        hs = bl.hc_mlp_layer.post(m_out, res_m, post_m)
        return hs, None


def _install_coda_lora_in_place(
    *,
    coda_layer: nn.Module,
    config: Any,
    loop_cfg: Hy4LoopRuntimeConfig,
    tp_rank: int,
    tp_size: int,
    device: torch.device,
) -> dict[str, Hy4SlicedLoRALinear]:
    """Wrap Coda ``L25..32`` linear modules in-place (preserving ``FusedMoE`` transform pointers & ``BF16_GEMM``)."""
    handles = _wrap_pass_lora_set(
        base_layer_mod=coda_layer,
        config=config,
        loop_cfg=loop_cfg,
        tp_rank=tp_rank,
        tp_size=tp_size,
        device=device,
        is_coda=True,
    )
    attn = coda_layer.self_attn
    attn.q_a_proj = handles["self_attn.q_a_proj"]
    attn.kv_a_proj_with_mqa = handles["self_attn.kv_a_proj_with_mqa"]
    attn.q_b_proj = handles["self_attn.q_b_proj"]
    attn.linear_gate = handles["self_attn.linear_gate"]
    attn.o_proj = handles["self_attn.o_proj"]

    mlp = coda_layer.mlp
    if "mlp.shared_experts.gate_up_proj" in handles:
        mlp.shared_experts.gate_up_proj = handles["mlp.shared_experts.gate_up_proj"]
        mlp.shared_experts.down_proj = handles["mlp.shared_experts.down_proj"]
    if "mlp.routed_expert_down_proj" in handles:
        mlp.routed_expert_down_proj = handles["mlp.routed_expert_down_proj"]
        mlp.routed_expert_up_proj = handles["mlp.routed_expert_up_proj"]
        mlp.experts.routed_input_transform = handles["mlp.routed_expert_down_proj"]
        mlp.experts.routed_output_transform = handles["mlp.routed_expert_up_proj"]
        # Disable side-stream router/down overlap if someone requested it on a wrapped layer
        mlp._router_down_overlap = None
    if "mlp.gate" in handles:
        mlp.gate = handles["mlp.gate"]
    return handles


def install_hy4_loop_runtime(hy4_model: nn.Module, vllm_config: Any) -> None:
    """Attach Cross-PP topology, extra-pass KV/LoRA shells, iHC workspace/mixers, and static P2P buffers."""
    loop_cfg = Hy4LoopRuntimeConfig.from_env()
    hy4_model.loop_cfg = loop_cfg
    hy4_model.loop_topo = None
    hy4_model._loop_cd_omega_buf = None
    if loop_cfg is None or loop_cfg.num_passes <= 1:
        return

    pp = get_pp_group()
    pp_size = pp.world_size
    pp_rank = pp.rank_in_group
    from vllm.distributed.utils import get_pp_indices

    stage_ranges = [
        get_pp_indices(hy4_model.config.num_hidden_layers, r, pp_size)
        for r in range(pp_size)
    ]
    topo = compute_loop_pp_topology(
        pp_rank=pp_rank,
        pp_size=pp_size,
        stage_ranges=stage_ranges,
        core_start=loop_cfg.core_start,
        core_end=loop_cfg.core_end,
        num_passes=loop_cfg.num_passes,
    )
    hy4_model.loop_topo = topo

    dev = torch.device("cuda", torch.cuda.current_device())
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    hc_hidden = hy4_model.config.hc_mult * hy4_model.config.hidden_size

    max_tokens = max(
        int(vllm_config.scheduler_config.max_num_batched_tokens),
        int(vllm_config.scheduler_config.max_num_seqs)
        * (1 + (getattr(vllm_config.speculative_config, "num_speculative_tokens", 0) or 0)),
        max(vllm_config.compilation_config.cudagraph_capture_sizes or [0]),
        256,
    )
    hy4_model._loop_max_tokens = max_tokens

    if pp_rank == topo.core_first_stage and loop_cfg.mode == "gated_workspace":
        hy4_model.loop_workspace_entry = IHCPreFoldedWorkspaceEntry(
            hidden_size=hy4_model.config.hidden_size,
            hc_mult=hy4_model.config.hc_mult,
            entry_rank=loop_cfg.entry_rank,
            max_extra_passes=loop_cfg.max_extra_passes,
            eps=1e-6,
            device=dev,
        )
    else:
        hy4_model.loop_workspace_entry = None

    if topo.is_core_stage:
        hy4_model.loop_mixers = nn.ModuleDict(
            {
                str(lid): IHCPreFoldedCrossPassMixer(
                    hidden_size=hy4_model.config.hidden_size,
                    hc_mult=hy4_model.config.hc_mult,
                    mixer_rank=loop_cfg.mixer_rank,
                    max_extra_passes=loop_cfg.max_extra_passes,
                    eps=1e-6,
                    device=dev,
                )
                for lid in topo.local_core_ids
            }
        )
        extra_passes = nn.ModuleList()
        for ep_idx in range(loop_cfg.num_passes - 1):
            tag = extra_pass_tag(ep_idx)
            per_layer = nn.ModuleDict()
            for lid in topo.local_core_ids:
                per_layer[str(lid)] = ExtraPassHy4LayerShell(
                    base_layer=hy4_model.layers[lid],
                    vllm_config=vllm_config,
                    config=hy4_model.config,
                    layer_idx=lid,
                    topk_indices_buffer=hy4_model.topk_indices_buffer,
                    pass_prefix=f"model.{tag}.layers.{lid}",
                    loop_cfg=loop_cfg,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=dev,
                )
            extra_passes.append(per_layer)
        hy4_model.loop_extra_passes = extra_passes
    else:
        hy4_model.loop_mixers = nn.ModuleDict()
        hy4_model.loop_extra_passes = nn.ModuleList()

    # Coda LoRAs (L25..32) — attached in finalize_hy4_loop_after_base_weights after base load & quant finalize!
    hy4_model._coda_lora_handles = {}
    hy4_model._coda_base_kv_b = {}

    # Static CUDA-graph-safe buffers for anchor, cross-PP P2P handoffs, and LoopCD-Hidden
    if pp_rank == topo.core_first_stage:
        hy4_model._loop_anchor_buf = torch.zeros((max_tokens, hc_hidden), dtype=torch.bfloat16, device=dev)
    if topo.is_core_stage:
        hy4_model._loop_m_prev_buf = torch.zeros((max_tokens, hc_hidden), dtype=torch.bfloat16, device=dev)
        hy4_model._loop_recv_buf = torch.zeros((max_tokens, hc_hidden), dtype=torch.bfloat16, device=dev)
        hy4_model._loop_packed_send_buf = torch.zeros((max_tokens, 2 * hc_hidden), dtype=torch.bfloat16, device=dev)
        hy4_model._loop_packed_recv_buf = torch.zeros((max_tokens, 2 * hc_hidden), dtype=torch.bfloat16, device=dev)
    if pp_rank == topo.core_last_stage:
        hy4_model._loop_m_ref_buf = torch.zeros((max_tokens, hc_hidden), dtype=torch.bfloat16, device=dev)
        hy4_model._loop_cd_omega_buf = torch.zeros((max_tokens + 1,), dtype=torch.float32, device=dev)

    logger.info(
        "HY4 Looped runtime installed on PP%d/%d (TP=%d): core=[%d..%d), passes=%d, local_core=%s, local_coda=%s",
        pp_rank,
        pp_size,
        tp_size,
        loop_cfg.core_start,
        loop_cfg.core_end,
        loop_cfg.num_passes,
        topo.local_core_ids,
        topo.local_coda_ids,
    )


def finalize_hy4_loop_after_base_weights(hy4_model: nn.Module) -> None:
    """Attach LoRA wrappers after base checkpoint + quant finalize, snapshot `kv_b_proj`, and load adapter if set."""
    loop_cfg: Hy4LoopRuntimeConfig | None = getattr(hy4_model, "loop_cfg", None)
    topo: LoopPPTopology | None = getattr(hy4_model, "loop_topo", None)
    if loop_cfg is None or topo is None or loop_cfg.num_passes <= 1:
        return
    if getattr(hy4_model, "_loop_finalized", False):
        return

    dev = torch.device("cuda", torch.cuda.current_device())
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()

    for per_layer in hy4_model.loop_extra_passes:
        for shell in per_layer.values():
            shell.attach_lora_and_moe()

    coda_lora_end = loop_cfg.core_end + loop_cfg.coda_lora_layers
    for lid in topo.local_coda_ids:
        if loop_cfg.core_end <= lid < coda_lora_end and lid not in hy4_model._coda_lora_handles:
            hy4_model._coda_lora_handles[lid] = _install_coda_lora_in_place(
                coda_layer=hy4_model.layers[lid],
                config=hy4_model.config,
                loop_cfg=loop_cfg,
                tp_rank=tp_rank,
                tp_size=tp_size,
                device=dev,
            )

    hy4_model._core_base_kv_b = {
        lid: hy4_model.layers[lid].self_attn.kv_b_proj.weight.detach().cpu().clone()
        for lid in topo.local_core_ids
    }
    for lid in hy4_model._coda_lora_handles:
        hy4_model._coda_base_kv_b[lid] = (
            hy4_model.layers[lid].self_attn.kv_b_proj.weight.detach().cpu().clone()
        )
    for per_layer in hy4_model.loop_extra_passes:
        for shell in per_layer.values():
            shell.sync_base_kv_b_proj()

    hy4_model._loop_finalized = True
    if loop_cfg.ckpt_path:
        reload_hy4_loop_adapters(hy4_model, loop_cfg.ckpt_path)


def set_hy4_loop_cd_omega(hy4_model: nn.Module, omega: float) -> None:
    loop_cfg: Hy4LoopRuntimeConfig | None = getattr(hy4_model, "loop_cfg", None)
    if loop_cfg is not None:
        loop_cfg.loop_cd_omega = float(omega)
        logger.info("Updated HY4 LoopCD-Hidden omega = %.4f", loop_cfg.loop_cd_omega)


def _fold_kv_b_lora_into_mla(
    base_weight_cpu: torch.Tensor,
    target_kv_b_proj: nn.Module,
    target_mla_attn: nn.Module,
    tensors: dict[str, torch.Tensor],
    prefix: str,
    *,
    rank: int,
    alpha: float,
    tp_rank: int,
    tp_size: int,
    p_idx: int,
    rem_idx: int,
    max_slot: int | None,
) -> int:
    ak = f"{prefix}.self_attn.kv_b_proj.lora_a"
    bk = f"{prefix}.self_attn.kv_b_proj.lora_b"
    if ak not in tensors or bk not in tensors:
        with torch.no_grad():
            target_kv_b_proj.weight.copy_(base_weight_cpu.to(target_kv_b_proj.weight.device, target_kv_b_proj.weight.dtype))
        target_mla_attn.process_weights_after_loading(torch.bfloat16)
        return 0

    la = tensors[ak].cpu().float()
    lb = tensors[bk].cpu().float()
    pd = tensors.get(f"{prefix}.self_attn.kv_b_proj.pass_delta")
    rd = tensors.get(f"{prefix}.self_attn.kv_b_proj.rem_delta")
    gate = torch.ones(rank, dtype=torch.float32)
    if pd is not None and rd is not None:
        pi = clamp_slot(p_idx, pd.shape[0], max_slot)
        ri = clamp_slot(rem_idx, rd.shape[0], max_slot)
        gate = 1.0 + pd[pi].cpu().float() + rd[ri].cpu().float()

    scale = (float(alpha) / float(rank)) if (rank > 0 and alpha > 0) else 1.0
    chunk = lb.shape[0] // tp_size
    lb_slice = lb[tp_rank * chunk : (tp_rank + 1) * chunk]
    delta_w = (lb_slice * (gate.unsqueeze(0) * scale)) @ la  # [local_out, 512]
    eff_w = (base_weight_cpu.float() + delta_w).to(target_kv_b_proj.weight.dtype)
    with torch.no_grad():
        target_kv_b_proj.weight.copy_(eff_w.to(target_kv_b_proj.weight.device))
    target_mla_attn.process_weights_after_loading(torch.bfloat16)
    return 1


def _load_lora_dict_from_canonical(
    handles: dict[str, Hy4SlicedLoRALinear] | nn.ModuleDict,
    tensors: dict[str, torch.Tensor],
    prefix: str,
    *,
    p_idx: int,
    rem_idx: int,
    max_slot: int | None,
    use_dunder_keys: bool = False,
) -> int:
    loaded = 0

    def _get_h(logical_name: str) -> Hy4SlicedLoRALinear | None:
        key = logical_name.replace(".", "__") if use_dunder_keys else logical_name
        return handles[key] if key in handles else None

    for name in (
        "self_attn.q_a_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.q_b_proj",
        "self_attn.linear_gate",
        "self_attn.o_proj",
        "mlp.shared_experts.down_proj",
        "mlp.routed_expert_down_proj",
        "mlp.routed_expert_up_proj",
        "mlp.gate",
    ):
        h = _get_h(name)
        if h is None:
            continue
        ak = f"{prefix}.{name}.lora_a"
        bk = f"{prefix}.{name}.lora_b"
        if ak in tensors and bk in tensors:
            h.load_single_folded(
                tensors[ak],
                tensors[bk],
                tensors.get(f"{prefix}.{name}.pass_delta"),
                tensors.get(f"{prefix}.{name}.rem_delta"),
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
            )
            loaded += 1

    hm = _get_h("mlp.shared_experts.gate_up_proj")
    if hm is not None:
        gak = f"{prefix}.mlp.shared_experts.gate_proj.lora_a"
        gbk = f"{prefix}.mlp.shared_experts.gate_proj.lora_b"
        uak = f"{prefix}.mlp.shared_experts.up_proj.lora_a"
        ubk = f"{prefix}.mlp.shared_experts.up_proj.lora_b"
        if gak in tensors and uak in tensors:
            hm.load_merged_2_folded(
                tensors[gak],
                tensors[gbk],
                tensors.get(f"{prefix}.mlp.shared_experts.gate_proj.pass_delta"),
                tensors.get(f"{prefix}.mlp.shared_experts.gate_proj.rem_delta"),
                tensors[uak],
                tensors[ubk],
                tensors.get(f"{prefix}.mlp.shared_experts.up_proj.pass_delta"),
                tensors.get(f"{prefix}.mlp.shared_experts.up_proj.rem_delta"),
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
            )
            loaded += 1
    return loaded


def reload_hy4_loop_adapters(hy4_model: nn.Module, ckpt_path: str) -> dict[str, int]:
    """Hot-swap canonical ``adapter.safetensors`` into all local workspace, mixer, core, & coda modules in-place!"""
    loop_cfg: Hy4LoopRuntimeConfig | None = getattr(hy4_model, "loop_cfg", None)
    topo: LoopPPTopology | None = getattr(hy4_model, "loop_topo", None)
    if loop_cfg is None or topo is None or loop_cfg.num_passes <= 1:
        return {"loaded": 0}

    p = Path(ckpt_path)
    json_p = p.with_suffix(".json")
    if json_p.is_file():
        meta = json.loads(json_p.read_text(encoding="utf-8"))
        raw_lc = meta.get("loop_config") if isinstance(meta.get("loop_config"), dict) else meta
        raw_tmax = raw_lc.get("t_max", raw_lc.get("T_max", meta.get("T_max")))
        if raw_tmax is not None:
            loop_cfg.t_max = int(raw_tmax)

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    T = loop_cfg.num_passes
    max_slot = loop_cfg.max_trained_slot
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    count = 0

    if hy4_model.loop_workspace_entry is not None:
        count += hy4_model.loop_workspace_entry.load_canonical(tensors, T, max_slot)

    for lid in topo.local_core_ids:
        c_step = lid - loop_cfg.core_start
        count += hy4_model.loop_mixers[str(lid)].load_canonical(
            tensors, f"core_steps.{c_step}.mixer", T, max_slot
        )
        for ep_idx in range(T - 1):
            p_idx = ep_idx
            rem_idx = T - 2 - ep_idx
            shell: ExtraPassHy4LayerShell = hy4_model.loop_extra_passes[ep_idx][str(lid)]
            lpfx = f"core_steps.{c_step}.layer"
            count += _load_lora_dict_from_canonical(
                shell.lora_handles,
                tensors,
                lpfx,
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
                use_dunder_keys=True,
            )
            count += _fold_kv_b_lora_into_mla(
                hy4_model._core_base_kv_b[lid],
                shell.kv_b_proj,
                shell.mla_attn,
                tensors,
                lpfx,
                rank=loop_cfg.lora_rank,
                alpha=loop_cfg.lora_alpha,
                tp_rank=tp_rank,
                tp_size=tp_size,
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
            )

    coda_p = max(0, T - 2)
    for lid, ch in hy4_model._coda_lora_handles.items():
        c_idx = lid - loop_cfg.core_end
        cpfx = f"coda.{c_idx}"
        count += _load_lora_dict_from_canonical(
            ch,
            tensors,
            cpfx,
            p_idx=coda_p,
            rem_idx=0,
            max_slot=max_slot,
            use_dunder_keys=False,
        )
        count += _fold_kv_b_lora_into_mla(
            hy4_model._coda_base_kv_b[lid],
            hy4_model.layers[lid].self_attn.kv_b_proj,
            hy4_model.layers[lid].self_attn.mla_attn,
            tensors,
            cpfx,
            rank=loop_cfg.coda_lora_rank,
            alpha=loop_cfg.lora_alpha,
            tp_rank=tp_rank,
            tp_size=tp_size,
            p_idx=coda_p,
            rem_idx=0,
            max_slot=max_slot,
        )

    loop_cfg.ckpt_path = str(p)
    loop_cfg.zero_init = False
    logger.info("Reloaded %d Looped Hy4-Flash adapter tensors/modules from %s", count, p)
    return {"loaded": count}


# ---------------------------------------------------------------------------
# Cross-PP Looped Forward Pass (with Pass-0 FlashEngram.prepare Caching!)
# ---------------------------------------------------------------------------


def forward_hy4_looped(
    hy4_model: nn.Module,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    intermediate_tensors: Any = None,
    inputs_embeds: torch.Tensor | None = None,
    lookback_token_ids: torch.Tensor | None = None,
):
    from vllm.merlin.hy4_loop_kernels import fused_hy4_loopcd_hidden
    from vllm.sequence import IntermediateTensors

    loop_cfg: Hy4LoopRuntimeConfig = hy4_model.loop_cfg
    topo: LoopPPTopology = hy4_model.loop_topo
    T = loop_cfg.num_passes
    pp_rank = topo.pp_rank
    tokens = input_ids.numel()

    # 1. Stage-local Engram hash + Pass-0 `engram.prepare` caching!
    hashes = None
    engram_by_layer: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]] = {}
    if hy4_model.engram_hash is not None:
        early = hy4_model.engram_early
        staged = early is not None and early.reads_staged(input_ids)
        if staged:
            early.note_capture(tokens)
            hashes = early.hashes[:, :tokens]
        else:
            if early is not None and early.covers(tokens):
                hy4_model._allocate_engram_early(input_ids.device)
            hashes = torch.empty(
                (len(hy4_model.engram_rows), tokens, hy4_model.engram_hash.offsets.shape[1]),
                dtype=torch.int32,
                device=input_ids.device,
            )
            hy4_model._prepare_hashes(
                input_ids,
                positions,
                lookback_token_ids,
                hy4_model.layers[hy4_model.start_layer].self_attn.layer_name,
                hashes,
            )
        first_eg = hy4_model.layers[hy4_model.engram_rows[0][0] - 1].engram_layer
        prep_dtype = first_eg.value_proj.weight.dtype
        for slot, (layer_1based, _) in enumerate(hy4_model.engram_rows):
            lid = layer_1based - 1
            eg = hy4_model.layers[lid].engram_layer
            if staged:
                keys, sig = early.load(slot, tokens)
            else:
                keys, sig = eg.prepare(hashes[slot], prep_dtype)
            engram_by_layer[lid] = (hashes[slot], keys, sig)

    def _apply_engram_finish(lid: int, h: torch.Tensor) -> torch.Tensor:
        if lid not in engram_by_layer:
            return h
        hs, ks, sg = engram_by_layer[lid]
        lyr = hy4_model.layers[lid]
        return lyr.engram_layer.finish(lyr.hc_attn_layer.prepare_input(h), hs, ks, sg)

    # 2. Entry + Prelude (PP0) -> Anchor A
    if get_pp_group().is_first_rank:
        hidden = inputs_embeds if inputs_embeds is not None else hy4_model.embed_input_ids(input_ids)
    else:
        if topo.needs_loop_comm and pp_rank > topo.core_first_stage:
            recv_s = hy4_model._loop_recv_buf[:tokens]
            _exec_pp_handoff(recv_s, recv_s, OP_RECV_TENSOR, pp_rank - 1)
            hidden = recv_s
        else:
            hidden = intermediate_tensors["hidden_states"]

    for lid in topo.local_prelude_ids:
        hidden = _apply_engram_finish(lid, hidden)
        hidden, _ = hy4_model.layers[lid](positions, hidden, None)

    if pp_rank == topo.core_first_stage:
        flat_a = hy4_model.layers[topo.core_start].hc_attn_layer.prepare_input(hidden).flatten(1)
        hy4_model._loop_anchor_buf[:tokens].copy_(flat_a)

    # 3. Pass-0 Core (`p = 0`, pure stock base layers)
    for lid in topo.local_core_ids:
        hidden = _apply_engram_finish(lid, hidden)
        hidden, _ = hy4_model.layers[lid](positions, hidden, None)

    if topo.is_core_stage:
        flat_h = hidden.flatten(1) if hidden.ndim == 3 else hidden
        if topo.is_cross_pp_core and pp_rank < topo.core_last_stage:
            _exec_pp_handoff(flat_h, flat_h, OP_SEND_TENSOR, pp_rank + 1)

        if pp_rank == topo.core_last_stage:
            hy4_model._loop_m_prev_buf[:tokens].copy_(flat_h)
            if loop_cfg.loop_cd_ref == "first":
                hy4_model._loop_m_ref_buf[:tokens].copy_(flat_h)

        # 4. Recurrent Extra Passes `p = 1 .. T - 1`
        for p in range(1, T):
            ep_idx = p - 1
            if topo.is_cross_pp_core:
                if pp_rank == topo.core_last_stage:
                    if p >= 2 and loop_cfg.loop_cd_ref == "prev":
                        hy4_model._loop_m_ref_buf[:tokens].copy_(hy4_model._loop_m_prev_buf[:tokens])
                    m_cur = hy4_model._loop_m_prev_buf[:tokens]
                    _exec_pp_handoff(m_cur, m_cur, OP_SEND_TENSOR, topo.core_first_stage)
                elif pp_rank == topo.core_first_stage:
                    m_recv = hy4_model._loop_m_prev_buf[:tokens]
                    _exec_pp_handoff(m_recv, m_recv, OP_RECV_TENSOR, topo.core_last_stage)
            else:
                if p >= 2 and loop_cfg.loop_cd_ref == "prev" and pp_rank == topo.core_last_stage:
                    hy4_model._loop_m_ref_buf[:tokens].copy_(hy4_model._loop_m_prev_buf[:tokens])

            if pp_rank == topo.core_first_stage:
                anc = hy4_model._loop_anchor_buf[:tokens]
                mp = hy4_model._loop_m_prev_buf[:tokens]
                if loop_cfg.ablate or hy4_model.loop_workspace_entry is None:
                    cur = anc
                else:
                    cur = hy4_model.loop_workspace_entry(anc, mp, ep_idx)
            else:
                # Receive packed (cur, m_prev) from previous core stage in 1 P2P transfer!
                pk_r = hy4_model._loop_packed_recv_buf[:tokens]
                _exec_pp_handoff(pk_r, pk_r, OP_RECV_TENSOR, pp_rank - 1)
                cur, mp_slice = pk_r.chunk(2, dim=-1)
                hy4_model._loop_m_prev_buf[:tokens].copy_(mp_slice)

            mp_local = hy4_model._loop_m_prev_buf[:tokens]
            shells = hy4_model.loop_extra_passes[ep_idx]
            for lid in topo.local_core_ids:
                cur_flat = cur.flatten(1) if cur.ndim == 3 else cur
                if not loop_cfg.ablate:
                    cur_flat = hy4_model.loop_mixers[str(lid)](cur_flat, mp_local, ep_idx)
                cur_3d = _apply_engram_finish(lid, cur_flat)
                cur, _ = shells[str(lid)](positions, cur_3d)

            cur_flat = cur.flatten(1) if cur.ndim == 3 else cur
            if topo.is_cross_pp_core and pp_rank < topo.core_last_stage:
                pk_s = hy4_model._loop_packed_send_buf[:tokens]
                pk_s[:, : cur_flat.shape[1]].copy_(cur_flat)
                pk_s[:, cur_flat.shape[1] :].copy_(mp_local)
                _exec_pp_handoff(pk_s, pk_s, OP_SEND_TENSOR, pp_rank + 1)
            elif pp_rank == topo.core_last_stage:
                if T == 2 and loop_cfg.loop_cd_ref == "prev":
                    # At T=2, m_ref is m_0 (already in _loop_m_prev_buf before overwrite!)
                    hy4_model._loop_m_ref_buf[:tokens].copy_(hy4_model._loop_m_prev_buf[:tokens])
                hy4_model._loop_m_prev_buf[:tokens].copy_(cur_flat)

        if pp_rank < topo.core_last_stage:
            # Non-final core stage finished all T passes!
            return IntermediateTensors({"hidden_states": cur_flat})

        # 5. Final core stage (`PP1`): Thinking-span-masked `LoopCD-Hidden` -> Single-Pass Coda `L25..41`!
        hidden = hy4_model._loop_m_prev_buf[:tokens]
        if T >= 2 and not loop_cfg.ablate:
            hidden = fused_hy4_loopcd_hidden(
                hidden,
                hy4_model._loop_m_ref_buf[:tokens],
                hy4_model._loop_cd_omega_buf[:tokens],
                rms_match=loop_cfg.loop_cd_rms_match,
                eps=hy4_model.config.rms_norm_eps,
            )

    # 6. Single-pass Coda `L25..41` (preserves all 5 DFly2 source layers 25,29,33,37,41!)
    for lid in topo.local_coda_ids:
        hidden = _apply_engram_finish(lid, hidden)
        hidden, _ = hy4_model.layers[lid](positions, hidden, None)

    if not get_pp_group().is_last_rank:
        return IntermediateTensors({"hidden_states": hidden.flatten(1)})
    return hy4_model.norm(hy4_model.hc_head(hidden))


# ---------------------------------------------------------------------------
# Calibrated DFly2 Sidecar Post-Load Overlay (`VLLM_LOOPED_DFLY_CKPT`)
# ---------------------------------------------------------------------------


def overlay_dfly_calibrated_weights(dfly_causal_lm: nn.Module) -> int:
    sidecar = os.environ.get(ENV_LOOPED_DFLY_CKPT, "").strip()
    if not sidecar:
        return 0
    p = Path(sidecar)
    if not p.is_file():
        raise FileNotFoundError(f"{ENV_LOOPED_DFLY_CKPT} file not found: {p}")

    params = dict(dfly_causal_lm.named_parameters())
    count = 0
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    with safe_open(str(p), framework="pt", device="cpu") as f, torch.no_grad():
        for name in f.keys():
            tensor = f.get_tensor(name)
            for mapped, value in dfly_causal_lm._weight_mapper.apply([(name, tensor)]):
                if mapped not in params:
                    continue
                param = params[mapped]
                shard = getattr(value, "shard_id", None)
                loader = getattr(param, "weight_loader", default_weight_loader)
                if shard is None:
                    loader(param, value)
                else:
                    loader(param, value, shard)
                count += 1

    # Re-pack kv_b_proj -> W_UK_T / W_UV if deferred attention weights were already initialized
    for layer in dfly_causal_lm.model.dfly_layers:
        mla = layer.self_attn.mla_attn
        if hasattr(mla, "W_UK_T"):
            mla.process_weights_after_loading(torch.bfloat16)

    logger.info("Overlayed %d calibrated DFly2 tensors from %s", count, p)
    return count
