# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Merlin Contributors
"""Topology-aware Looped Transformer runtime for NVIDIA ``Qwen4Exp`` serving."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_pp_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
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
ENV_LOOPED_MTP_CKPT = "VLLM_LOOPED_MTP_CKPT"

THINK_START_TOKEN_ID = 248068
THINK_END_TOKEN_ID = 248069

LOOP_PP_HANDOFF_OP_NAME = "vllm::qwen4_exp_loop_pp_handoff"

OP_SEND_PASS0 = 0
OP_SEND_TENSOR = 1
OP_RECV_TENSOR = 2

_DUMMY_RUN_ACTIVE = False


def set_loop_dummy_run(flag: bool) -> None:
    """Record whether the enclosing ``execute_model`` call is a dummy/profile run."""
    global _DUMMY_RUN_ACTIVE
    _DUMMY_RUN_ACTIVE = bool(flag)


def get_loop_dummy_run() -> bool:
    """Return True when inside a dummy/profile/capture run that skips P2P transfers."""
    return _DUMMY_RUN_ACTIVE


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def get_loop_inner_model(model: nn.Module | None) -> nn.Module | None:
    """Return the inner ``Qwen4ExpModel`` holding loop adapters and static buffers."""
    if model is None:
        return None
    lm = getattr(model, "language_model", None)
    if lm is not None and hasattr(lm, "model"):
        inner = lm.model
    else:
        inner = getattr(model, "model", model)
    if inner is not None and hasattr(inner, "loop_cfg"):
        return inner
    return None


def is_looped_qwen4exp_enabled() -> bool:
    """Return True when Looped Qwen4Exp mode is enabled via environment variables."""
    if os.environ.get(ENV_LOOPED_CKPT, "").strip():
        return True
    if _parse_bool_env(ENV_LOOPED_ZERO_INIT, False):
        return True
    raw_passes = os.environ.get(ENV_LOOPED_PASSES, "").strip()
    return bool(raw_passes and int(raw_passes) > 1)


def is_cross_pp_looping_active(pp_size: int, num_hidden_layers: int = 48) -> bool:
    """Return True when PP>1, looping is enabled, and the core spans >1 PP stage."""
    if int(pp_size) <= 1 or not is_looped_qwen4exp_enabled():
        return False
    cfg = FlashLoopRuntimeConfig.from_env()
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


def model_skips_worker_pp_send(model: nn.Module) -> bool:
    """Return True if ``model`` already handled its PP handoff inside ``forward``."""
    inner = get_loop_inner_model(model)
    return bool(getattr(inner, "loop_skips_worker_pp_send", False))


def model_receives_pass0_static_p2p(model: nn.Module) -> bool:
    """Return True if ``model`` receives Pass-0 via static P2P instead of worker irecv."""
    inner = get_loop_inner_model(model)
    return bool(getattr(inner, "loop_receives_pass0_static_p2p", False))


@dataclasses.dataclass
class FlashLoopRuntimeConfig:
    """Serving-time configuration loaded from sibling ``ckpt.json`` and env overrides."""

    ckpt_path: str | None = None
    zero_init: bool = False
    core_start: int = 16
    core_end: int = 32
    num_passes: int = 3
    mode: str = "gated_workspace"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"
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
    loop_cd_ref: str = "prev"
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
    def from_env(cls) -> FlashLoopRuntimeConfig | None:
        if not is_looped_qwen4exp_enabled():
            return None

        ckpt = os.environ.get(ENV_LOOPED_CKPT, "").strip() or None
        zero_init = _parse_bool_env(ENV_LOOPED_ZERO_INIT, False)
        fields_dict: dict[str, Any] = {"ckpt_path": ckpt, "zero_init": zero_init}

        if ckpt is not None:
            json_path = Path(ckpt).with_suffix(".json")
            if json_path.is_file():
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                raw_lc = meta.get("loop_config") if isinstance(meta.get("loop_config"), dict) else meta
                if isinstance(meta.get("version"), int) and meta["version"] < 2:
                    raw_lc = dict(raw_lc)
                    raw_lc.setdefault("lora_targets", "out_only")
                    raw_lc.setdefault("per_pass_conditioning", False)
                    raw_lc.setdefault("lora_alpha", 0.0)
                    raw_lc.setdefault("fp32_lora_eval", True)
                raw_tmax = raw_lc.get("t_max", raw_lc.get("T_max", meta.get("T_max")))
                if raw_tmax is not None:
                    fields_dict["t_max"] = int(raw_tmax)
                for f in dataclasses.fields(cls):
                    if f.name in raw_lc and raw_lc[f.name] is not None and f.name not in ("ckpt_path", "zero_init"):
                        fields_dict[f.name] = raw_lc[f.name]

        # Env overrides
        if (v := os.environ.get(ENV_LOOPED_PASSES, "").strip()):
            fields_dict["num_passes"] = int(v)
        if (v := os.environ.get(ENV_LOOPED_MODE, "").strip()):
            fields_dict["mode"] = v
        if (v := os.environ.get(ENV_LOOPED_CORE_START, "").strip()):
            fields_dict["core_start"] = int(v)
        if (v := os.environ.get(ENV_LOOPED_CORE_END, "").strip()):
            fields_dict["core_end"] = int(v)
        if (v := os.environ.get(ENV_LOOPED_ABLATE, "").strip()):
            fields_dict["ablate"] = _parse_bool_env(ENV_LOOPED_ABLATE, False)
        if (v := os.environ.get(ENV_LOOP_CD_OMEGA, "").strip()):
            fields_dict["loop_cd_omega"] = float(v)
        if (v := os.environ.get(ENV_LOOP_CD_REF, "").strip()):
            fields_dict["loop_cd_ref"] = v
        if (v := os.environ.get(ENV_LOOP_CD_RMS_MATCH, "").strip()):
            fields_dict["loop_cd_rms_match"] = _parse_bool_env(ENV_LOOP_CD_RMS_MATCH, True)
        if (v := os.environ.get(ENV_LOOP_CD_THINKING, "").strip()):
            fields_dict["loop_cd_thinking"] = _parse_bool_env(ENV_LOOP_CD_THINKING, True)
        if (v := os.environ.get(ENV_LOOPED_FP32_LORA, "").strip()):
            fields_dict["fp32_lora_eval"] = _parse_bool_env(ENV_LOOPED_FP32_LORA, False)

        cfg = cls(**fields_dict)
        if cfg.num_passes > cfg.max_passes:
            cfg.max_passes = cfg.num_passes
        return cfg


# ---------------------------------------------------------------------------
# Topology mapping (Path A single-stage core & Path B Cross-PP multi-stage core)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LoopPPTopology:
    """Pipeline-stage partitioning relative to prelude / core / coda."""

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
        # Stages holding core segments before core_last_stage complete their
        # PP handoff inside _forward_looped (via OP_SEND_PASS0 / OP_SEND_TENSOR).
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
    """Compute Path A (1-stage core) or Path B (Cross-PP core) role for ``pp_rank``."""
    ranges = tuple((int(s), int(e)) for s, e in stage_ranges)
    if len(ranges) != pp_size:
        raise ValueError(f"Expected {pp_size} stage ranges, got {len(ranges)}")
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


def extra_pass_tag(extra_idx: int) -> str:
    """Return alphabetic pass tag (``b``, ``c``, ...) containing zero digits.

    ``vllm.model_executor.models.utils.extract_layer_index`` requires exactly
    one integer in the full layer prefix, so extra-pass prefixes must be
    digit-free.
    """
    idx = int(extra_idx)
    if idx < 0:
        raise ValueError(f"extra_idx must be >= 0, got {extra_idx}")
    chars: list[str] = []
    val = idx + 1  # b, c, d, ... (after 'a' for pass 0)
    while True:
        chars.append(chr(ord("a") + (val % 26)))
        val //= 26
        if val == 0:
            break
    return "loop_pass_" + "".join(reversed(chars))


# ---------------------------------------------------------------------------
# Cross-PP eager handoff custom op (piecewise + breakable cudagraph safe)
# ---------------------------------------------------------------------------

_CUSTOM_PP_TRANSPORT: Callable[..., Any] | None = None
_ACTIVE_SEGMENTED_CG: LoopSegmentedCUDAGraph | None = None


def get_active_loop_segmented_cg() -> LoopSegmentedCUDAGraph | None:
    """Return the active ``LoopSegmentedCUDAGraph`` capture context, if any."""
    return _ACTIVE_SEGMENTED_CG


@contextlib.contextmanager
def _maybe_stream(stream: torch.cuda.Stream | None):
    if stream is not None and stream != torch.cuda.current_stream(stream.device):
        with torch.cuda.stream(stream):
            yield
    else:
        yield


class LoopSegmentedCUDAGraph:
    """Per-pass CUDA-graph runner that breaks capture/replay ONLY at PP handoffs."""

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


def set_custom_pp_transport(fn: Callable[..., Any] | None) -> None:
    """Optional override for unit testing Cross-PP handoff without NCCL."""
    global _CUSTOM_PP_TRANSPORT
    _CUSTOM_PP_TRANSPORT = fn


def qwen4_exp_loop_pp_handoff_impl(
    send_tensor: torch.Tensor,
    recv_buf: torch.Tensor,
    op_kind: int,
    peer_stage: int,
    aux_keys_csv: str,
    aux_tensors: list[torch.Tensor],
) -> None:
    """Execute one synchronous PP handoff (forward or reverse) outside CUDA graphs."""
    if _CUSTOM_PP_TRANSPORT is not None:
        _CUSTOM_PP_TRANSPORT(send_tensor, recv_buf, op_kind, peer_stage, aux_keys_csv, aux_tensors)
        return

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
        aux_keys = [k for k in aux_keys_csv.split(",") if k]
        tensor_dict: dict[str, torch.Tensor] = {
            "hidden_states": send_tensor if send_tensor.is_contiguous() else send_tensor.contiguous()
        }
        for k, t in zip(aux_keys, aux_tensors):
            tensor_dict[k] = t if t.is_contiguous() else t.contiguous()
        pp.send_tensor_dict(
            tensor_dict,
            dst=int(peer_stage),
            all_gather_group=get_tp_group(),
        )
    elif op_kind == OP_SEND_TENSOR:
        buf = send_tensor if send_tensor.is_contiguous() else send_tensor.contiguous()
        handle = torch.distributed.isend(
            buf,
            dst=pp.ranks[int(peer_stage)],
            group=pp.device_group,
        )
        handle.wait()
    elif op_kind == OP_RECV_TENSOR:
        handle = torch.distributed.irecv(
            recv_buf,
            src=pp.ranks[int(peer_stage)],
            group=pp.device_group,
        )
        handle.wait()
    else:
        raise ValueError(f"Unknown Cross-PP op_kind={op_kind}")


@eager_break_during_capture
def qwen4_exp_loop_pp_handoff(
    send_tensor: torch.Tensor,
    recv_buf: torch.Tensor,
    op_kind: int,
    peer_stage: int,
    aux_keys_csv: str,
    aux_tensors: list[torch.Tensor],
) -> None:
    seg = _ACTIVE_SEGMENTED_CG
    if seg is not None and seg.is_capturing and torch.cuda.is_current_stream_capturing():
        seg.record_handoff(
            qwen4_exp_loop_pp_handoff_impl,
            send_tensor,
            recv_buf,
            op_kind,
            peer_stage,
            aux_keys_csv,
            aux_tensors,
        )
        return
    qwen4_exp_loop_pp_handoff_impl(
        send_tensor, recv_buf, op_kind, peer_stage, aux_keys_csv, aux_tensors
    )


def qwen4_exp_loop_pp_handoff_fake(
    send_tensor: torch.Tensor,
    recv_buf: torch.Tensor,
    op_kind: int,
    peer_stage: int,
    aux_keys_csv: str,
    aux_tensors: list[torch.Tensor],
) -> None:
    del send_tensor, recv_buf, op_kind, peer_stage, aux_keys_csv, aux_tensors


direct_register_custom_op(
    op_name="qwen4_exp_loop_pp_handoff",
    op_func=qwen4_exp_loop_pp_handoff,
    mutates_args=["recv_buf"],
    fake_impl=qwen4_exp_loop_pp_handoff_fake,
)
vllm_lib.impl("qwen4_exp_loop_pp_handoff", qwen4_exp_loop_pp_handoff, dispatch_key="CPU")


# ---------------------------------------------------------------------------
# Mathematical helpers & adapter modules matching canonical 69.20M schema
# ---------------------------------------------------------------------------


def clamp_slot(idx: int, n_slots: int, max_slot: int | None = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    d = xf.shape[-1] // hc_count
    grouped = xf.reshape(*xf.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps)
    return rms.expand_as(grouped).reshape(xf.shape)


def rms_match_global(
    src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    sf = src.float()
    rf = ref.float()
    rms_s = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
    rms_r = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + eps)
    return (sf * (rms_r / rms_s)).to(ref.dtype)


def apply_loopcd_hidden(
    m_final: torch.Tensor,
    m_ref: torch.Tensor,
    omega: float,
    *,
    rms_match: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    if omega == 0.0:
        return m_final
    raw = m_final.float() + float(omega) * (m_final.float() - m_ref.float())
    if rms_match:
        return rms_match_global(raw, m_final, eps=eps)
    return raw.to(m_final.dtype)


def apply_loopcd_hidden_masked(
    m_final: torch.Tensor,
    m_ref: torch.Tensor,
    omega_per_token: torch.Tensor,
    *,
    rms_match: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply ``LoopCD-Hidden`` per token; rows with ``omega == 0`` are bit-identical."""
    omega_col = omega_per_token.to(device=m_final.device, dtype=torch.float32).reshape(
        m_final.shape[0], 1
    )
    mf = m_final.float()
    mr = m_ref.float()
    raw = mf + omega_col * (mf - mr)
    out = (
        rms_match_global(raw, m_final, eps=eps)
        if rms_match
        else raw.to(m_final.dtype)
    )
    return torch.where(omega_col != 0.0, out, m_final)


def compute_prompt_in_think(
    token_ids: Sequence[int],
    think_start_id: int = THINK_START_TOKEN_ID,
    think_end_id: int = THINK_END_TOKEN_ID,
) -> bool:
    """Return True if ``token_ids`` leaves the sequence inside an unclosed ``<think>`` span."""
    for tid in reversed(token_ids):
        t = int(tid)
        if t == think_start_id:
            return True
        if t == think_end_id:
            return False
    return False


class LoopThinkingSpanTracker:
    """Per-request ``<think>`` span tracker without host synchronization on decode."""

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
        # Index max_num_reqs acts as a sink slot for masked/invalid entries.
        self.req_in_think = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.bool, device=device
        )

    def on_add_request(self, req_idx: int, prefill_token_ids: Sequence[int]) -> None:
        self.req_in_think[int(req_idx)] = compute_prompt_in_think(
            prefill_token_ids,
            think_start_id=self.think_start_id,
            think_end_id=self.think_end_id,
        )

    def on_remove_request(self, req_idx: int) -> None:
        self.req_in_think[int(req_idx)] = False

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
        width = sampled_tokens.shape[1]
        for j in range(width):
            step_active = valid_req & (num_sampled > j)
            tok = sampled_tokens[:, j]
            state = torch.where(
                step_active & (tok == self.think_start_id),
                True,
                torch.where(step_active & (tok == self.think_end_id), False, state),
            )
        self.req_in_think[safe_req] = torch.where(valid_req, state, False)
        self.req_in_think[self.max_num_reqs] = False

    def fill_omega_buffer(
        self,
        out_buf: torch.Tensor,
        omega: float,
        thinking_only: bool,
        input_batch: Any,
        decode_query_len: int,
    ) -> None:
        n_pad = int(input_batch.num_tokens_after_padding)
        n_real = int(input_batch.num_tokens)
        assert out_buf.shape[0] > n_pad, (
            f"out_buf length {out_buf.shape[0]} must exceed n_pad={n_pad} for trash slot"
        )
        out_buf[:n_pad].zero_()
        omega_f = float(omega)
        if omega_f == 0.0 or n_real == 0:
            return
        if not thinking_only:
            out_buf[:n_real].fill_(omega_f)
            return

        is_decode_np = ~input_batch.is_prefilling_np
        if not bool(is_decode_np.any()):
            return

        num_reqs = int(input_batch.num_reqs)
        dev = out_buf.device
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
            vals = torch.where(in_bounds & state, omega_f, 0.0).to(out_buf.dtype)
            out_buf[safe_pos] = vals


class GroupedStandardRMSNorm(nn.Module):
    """Per-stream 1-centered RMSNorm matching ``looped_qwen38fn.GroupedStandardRMSNorm``."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xf = x.float().reshape(*orig_shape[:-1], self.dims // self.group_size, self.group_size)
        normed = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return normed.reshape(orig_shape) * self.weight.float()


class HCPreFoldedWorkspaceEntry(nn.Module):
    """Inference ``HCWorkspaceEntry`` with pre-folded pass gates per extra pass."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        max_extra_passes: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_hidden = hc_hidden
        self.norm_s = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        eff_rank = min(rank, hc_hidden)
        self.entry_a = nn.Parameter(torch.zeros(eff_rank, hc_hidden * 2, dtype=torch.float32))
        self.entry_b = nn.Parameter(torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.g_state_base = nn.Parameter(torch.zeros(hc_hidden, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(hc_hidden, dtype=torch.float32))
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
            self.g_state_rem = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
            self.g_mix_pass = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
            self.g_mix_rem = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
        self._pristine_zero = True
        self._folded: dict[tuple[int, int, int | None], tuple[torch.Tensor, torch.Tensor]] = {}

    def reset_zero(self) -> None:
        with torch.no_grad():
            self.norm_s.weight.fill_(1.0)
            self.norm_a.weight.fill_(1.0)
            self.entry_a.zero_()
            self.entry_b.zero_()
            self.g_state_base.zero_()
            self.g_mix_base.zero_()
            if self.has_pass_gates:
                self.g_state_pass.zero_()
                self.g_state_rem.zero_()
                self.g_mix_pass.zero_()
                self.g_mix_rem.zero_()
        self._pristine_zero = True
        self.refresh_folded()

    def mark_loaded(self) -> None:
        self._pristine_zero = False

    def _compute_folded(
        self, p_idx: int, rem_idx: int, max_slot: int | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates:
            n_slots = self.g_state_pass.shape[0]
            pi = clamp_slot(p_idx, n_slots, max_slot)
            ri = clamp_slot(rem_idx, n_slots, max_slot)
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]
        return (torch.tanh(gs.float()).contiguous(), gm.float().contiguous())

    def refresh_folded(self) -> None:
        with torch.no_grad():
            for (p_idx, rem_idx, max_slot), (buf0, buf1) in self._folded.items():
                new0, new1 = self._compute_folded(p_idx, rem_idx, max_slot)
                buf0.copy_(new0.to(device=buf0.device, dtype=buf0.dtype))
                buf1.copy_(new1.to(device=buf1.device, dtype=buf1.dtype))

    def pre_fold(
        self, p_idx: int, rem_idx: int, max_slot: int | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(p_idx), int(rem_idx), max_slot)
        cached = self._folded.get(key)
        if cached is not None:
            return cached
        pair = self._compute_folded(p_idx, rem_idx, max_slot)
        self._folded[key] = pair
        return pair

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_idx: int,
        rem_idx: int,
        max_slot: int | None = None,
    ) -> torch.Tensor:
        if self._pristine_zero:
            return anchor
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_count, eps=self.norm_a.eps)
        cat = torch.cat([ns, na], dim=-1)
        delta = F.linear(F.linear(cat, self.entry_a), self.entry_b)
        tanh_gs, gm = self.pre_fold(p_idx, rem_idx, max_slot)
        out = af + tanh_gs * (s_hat - af) + gm * delta
        return out.to(anchor.dtype)


class HCPreFoldedCrossPassMixer(nn.Module):
    """Inference ``HCCrossPassMixer`` with pre-folded ``(gamma, 1 + delta_kappa)``."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        max_extra_passes: int = 0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        self.norm = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        eff_rank = min(rank, hc_hidden)
        self.mix_a = nn.Parameter(torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.mix_b = nn.Parameter(torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.zeros(hc_hidden, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(hc_hidden, dtype=torch.float32))
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.gamma_pass = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
            self.gamma_rem = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
            self.dkappa_pass = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
            self.dkappa_rem = nn.Parameter(torch.zeros(max_extra_passes, hc_hidden, dtype=torch.float32))
        self._pristine_zero = True
        self._folded: dict[tuple[int, int, int | None], tuple[torch.Tensor, torch.Tensor]] = {}

    def reset_zero(self) -> None:
        with torch.no_grad():
            self.norm.weight.fill_(1.0)
            self.mix_a.zero_()
            self.mix_b.zero_()
            self.gamma.zero_()
            self.delta_kappa.zero_()
            if self.has_pass_gates:
                self.gamma_pass.zero_()
                self.gamma_rem.zero_()
                self.dkappa_pass.zero_()
                self.dkappa_rem.zero_()
        self._pristine_zero = True
        self.refresh_folded()

    def mark_loaded(self) -> None:
        self._pristine_zero = False

    def _compute_folded(
        self, p_idx: int, rem_idx: int, max_slot: int | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates:
            n_slots = self.gamma_pass.shape[0]
            pi = clamp_slot(p_idx, n_slots, max_slot)
            ri = clamp_slot(rem_idx, n_slots, max_slot)
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        return (g.float().contiguous(), (1.0 + dk.float()).contiguous())

    def refresh_folded(self) -> None:
        with torch.no_grad():
            for (p_idx, rem_idx, max_slot), (buf0, buf1) in self._folded.items():
                new0, new1 = self._compute_folded(p_idx, rem_idx, max_slot)
                buf0.copy_(new0.to(device=buf0.device, dtype=buf0.dtype))
                buf1.copy_(new1.to(device=buf1.device, dtype=buf1.dtype))

    def pre_fold(
        self, p_idx: int, rem_idx: int, max_slot: int | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(p_idx), int(rem_idx), max_slot)
        cached = self._folded.get(key)
        if cached is not None:
            return cached
        pair = self._compute_folded(p_idx, rem_idx, max_slot)
        self._folded[key] = pair
        return pair

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_idx: int,
        rem_idx: int,
        max_slot: int | None = None,
    ) -> torch.Tensor:
        if self._pristine_zero:
            return x
        u = self.norm(m_prev.float())
        delta = F.linear(F.linear(u, self.mix_a), self.mix_b)
        g, one_plus_dk = self.pre_fold(p_idx, rem_idx, max_slot)
        out = x.float() * one_plus_dk + g * delta
        return out.to(x.dtype)


# ---------------------------------------------------------------------------
# TP-aware LoRA storage & sliced wrapper
# ---------------------------------------------------------------------------


class LoRAParamStore(nn.Module):
    """Canonical full (unsharded) LoRA parameter container for one logical projection."""

    def __init__(
        self,
        in_dims: int,
        out_dims: int,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
    ) -> None:
        super().__init__()
        eff_rank = min(rank, in_dims, out_dims) if rank > 0 else 0
        self.in_dims = int(in_dims)
        self.out_dims = int(out_dims)
        self.rank = eff_rank
        self.scale = (
            (float(alpha) / float(eff_rank))
            if (eff_rank > 0 and alpha > 0.0)
            else (1.0 if eff_rank > 0 else 0.0)
        )
        self.lora_a = nn.Parameter(torch.zeros(eff_rank, in_dims, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(out_dims, eff_rank, dtype=torch.float32))
        self.has_pass_gates = bool(max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
            self.rem_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32))
        self._zero = True

    def reset_zero(self) -> None:
        with torch.no_grad():
            self.lora_a.zero_()
            self.lora_b.zero_()
            if self.has_pass_gates:
                self.pass_delta.zero_()
                self.rem_delta.zero_()
        self._zero = True

    def mark_loaded(self) -> None:
        self._zero = False

    def gate_vector(
        self, p_idx: int | None, rem_idx: int | None, max_slot: int | None
    ) -> torch.Tensor | None:
        if not self.has_pass_gates or p_idx is None or rem_idx is None:
            return None
        n_slots = self.pass_delta.shape[0]
        pi = clamp_slot(p_idx, n_slots, max_slot)
        ri = clamp_slot(rem_idx, n_slots, max_slot)
        return (1.0 + self.pass_delta[pi] + self.rem_delta[ri]).float()


@dataclasses.dataclass(frozen=True)
class LoRASliceSpec:
    """Maps one canonical LoRA store onto a local output slice (or full row-sharded input)."""

    store: LoRAParamStore
    out_offset: int
    full_out_slices: tuple[tuple[int, int], ...]  # pairs (global_row_start, global_row_end) concatenated locally


def make_col_slice_spec(
    store: LoRAParamStore, out_offset: int, tp_rank: int, tp_size: int
) -> LoRASliceSpec:
    local_out = store.out_dims // tp_size
    start = tp_rank * local_out
    return LoRASliceSpec(
        store=store,
        out_offset=out_offset,
        full_out_slices=((start, start + local_out),),
    )


def make_kv_replicated_slice_spec(
    store: LoRAParamStore,
    out_offset: int,
    tp_rank: int,
    tp_size: int,
    total_kv_heads: int,
    head_dim: int,
) -> LoRASliceSpec:
    if total_kv_heads >= tp_size:
        return make_col_slice_spec(store, out_offset, tp_rank, tp_size)
    replicas = tp_size // total_kv_heads
    kv_rank = tp_rank // replicas
    local_out = store.out_dims // total_kv_heads
    start = kv_rank * local_out
    return LoRASliceSpec(
        store=store,
        out_offset=out_offset,
        full_out_slices=((start, start + local_out),),
    )


def make_replicated_slice_spec(store: LoRAParamStore, out_offset: int = 0) -> LoRASliceSpec:
    return LoRASliceSpec(
        store=store,
        out_offset=out_offset,
        full_out_slices=((0, store.out_dims),),
    )


class SlicedLoRALinear(nn.Module):
    """Wraps a vLLM linear module with one or more TP-sliced pre-folded LoRA stores.

    Supports:
    - Replicated linears (``GateLinear``, ``ReplicatedLinear``)
    - ``RowParallelLinear`` with optional ``reduce_results=True|False`` and
      input-sharded ``A`` (including unsharded ``disable_tp=True`` shared experts)
    - Merged ``ColumnParallelLinear`` (``in_proj_qkvz``, ``in_proj_ba``,
      ``gate_up_proj``, ``qkv_proj``)
    - ``Qwen4ExpQSAQKVIndexerLinear`` (adds LoRA only to leading QKV portion,
      leaving trailing ``index_qk_proj`` slice completely untouched)
    """

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[LoRASliceSpec],
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        mode: str = "col",  # "col" | "row" | "replicated"
        p_idx: int | None = None,
        rem_idx: int | None = None,
        max_slot: int | None = None,
        fp32_eval: bool = False,
        lora_active_width: int | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        # Store base in a plain dict/attribute? Using nn.Module child keeps weight
        # hierarchy visible while tie_extra_pass_layer shares the base object cleanly.
        self.base = base
        self.slices = tuple(slices)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.mode = mode
        self.p_idx = p_idx
        self.rem_idx = rem_idx
        self.max_slot = max_slot
        self.fp32_eval = bool(fp32_eval)
        self.lora_active_width = lora_active_width
        self.compute_dtype = compute_dtype
        self._ablate = False

        # Pre-folded dense/sliced weights materialized in bfloat16/float32
        self._folded_weights: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        self._dirty = True
        self.pre_fold()

    def __getattr__(self, name: str) -> Any:
        if name in ("quant_method", "_already_called_process_weights_after_loading"):
            raise AttributeError(name)
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def mark_dirty(self) -> None:
        self._dirty = True

    def set_ablate(self, ablate: bool) -> None:
        self._ablate = bool(ablate)

    def pre_fold(self) -> None:
        new_entries: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for spec in self.slices:
                store = spec.store
                if store.rank <= 0 or store._zero:
                    continue
                target_dt = (
                    torch.float32
                    if self.fp32_eval
                    else (self.compute_dtype or store.lora_a.dtype)
                )
                a = store.lora_a.float()
                if self.mode == "row" and self.tp_size > 1:
                    base_in_per_part = getattr(self.base, "input_size_per_partition", store.in_dims)
                    if base_in_per_part < store.in_dims:
                        start = self.tp_rank * base_in_per_part
                        a = a[:, start : start + base_in_per_part]
                b_parts = [store.lora_b.float()[rs:re, :] for rs, re in spec.full_out_slices]
                b = torch.cat(b_parts, dim=0) if len(b_parts) > 1 else b_parts[0]
                gate = store.gate_vector(self.p_idx, self.rem_idx, self.max_slot)
                if gate is not None:
                    b = b * gate.unsqueeze(0)
                b = b * store.scale
                new_entries.append((
                    spec.out_offset,
                    a.to(device=store.lora_a.device, dtype=target_dt).contiguous(),
                    b.to(device=store.lora_b.device, dtype=target_dt).contiguous(),
                ))
            can_copy_inplace = len(self._folded_weights) == len(new_entries) and all(
                old_off == new_off
                and old_a.shape == new_a.shape
                and old_b.shape == new_b.shape
                and old_a.device == new_a.device
                and old_b.device == new_b.device
                and old_a.dtype == new_a.dtype
                and old_b.dtype == new_b.dtype
                for (old_off, old_a, old_b), (new_off, new_a, new_b) in zip(
                    self._folded_weights, new_entries
                )
            )
            if can_copy_inplace:
                for (_, old_a, old_b), (_, new_a, new_b) in zip(
                    self._folded_weights, new_entries
                ):
                    old_a.copy_(new_a)
                    old_b.copy_(new_b)
            else:
                self._folded_weights = new_entries
        self._dirty = False

    def _compute_slice_delta(
        self, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        target_dt = torch.float32 if self.fp32_eval else x.dtype
        if a.device != x.device or a.dtype != target_dt:
            a = a.to(device=x.device, dtype=target_dt)
        if b.device != x.device or b.dtype != target_dt:
            b = b.to(device=x.device, dtype=target_dt)
        inp = x.float() if (self.fp32_eval and x.dtype != torch.float32) else x
        return F.linear(F.linear(inp, a), b)

    def _all_zero(self) -> bool:
        return self._ablate or all(s.store._zero or s.store.rank <= 0 for s in self.slices)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        base_out = self.base(x)
        if self._all_zero():
            return base_out
        if self._dirty:
            self.pre_fold()
        if not self._folded_weights:
            return base_out

        if isinstance(base_out, tuple):
            y, bias = base_out
            has_tuple = True
        else:
            y = base_out
            bias = None
            has_tuple = False

        if self.mode == "row":
            _, a, b = self._folded_weights[0]
            delta = self._compute_slice_delta(x, a, b).to(y.dtype)
            if (
                self.tp_size > 1
                and getattr(self.base, "reduce_results", True)
                and getattr(self.base, "input_size_per_partition", self.slices[0].store.in_dims)
                < self.slices[0].store.in_dims
            ):
                delta = tensor_model_parallel_all_reduce(delta)
            y_out = y + delta
        elif len(self._folded_weights) == 1 and self.lora_active_width is None and self._folded_weights[0][0] == 0:
            _, a, b = self._folded_weights[0]
            delta = self._compute_slice_delta(x, a, b).to(y.dtype)
            if delta.shape[-1] == y.shape[-1]:
                y_out = y + delta
            else:
                tail = y[..., delta.shape[-1] :]
                y_out = torch.cat([y[..., : delta.shape[-1]] + delta, tail], dim=-1)
        else:
            # Merged projections (qkv_proj, in_proj_qkvz, in_proj_ba, gate_up_proj):
            # assemble contiguous active delta and add once.
            active_w = self.lora_active_width if self.lora_active_width is not None else y.shape[-1]
            deltas = [
                (off, self._compute_slice_delta(x, a, b).to(y.dtype))
                for off, a, b in self._folded_weights
            ]
            # Verify contiguous non-overlapping coverage when assembling
            deltas.sort(key=lambda item: item[0])
            chunks: list[torch.Tensor] = []
            cursor = 0
            for off, d in deltas:
                if off > cursor:
                    chunks.append(x.new_zeros(*x.shape[:-1], off - cursor, dtype=y.dtype))
                chunks.append(d)
                cursor = off + d.shape[-1]
            if cursor < active_w:
                chunks.append(x.new_zeros(*x.shape[:-1], active_w - cursor, dtype=y.dtype))
            active_delta = torch.cat(chunks, dim=-1) if len(chunks) > 1 else chunks[0]
            if active_w < y.shape[-1]:
                y_out = torch.cat([y[..., :active_w] + active_delta, y[..., active_w:]], dim=-1)
            else:
                y_out = y + active_delta

        return (y_out, bias) if has_tuple else y_out


# ---------------------------------------------------------------------------
# Weight tying + LoRA wrapping + checkpoint load/zero for Merlin Qwen4ExpModel
# ---------------------------------------------------------------------------


def _all_param_ids(module: nn.Module) -> set[int]:
    return {id(p) for p in module.parameters()}


def tie_extra_pass_layer(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Tie all frozen weights from ``src_layer`` into ``dst_layer`` while preserving separate state/runner shells.

    Call BEFORE wrapping ``dst_layer`` projections in ``SlicedLoRALinear`` and
    BEFORE ``load_weights``.
    """
    dst_layer.attn_hyper_connection = src_layer.attn_hyper_connection
    dst_layer.mlp_hyper_connection = src_layer.mlp_hyper_connection
    dst_layer.ple = src_layer.ple

    if getattr(src_layer, "linear_attn", None) is not None:
        sa = src_layer.linear_attn
        da = dst_layer.linear_attn
        da.in_proj_qkvz = sa.in_proj_qkvz
        da.in_proj_ba = sa.in_proj_ba
        da.conv1d = sa.conv1d
        da.out_proj = sa.out_proj
        da.norm = sa.norm
        da.dt_bias = sa.dt_bias
        da.A_log = sa.A_log
    elif getattr(src_layer, "self_attn", None) is not None:
        sa = src_layer.self_attn
        da = dst_layer.self_attn
        da.qkv_proj = sa.qkv_proj
        da.o_proj = sa.o_proj
        da.q_norm = sa.q_norm
        da.k_norm = sa.k_norm
        da.rotary_emb = sa.rotary_emb
        if hasattr(sa, "indexer") and hasattr(da, "indexer"):
            da.indexer.q_layernorm = sa.indexer.q_layernorm
            da.indexer.k_layernorm = sa.indexer.k_layernorm
            if hasattr(sa.indexer, "index_qk_proj") and hasattr(da.indexer, "index_qk_proj"):
                da.indexer.index_qk_proj = sa.indexer.index_qk_proj

    # MLP: SparseMoE vs Dense Qwen3NextMLP
    sm = src_layer.mlp
    dm = dst_layer.mlp
    if hasattr(sm, "experts") and hasattr(dm, "experts"):
        dm.gate = sm.gate
        dm.shared_expert_gate = sm.shared_expert_gate
        dm.shared_expert = sm.shared_expert
        dm.experts.routed_experts = sm.experts.routed_experts
        dm.experts.gate = sm.gate
        dm.experts.shared_expert_gate = sm.shared_expert_gate
        if (
            getattr(dm.experts, "_shared_experts", None) is not None
            and sm.shared_expert is not None
        ):
            dm.experts._shared_experts._layer = sm.shared_expert
        # Note: keep dm.experts as its own MoERunner instance so shared_experts
        # runner wrapper holds its own LoRA-wrapped shared_expert reference later.
    else:
        dm.gate_up_proj = sm.gate_up_proj
        dm.down_proj = sm.down_proj

    src_ids = _all_param_ids(src_layer)
    for name, p in dst_layer.named_parameters():
        if id(p) not in src_ids:
            raise AssertionError(
                f"Extra-pass parameter {name!r} was not tied by identity to pass-0 layer!"
            )


def _get_or_create_store(
    stores: dict[str, LoRAParamStore],
    key: str,
    in_dims: int,
    out_dims: int,
    rank: int,
    alpha: float,
    max_extra: int,
) -> LoRAParamStore:
    if key not in stores:
        stores[key] = LoRAParamStore(
            in_dims=in_dims,
            out_dims=out_dims,
            rank=rank,
            alpha=alpha,
            max_extra_passes=max_extra,
        )
    return stores[key]


def build_and_wrap_layer_loras(
    *,
    target_layer: nn.Module,
    key_prefix: str,  # "core_steps.{j}.layer" or "coda.{j}"
    stores: dict[str, LoRAParamStore],
    model_config: Any,
    loop_cfg: FlashLoopRuntimeConfig,
    is_core: bool,
    p_idx: int | None,
    rem_idx: int | None,
    tp_rank: int,
    tp_size: int,
    compute_dtype: torch.dtype | None = None,
) -> list[SlicedLoRALinear]:
    """Wrap one Merlin ``Qwen4ExpDecoderLayer`` using canonical keys in ``stores``."""
    rank = loop_cfg.lora_rank if is_core else loop_cfg.coda_lora_rank
    alpha = loop_cfg.lora_alpha
    targets = loop_cfg.lora_targets
    max_extra = loop_cfg.max_extra_passes if is_core else 0
    max_slot = loop_cfg.max_trained_slot
    fp32 = loop_cfg.fp32_lora_eval
    h = int(model_config.hidden_size)
    wrappers: list[SlicedLoRALinear] = []

    if rank <= 0:
        return wrappers

    if getattr(target_layer, "linear_attn", None) is not None:
        la = target_layer.linear_attn
        if targets == "routing_and_out":
            kd = int(la.key_dim)
            vd = int(la.value_dim)
            conv_dim = 2 * kd + vd
            s_qkv = _get_or_create_store(stores, f"{key_prefix}.linear_attn.in_proj_qkv", h, conv_dim, rank, alpha, max_extra)
            s_z = _get_or_create_store(stores, f"{key_prefix}.linear_attn.in_proj_z", h, vd, rank, alpha, max_extra)
            # Merlin QwenGatedDeltaNetAttention uses gqa_interleaved_layout=False:
            # per rank = [q_local (kd//tp), k_local (kd//tp), v_local (vd//tp), z_local (vd//tp)].
            q_loc = kd // tp_size
            k_loc = kd // tp_size
            v_loc = vd // tp_size
            z_loc = vd // tp_size
            q_g_start = tp_rank * q_loc
            k_g_start = kd + tp_rank * k_loc
            v_g_start = 2 * kd + tp_rank * v_loc
            qkv_spec = LoRASliceSpec(
                store=s_qkv,
                out_offset=0,
                full_out_slices=(
                    (q_g_start, q_g_start + q_loc),
                    (k_g_start, k_g_start + k_loc),
                    (v_g_start, v_g_start + v_loc),
                ),
            )
            z_spec = make_col_slice_spec(s_z, out_offset=q_loc + k_loc + v_loc, tp_rank=tp_rank, tp_size=tp_size)
            w_qkvz = SlicedLoRALinear(
                la.in_proj_qkvz,
                (qkv_spec, z_spec),
                tp_rank=tp_rank,
                tp_size=tp_size,
                mode="col",
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
                fp32_eval=fp32,
                compute_dtype=compute_dtype,
            )
            la.in_proj_qkvz = w_qkvz
            wrappers.append(w_qkvz)

            nv = int(la.num_v_heads)
            nv_loc = nv // tp_size
            s_b = _get_or_create_store(stores, f"{key_prefix}.linear_attn.in_proj_b", h, nv, rank, alpha, max_extra)
            s_a = _get_or_create_store(stores, f"{key_prefix}.linear_attn.in_proj_a", h, nv, rank, alpha, max_extra)
            b_spec = make_col_slice_spec(s_b, out_offset=0, tp_rank=tp_rank, tp_size=tp_size)
            a_spec = make_col_slice_spec(s_a, out_offset=nv_loc, tp_rank=tp_rank, tp_size=tp_size)
            w_ba = SlicedLoRALinear(
                la.in_proj_ba,
                (b_spec, a_spec),
                tp_rank=tp_rank,
                tp_size=tp_size,
                mode="col",
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
                fp32_eval=fp32,
                compute_dtype=compute_dtype,
            )
            la.in_proj_ba = w_ba
            if hasattr(la, "use_ba_splitk"):
                la.use_ba_splitk = False
            wrappers.append(w_ba)

        vd_full = int(la.value_dim)
        s_out = _get_or_create_store(stores, f"{key_prefix}.linear_attn.out_proj", vd_full, h, rank, alpha, max_extra)
        w_out = SlicedLoRALinear(
            la.out_proj,
            (make_replicated_slice_spec(s_out),),
            tp_rank=tp_rank,
            tp_size=tp_size,
            mode="row",
            p_idx=p_idx,
            rem_idx=rem_idx,
            max_slot=max_slot,
            fp32_eval=fp32,
            compute_dtype=compute_dtype,
        )
        la.out_proj = w_out
        wrappers.append(w_out)

    elif getattr(target_layer, "self_attn", None) is not None:
        sa = target_layer.self_attn
        total_q_heads = int(getattr(sa, "total_num_heads", model_config.num_attention_heads))
        total_kv_heads = int(getattr(sa, "total_num_kv_heads", model_config.num_key_value_heads))
        hd = int(sa.head_dim)
        q_full = total_q_heads * hd * 2
        kv_full = total_kv_heads * hd

        if targets == "routing_and_out":
            s_q = _get_or_create_store(stores, f"{key_prefix}.self_attn.q_proj", h, q_full, rank, alpha, max_extra)
            s_k = _get_or_create_store(stores, f"{key_prefix}.self_attn.k_proj", h, kv_full, rank, alpha, max_extra)
            s_v = _get_or_create_store(stores, f"{key_prefix}.self_attn.v_proj", h, kv_full, rank, alpha, max_extra)
            q_loc = q_full // tp_size
            kv_loc = kv_full // min(tp_size, total_kv_heads)
            # Determine actual QKV output width (without fused indexer_qk_proj if fused)
            qkv_local_width = q_loc + 2 * kv_loc
            q_spec = make_col_slice_spec(s_q, out_offset=0, tp_rank=tp_rank, tp_size=tp_size)
            k_spec = make_kv_replicated_slice_spec(s_k, out_offset=q_loc, tp_rank=tp_rank, tp_size=tp_size, total_kv_heads=total_kv_heads, head_dim=hd)
            v_spec = make_kv_replicated_slice_spec(s_v, out_offset=q_loc + kv_loc, tp_rank=tp_rank, tp_size=tp_size, total_kv_heads=total_kv_heads, head_dim=hd)
            w_qkv = SlicedLoRALinear(
                sa.qkv_proj,
                (q_spec, k_spec, v_spec),
                tp_rank=tp_rank,
                tp_size=tp_size,
                mode="col",
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
                fp32_eval=fp32,
                lora_active_width=qkv_local_width,
                compute_dtype=compute_dtype,
            )
            sa.qkv_proj = w_qkv
            wrappers.append(w_qkv)

        s_o = _get_or_create_store(stores, f"{key_prefix}.self_attn.o_proj", total_q_heads * hd, h, rank, alpha, max_extra)
        w_o = SlicedLoRALinear(
            sa.o_proj,
            (make_replicated_slice_spec(s_o),),
            tp_rank=tp_rank,
            tp_size=tp_size,
            mode="row",
            p_idx=p_idx,
            rem_idx=rem_idx,
            max_slot=max_slot,
            fp32_eval=fp32,
            compute_dtype=compute_dtype,
        )
        sa.o_proj = w_o
        wrappers.append(w_o)

    # Shared expert & MoE router LoRAs
    mlp = target_layer.mlp
    se = getattr(mlp, "shared_expert", None)
    se_inter = int(getattr(model_config, "shared_expert_intermediate_size", 0))
    if se is not None and se_inter > 0:
        # Clone wrapper shell on extra pass so pass-0 shared_expert stays untouched.
        if is_core:
            new_se = object.__new__(type(se))
            nn.Module.__init__(new_se)
            for attr, val in se.__dict__.items():
                if attr not in new_se.__dict__ and not attr.startswith("_"):
                    setattr(new_se, attr, val)
            if hasattr(se, "quant_method"):
                new_se.quant_method = se.quant_method
            new_se.gate_up_proj = se.gate_up_proj
            new_se.act_fn = se.act_fn
            new_se.down_proj = se.down_proj
            if hasattr(se, "expert_gate") and se.expert_gate is not None:
                new_se.expert_gate = se.expert_gate
            mlp.shared_expert = new_se
            if (
                getattr(mlp, "experts", None) is not None
                and getattr(mlp.experts, "_shared_experts", None) is not None
            ):
                mlp.experts._shared_experts._layer = new_se
            se = new_se

        replicated_se = int(getattr(se.gate_up_proj, "output_size_per_partition", se_inter * 2)) >= se_inter * 2
        if targets == "routing_and_out":
            s_gp = _get_or_create_store(stores, f"{key_prefix}.mlp.shared_expert.gate_proj", h, se_inter, rank, alpha, max_extra)
            s_up = _get_or_create_store(stores, f"{key_prefix}.mlp.shared_expert.up_proj", h, se_inter, rank, alpha, max_extra)
            if replicated_se or tp_size == 1:
                gp_spec = make_replicated_slice_spec(s_gp, out_offset=0)
                up_spec = make_replicated_slice_spec(s_up, out_offset=se_inter)
            else:
                se_loc = se_inter // tp_size
                gp_spec = make_col_slice_spec(s_gp, out_offset=0, tp_rank=tp_rank, tp_size=tp_size)
                up_spec = make_col_slice_spec(s_up, out_offset=se_loc, tp_rank=tp_rank, tp_size=tp_size)
            w_gu = SlicedLoRALinear(
                se.gate_up_proj,
                (gp_spec, up_spec),
                tp_rank=tp_rank,
                tp_size=1 if replicated_se else tp_size,
                mode="replicated" if replicated_se else "col",
                p_idx=p_idx,
                rem_idx=rem_idx,
                max_slot=max_slot,
                fp32_eval=fp32,
                compute_dtype=compute_dtype,
            )
            se.gate_up_proj = w_gu
            wrappers.append(w_gu)

        s_dn = _get_or_create_store(stores, f"{key_prefix}.mlp.shared_expert.down_proj", se_inter, h, rank, alpha, max_extra)
        dn_replicated = int(getattr(se.down_proj, "input_size_per_partition", se_inter)) >= se_inter
        w_dn = SlicedLoRALinear(
            se.down_proj,
            (make_replicated_slice_spec(s_dn),),
            tp_rank=tp_rank,
            tp_size=1 if dn_replicated else tp_size,
            mode="row",
            p_idx=p_idx,
            rem_idx=rem_idx,
            max_slot=max_slot,
            fp32_eval=fp32,
            compute_dtype=compute_dtype,
        )
        se.down_proj = w_dn
        wrappers.append(w_dn)

    if (
        targets == "routing_and_out"
        and loop_cfg.lora_moe_router
        and loop_cfg.router_lora_rank > 0
        and hasattr(mlp, "gate")
    ):
        r_rank = loop_cfg.router_lora_rank if is_core else min(loop_cfg.router_lora_rank, loop_cfg.coda_lora_rank)
        n_exp = int(model_config.num_experts)
        s_gate = _get_or_create_store(stores, f"{key_prefix}.mlp.gate", h, n_exp, r_rank, alpha, max_extra)
        w_gate = SlicedLoRALinear(
            mlp.gate,
            (make_replicated_slice_spec(s_gate),),
            tp_rank=tp_rank,
            tp_size=1,
            mode="replicated",
            p_idx=p_idx,
            rem_idx=rem_idx,
            max_slot=max_slot,
            fp32_eval=fp32,
            compute_dtype=compute_dtype,
        )
        mlp.gate = w_gate
        if hasattr(mlp, "experts"):
            mlp.experts.gate = w_gate
            mlp.experts._fse_fuse_gate = False
            mlp.experts._combined_gate_weight = None
        wrappers.append(w_gate)

    return wrappers


_CANON_STORE_RE = re.compile(
    r"^(.+)\.(lora_a|lora_b|pass_delta|rem_delta)$"
)
_CORE_MIXER_RE = re.compile(r"^core_steps\.(\d+)\.mixer\.(.+)$")


def load_loop_checkpoint(model: nn.Module, ckpt_path: str | Path) -> dict[str, int]:
    """Load canonical ``69.20M`` loop adapter checkpoint into a Merlin ``Qwen4ExpModel``."""
    from safetensors import safe_open

    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Looped adapter checkpoint not found: {path}")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    stores: dict[str, LoRAParamStore] = getattr(model, "_loop_lora_stores", {})
    mixers: dict[int, HCPreFoldedCrossPassMixer] = getattr(model, "_loop_core_mixers_by_layer", {})
    ws_entry: HCPreFoldedWorkspaceEntry | None = getattr(model, "loop_workspace_entry", None)
    res_gates: nn.ParameterList | None = getattr(model, "loop_residual_gates", None)
    cfg: FlashLoopRuntimeConfig = getattr(model, "loop_cfg")

    loaded = 0
    touched_stores: set[str] = set()
    touched_mixers: set[int] = set()
    touched_ws = False

    with torch.no_grad():
        # Stage/PP ranks only hold their local slice of core_steps/coda/workspace.
        for key, t in tensors.items():
            if key.startswith("workspace_entry."):
                if ws_entry is None:
                    continue
                sub = key[len("workspace_entry.") :]
                p = _resolve_param(ws_entry, sub)
                if p is not None:
                    _copy_checked(p, t, key)
                    loaded += 1
                    touched_ws = True
            elif (mm := _CORE_MIXER_RE.match(key)):
                lid = cfg.core_start + int(mm.group(1))
                mixer = mixers.get(lid)
                if mixer is None:
                    continue
                p = _resolve_param(mixer, mm.group(2))
                if p is not None:
                    _copy_checked(p, t, key)
                    loaded += 1
                    touched_mixers.add(lid)
            elif key.startswith("residual_gates."):
                if res_gates is None or len(res_gates) == 0:
                    continue
                slot = int(key.split(".")[1])
                if 0 <= slot < len(res_gates):
                    _copy_checked(res_gates[slot], t, key)
                    loaded += 1
            elif (ms := _CANON_STORE_RE.match(key)):
                prefix, leaf = ms.group(1), ms.group(2)
                store = stores.get(prefix)
                if store is None:
                    continue
                p = getattr(store, leaf, None)
                if p is not None:
                    _copy_checked(p, t, key)
                    loaded += 1
                    touched_stores.add(prefix)

    if ws_entry is not None and touched_ws:
        ws_entry.mark_loaded()
        ws_entry.refresh_folded()
    for lid in touched_mixers:
        mixers[lid].mark_loaded()
        mixers[lid].refresh_folded()
    for prefix in touched_stores:
        stores[prefix].mark_loaded()

    for w in getattr(model, "_loop_lora_wrappers", []):
        w.mark_dirty()
        w.pre_fold()

    logger.info(
        "Qwen4Exp Looped: loaded %d local adapter tensors from %s (stores=%d, mixers=%d)",
        loaded,
        path,
        len(touched_stores),
        len(touched_mixers),
    )
    return {"loaded": loaded, "stores": len(touched_stores), "mixers": len(touched_mixers)}


def zero_loop_adapters(model: nn.Module) -> None:
    """Reset every adapter on ``model`` to exact zero-init (bit-identical pass 0..T-1 sanity)."""
    ws_entry: HCPreFoldedWorkspaceEntry | None = getattr(model, "loop_workspace_entry", None)
    if ws_entry is not None:
        ws_entry.reset_zero()
    for mixer in getattr(model, "_loop_core_mixers_by_layer", {}).values():
        mixer.reset_zero()
    for store in getattr(model, "_loop_lora_stores", {}).values():
        store.reset_zero()
    res_gates: nn.ParameterList | None = getattr(model, "loop_residual_gates", None)
    if res_gates is not None:
        with torch.no_grad():
            for rg in res_gates:
                rg.zero_()
    for w in getattr(model, "_loop_lora_wrappers", []):
        w.mark_dirty()
        w.pre_fold()


def set_loop_cd_omega(model: nn.Module, omega: float) -> None:
    inner = get_loop_inner_model(model)
    cfg = getattr(inner, "loop_cfg", None) if inner is not None else None
    if cfg is not None:
        cfg.loop_cd_omega = float(omega)


def _resolve_param(mod: nn.Module, dotted: str) -> nn.Parameter | None:
    cur: Any = mod
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur if isinstance(cur, (nn.Parameter, torch.Tensor)) else None


def _copy_checked(dst: torch.Tensor, src: torch.Tensor, key: str) -> None:
    if tuple(dst.shape) != tuple(src.shape):
        raise ValueError(
            f"Adapter shape mismatch for {key!r}: expected {tuple(dst.shape)}, got {tuple(src.shape)}"
        )
    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
