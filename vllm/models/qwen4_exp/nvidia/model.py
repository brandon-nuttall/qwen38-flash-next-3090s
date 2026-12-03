# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Inference-only Qwen4Exp model."""

import json
import os
from collections.abc import Iterable, Sequence
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.utils import (
    is_model_fused_shared_expert_compatible,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    PinnedHostVocabParallelEmbedding,
    VocabParallelEmbedding,
    should_use_host_embed_table,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.e2_guards import (
    assert_compiled_submodule,
    assert_graph_profile_is_executable,
    assert_ple_mode,
)
from vllm.v1.kv_cache_interface import MambaSpec

from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .looped import (
    OP_RECV_TENSOR,
    OP_SEND_PASS0,
    OP_SEND_TENSOR,
    FlashLoopRuntimeConfig,
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    apply_loopcd_hidden_masked,
    build_and_wrap_layer_loras,
    clamp_slot,
    compute_loop_pp_topology,
    extra_pass_tag,
    load_loop_checkpoint,
    set_loop_cd_omega,
    tie_extra_pass_layer,
    zero_loop_adapters,
)
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .mtp_kv_scales import qsa_kv_scale_entries
from .ops.cute_dsl.hc_down_silu import request_hc_down_silu_warmup
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention, load_qsa_static_kv_scales

logger = init_logger(__name__)

# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`
# The qwen_sparse_attention alias can go once Transformers 5.18.0 is the minimum.
# Also accept the raw config spelling.
_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention", "full_attention")


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return ``None`` for weights excluded from Qwen4Exp ModelOpt-FP4."""
    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


#: Block top-k sizes (indexer_budget // indexer_compress_ratio) the QSA
#: indexer and its persistent top-k support.
QSA_SUPPORTED_BLOCK_TOPK = (512, 2048)


def validate_qsa_block_topk(config: Qwen4ExpTextConfig) -> None:
    """Fork check at model init.

    A QSA config's block top-k (``indexer_budget // indexer_compress_ratio``)
    must be 512 or 2048. Upstream takes the config class from ``transformers``
    (vllm#57387), which does not enforce it, so the check is made here. A config
    without QSA (``indexer_n_heads`` unset) is not checked.
    """
    if getattr(config, "indexer_n_heads", None) is None:
        return
    budget = getattr(config, "indexer_budget", None)
    ratio = getattr(config, "indexer_compress_ratio", None)
    if budget is None or ratio is None:
        raise ValueError(
            "QSA config is missing required fields: indexer_budget="
            f"{budget}, indexer_compress_ratio={ratio}"
        )
    budget, ratio = int(budget), int(ratio)
    if budget <= 0 or ratio <= 0:
        raise ValueError(
            "QSA indexer_budget and indexer_compress_ratio must be positive, "
            f"got {budget} and {ratio}"
        )
    if budget % ratio != 0:
        raise ValueError(
            "indexer_budget must be divisible by indexer_compress_ratio, "
            f"got {budget} % {ratio} != 0"
        )
    block_topk = budget // ratio
    if block_topk not in QSA_SUPPORTED_BLOCK_TOPK:
        raise ValueError(
            "QSA requires indexer_budget / indexer_compress_ratio "
            f"to be 512 or 2048, got {block_topk}"
        )


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its ``attn`` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent ``_k_scale``/``_v_scale`` buffers.
    """
    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint stores these projections separately; runtime packs each group
# into adjacent logical shards of a MergedColumnParallelLinear.
_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)


_QSA_KV_SCALES_ENV = "VLLM_QSA_KV_SCALES"


def _maybe_load_qsa_static_kv_scales(model: nn.Module) -> None:
    """Apply a static QSA K/V scale sidecar when VLLM_QSA_KV_SCALES names one.

    Placed where the loader's own docstring requires: after checkpoint weights
    are loaded, before profiling, warmup or cudagraph capture. Unset env var ->
    no-op (the attention layer logs the default 1.0 per layer so the
    uncalibrated state stays visible). Set but unusable -> the exception
    propagates: a calibration that was requested and silently not applied is
    worse than one never requested.
    """
    path = os.environ.get(_QSA_KV_SCALES_ENV, "").strip()
    if not path:
        return
    local_qsa: list[Qwen4ExpQSAAttention] = []
    inner: Qwen4ExpModel | None = None
    for module in model.modules():
        if isinstance(module, Qwen4ExpModel) and inner is None:
            inner = module
        if isinstance(module, Qwen4ExpQSAAttention):
            local_qsa.append(module)
    for layer in local_qsa:
        k_scale = getattr(layer, "_k_scale", None)
        if isinstance(k_scale, torch.Tensor) and k_scale.device.type == "meta":
            logger.info(
                "Qwen4Exp QSA: model is on meta (PLE offload worker); "
                "static K/V scales are applied by the GPU workers only"
            )
            return
    if inner is None:
        raise ValueError("Qwen4Exp QSA: no Qwen4ExpModel found for the sidecar")
    if not inner._qsa_layer_ids:
        # A requested calibration for a model without QSA layers is a
        # configuration error, never a silent no-op.
        raise ValueError(
            f"Qwen4Exp QSA: {_QSA_KV_SCALES_ENV} is set but the model has no "
            "QSA (indexer) attention layers"
        )
    pass0_qsa = [m for m in local_qsa if ".loop_pass_" not in m.layer_name]
    extra_qsa = [m for m in local_qsa if ".loop_pass_" in m.layer_name]

    if pass0_qsa:
        stack, sep, tail = pass0_qsa[0].layer_name.rpartition(".layers.")
        if not sep or not tail.split(".")[0].isdigit():
            raise ValueError(
                f"Qwen4Exp QSA: unexpected layer name {pass0_qsa[0].layer_name!r}"
            )
        layers_path = f"{stack}.layers"
    else:
        layers_path = next(
            (name for name, module in model.named_modules() if module is inner.layers),
            None,
        )
        if layers_path is None:
            raise ValueError("Qwen4Exp QSA: cannot locate the decoder layer stack")
        stack = layers_path.rsplit(".layers", 1)[0]

    expected_pass0 = {
        f"{layers_path}.{idx}.self_attn.attn" for idx in inner._qsa_layer_ids
    }
    raw_sidecar = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw_sidecar, dict):
        raise ValueError(f"{path} must contain a JSON object keyed by layer name")
    raw_entries = qsa_kv_scale_entries(raw_sidecar, Path(path), mtp=False)
    has_explicit_extra = any(".loop_pass_" in key for key in raw_entries)

    if has_explicit_extra:
        expected = set(expected_pass0)
        lcfg = getattr(inner, "loop_cfg", None)
        core_qsa_ids: list[int] = []
        if lcfg is not None:
            core_qsa_ids = [
                idx for idx in inner._qsa_layer_ids if lcfg.core_start <= idx < lcfg.core_end
            ]
            if lcfg.num_passes > 1:
                for extra_idx in range(lcfg.num_passes - 1):
                    tag = extra_pass_tag(extra_idx)
                    for idx in core_qsa_ids:
                        expected.add(f"{stack}.{tag}.layers.{idx}.self_attn.attn")

        known_extra_tags = {extra_pass_tag(i): i for i in range(64)}
        known_extra_by_lid: dict[int, list[tuple[int, str]]] = {idx: [] for idx in core_qsa_ids}
        filtered_entries: dict[str, object] = {}
        ignored_extra = 0
        for key, val in raw_entries.items():
            if isinstance(key, str) and key.startswith(f"{stack}.loop_pass_") and key.endswith(".self_attn.attn"):
                rem = key[len(stack) + 1 :]
                tag, sep_l, tail_l = rem.partition(".layers.")
                lid_s = tail_l.split(".", 1)[0]
                if sep_l and tag in known_extra_tags and lid_s.isdigit() and int(lid_s) in known_extra_by_lid:
                    lid = int(lid_s)
                    known_extra_by_lid[lid].append((known_extra_tags[tag], key))
                    if key in expected:
                        filtered_entries[key] = val
                    else:
                        ignored_extra += 1
                    continue
            filtered_entries[key] = val

        clamped_extra = 0
        if lcfg is not None and lcfg.num_passes > 1:
            for extra_idx in range(lcfg.num_passes - 1):
                tag = extra_pass_tag(extra_idx)
                for idx in core_qsa_ids:
                    ekey = f"{stack}.{tag}.layers.{idx}.self_attn.attn"
                    if ekey in filtered_entries:
                        continue
                    avail = sorted(known_extra_by_lid.get(idx, ()))
                    fallback_key = avail[-1][1] if avail else f"{layers_path}.{idx}.self_attn.attn"
                    if fallback_key in raw_entries:
                        filtered_entries[ekey] = raw_entries[fallback_key]
                        clamped_extra += 1

        if ignored_extra or clamped_extra:
            logger.info(
                "Qwen4Exp QSA: multi-T sidecar adaptation (%s) for num_passes=%d: "
                "ignored %d unused extra-pass entries, clamped %d missing extra-pass entries",
                path,
                lcfg.num_passes if lcfg is not None else 1,
                ignored_extra,
                clamped_extra,
            )
        if not local_qsa:
            logger.warning(
                "Qwen4Exp QSA: this pipeline stage holds no QSA layer "
                "(pipeline layers %d-%d); sidecar %s validated, nothing to apply",
                inner.start_layer,
                inner.end_layer,
                path,
            )
        applied = load_qsa_static_kv_scales(
            model,
            path,
            strict=True,
            expected_layer_names=expected,
            entries=filtered_entries,
        )
    else:
        if not pass0_qsa:
            logger.warning(
                "Qwen4Exp QSA: this pipeline stage holds no pass-0 QSA layer "
                "(pipeline layers %d-%d); sidecar %s validated, nothing to apply",
                inner.start_layer,
                inner.end_layer,
                path,
            )
        target_map = {layer.layer_name: layer for layer in pass0_qsa}
        applied = load_qsa_static_kv_scales(
            target_map if pass0_qsa else model,
            path,
            strict=True,
            expected_layer_names=expected_pass0,
        )
        if extra_qsa:
            pass0_by_id = {
                int(layer.layer_name.rsplit(".layers.", 1)[1].split(".")[0]): layer
                for layer in pass0_qsa
            }
            with torch.no_grad():
                for ex in extra_qsa:
                    lid = int(ex.layer_name.rsplit(".layers.", 1)[1].split(".")[0])
                    src = pass0_by_id[lid]
                    k_val = float(src._k_scale.item())
                    v_val = float(src._v_scale.item())
                    ex._k_scale.fill_(k_val)
                    ex._v_scale.fill_(v_val)
                    ex._k_scale_float = k_val
                    ex._v_scale_float = v_val
            applied = sorted([*applied, *(ex.layer_name for ex in extra_qsa)])
        expected = expected_pass0 | {ex.layer_name for ex in extra_qsa}
    shown = ", ".join(sorted(applied)[:4])
    logger.info(
        "Qwen4Exp QSA: applied static K/V scales from %s to %d of %d layer(s) "
        "(pipeline layers %d-%d): %s%s",
        path,
        len(applied),
        len(expected),
        inner.start_layer,
        inner.end_layer,
        shown,
        " ..." if len(applied) > 4 else "",
    )


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
        )
        if self.replicate_shared_expert and not self.is_sequence_parallel:
            # Reduce routed outputs before adding replicated shared outputs.
            # SP then slices the result to avoid summing shared outputs again via RS.
            self.experts.moe_config.skip_final_all_reduce = False
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.layer_idx = extract_layer_index(prefix)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.ple: Qwen4ExpPLELayer | None = None
        # A dense variant may have no PLE.
        ple_layer_ids = getattr(config, "ple_layer_ids", None) or []
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
                use_sequence_parallel=self.use_hc_sequence_parallel,
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not self.use_hc_sequence_parallel,
            )
        elif layer_type in _QSA_LAYER_TYPES:
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
            else:
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        # Reuse the Qwen3.5 dense MLP with shared HC/GDN/attention.
        from vllm.merlin.qwen4_contract import dense_mlp_kwargs
        from vllm.model_executor.models.qwen3_next import Qwen3NextMLP

        dense = dense_mlp_kwargs(config, vllm_config.parallel_config, self.use_hc_sequence_parallel)
        if dense is None:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
                reduce_results=not self.use_hc_sequence_parallel,
            )
        else:
            self.mlp = Qwen3NextMLP(**dense, quant_config=quant_config, prefix=f"{prefix}.mlp")

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if prev_block_output is None:
            assert prev_injection is None
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.use_hc_sequence_parallel:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type in _QSA_LAYER_TYPES:
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        if self.use_hc_sequence_parallel:
            attn_out = sp_reduce_scatter(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        if self.use_sequence_parallel:
            # MoE consumes local tokens and returns complete local outputs.
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if self.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            mlp_out = self.mlp(block_input)
            if self.use_hc_sequence_parallel:
                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                # Only sum partial outputs. Reduced outputs already include all ranks.
                mlp_out = (
                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        return hidden_states, mlp_out, injection


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, Qwen4ExpSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module, EagleModelMixin):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER
    # DFlash2 taps completed layer outputs (aux layer L = output of layer L-1),
    # averaged over the hyper-connection streams; PP stages relay them.
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type in _QSA_LAYER_TYPES
            and getattr(config, "indexer_n_heads", None) is not None
        )
        # The host table below is resolved for
        # this family's target architecture (vllm/merlin/envs.py).
        validate_qsa_block_topk(config)
        self.uses_host_embed_table = (
            get_pp_group().is_first_rank
            and should_use_host_embed_table("Qwen4ExpForCausalLM")
        )
        if self.uses_host_embed_table and getattr(
            config, "tie_word_embeddings", False
        ):
            raise ValueError(
                "VLLM_HOST_EMBED_TABLE=1 is incompatible with "
                "tie_word_embeddings=True"
            )
        if get_pp_group().is_first_rank:
            embedding_cls = (
                PinnedHostVocabParallelEmbedding
                if self.uses_host_embed_table
                else VocabParallelEmbedding
            )
            self.embed_tokens = embedding_cls(self.vocab_size, config.hidden_size)
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
            )

        # This stage's QSA layers share
        # one top-k index buffer (vllm/merlin/qsa_shared_index.py).
        from vllm.merlin.qsa_shared_index import shared_qsa_index_buffers

        self.loop_cfg = FlashLoopRuntimeConfig.from_env()
        self.loop_topology = None
        self.loop_skips_worker_pp_send = False
        self.loop_uses_static_pass0_p2p = False
        self.loop_receives_pass0_static_p2p = False
        self.loop_workspace_entry: HCPreFoldedWorkspaceEntry | None = None
        self.loop_core_mixers = nn.ModuleList()
        self.loop_pass_layers = nn.ModuleList()
        self.loop_residual_gates = nn.ParameterList()
        self._loop_core_mixers_by_layer: dict[int, HCPreFoldedCrossPassMixer] = {}
        self._loop_lora_stores: dict[str, Any] = {}
        self._loop_lora_wrappers: list[Any] = []
        self._loop_adapters_attached = False
        self._loop_vllm_config = vllm_config
        self._loop_prefix = prefix

        with shared_qsa_index_buffers(f"{prefix}.layers"):
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
            )
            if self.loop_cfg is not None and self.loop_cfg.num_passes > 1:
                for pid in getattr(config, "ple_layer_ids", None) or []:
                    phys = int(pid) - 1
                    if phys < 0 or phys >= self.loop_cfg.core_start:
                        raise ValueError(
                            f"Looped Qwen4Exp requires PLE layer {pid} (phys {phys}) < "
                            f"core_start={self.loop_cfg.core_start}"
                        )
                pp_group = get_pp_group()
                stage_ranges = [
                    get_pp_indices(config.num_hidden_layers, r, pp_group.world_size)
                    for r in range(pp_group.world_size)
                ]
                self.loop_topology = compute_loop_pp_topology(
                    pp_rank=pp_group.rank_in_group,
                    pp_size=pp_group.world_size,
                    stage_ranges=stage_ranges,
                    core_start=self.loop_cfg.core_start,
                    core_end=self.loop_cfg.core_end,
                    num_passes=self.loop_cfg.num_passes,
                )
                self.loop_skips_worker_pp_send = self.loop_topology.skips_worker_pp_send
                spec_cfg = vllm_config.speculative_config
                spec_method = (
                    getattr(spec_cfg, "method", None)
                    if spec_cfg is not None
                    else None
                )
                self.loop_uses_static_pass0_p2p = bool(
                    self.loop_topology.is_cross_pp_core
                    and spec_method not in ("dflash", "eagle3")
                )
                self.loop_receives_pass0_static_p2p = bool(
                    self.loop_uses_static_pass0_p2p
                    and self.loop_topology.is_core_stage
                    and self.loop_topology.pp_rank > self.loop_topology.core_first_stage
                )
                for extra_idx in range(self.loop_cfg.num_passes - 1):
                    tag = extra_pass_tag(extra_idx)
                    pass_prefix = (
                        f"{prefix}.{tag}.layers" if prefix else f"{tag}.layers"
                    )
                    pass_modules = nn.ModuleList()
                    for lid in self.loop_topology.local_core_ids:
                        extra_layer = Qwen4ExpDecoderLayer(
                            vllm_config,
                            layer_type=config.layer_types[lid],
                            prefix=f"{pass_prefix}.{lid}",
                        )
                        tie_extra_pass_layer(extra_layer, self.layers[lid])
                        pass_modules.append(extra_layer)
                    self.loop_pass_layers.append(pass_modules)

                for lid in self.loop_topology.local_core_ids:
                    mixer = HCPreFoldedCrossPassMixer(
                        hidden_size=config.hidden_size,
                        hc_count=config.hc_count,
                        rank=self.loop_cfg.mixer_rank,
                        max_extra_passes=self.loop_cfg.max_extra_passes,
                        eps=config.rms_norm_eps,
                    )
                    self.loop_core_mixers.append(mixer)
                    self._loop_core_mixers_by_layer[lid] = mixer

                if (
                    self.loop_topology.pp_rank == self.loop_topology.core_first_stage
                    and self.loop_cfg.mode == "gated_workspace"
                ):
                    self.loop_workspace_entry = HCPreFoldedWorkspaceEntry(
                        hidden_size=config.hidden_size,
                        hc_count=config.hc_count,
                        rank=self.loop_cfg.entry_rank,
                        max_extra_passes=self.loop_cfg.max_extra_passes,
                        eps=config.rms_norm_eps,
                    )
                if (
                    self.loop_topology.pp_rank == self.loop_topology.core_last_stage
                    and self.loop_cfg.mode == "residual_refine"
                ):
                    self.loop_residual_gates = nn.ParameterList([
                        nn.Parameter(
                            torch.zeros(
                                config.hidden_size * config.hc_count,
                                dtype=torch.float32,
                            )
                        )
                        for _ in range(self.loop_cfg.max_passes - 1)
                    ])

        max_loop_tok = vllm_config.scheduler_config.max_num_batched_tokens + 64
        hc_width = config.hidden_size * config.hc_count
        loop_dtype = vllm_config.model_config.dtype
        if (
            self.loop_topology is not None
            and self.loop_topology.needs_loop_comm
        ):
            self.register_buffer(
                "_loop_recv_buf",
                torch.empty(max_loop_tok, hc_width, dtype=loop_dtype),
                persistent=False,
            )
            self.register_buffer(
                "_loop_send_buf",
                torch.empty(max_loop_tok, hc_width, dtype=loop_dtype),
                persistent=False,
            )
        else:
            self.register_buffer("_loop_recv_buf", None, persistent=False)
            self.register_buffer("_loop_send_buf", None, persistent=False)
        if (
            self.loop_topology is not None
            and self.loop_topology.is_core_stage
            and self.loop_cfg is not None
            and self.loop_cfg.num_passes > 1
        ):
            self.register_buffer(
                "_loop_mprev_buf",
                torch.empty(max_loop_tok, hc_width, dtype=loop_dtype),
                persistent=False,
            )
        else:
            self.register_buffer("_loop_mprev_buf", None, persistent=False)
        if (
            self.loop_topology is not None
            and self.loop_topology.pp_rank == self.loop_topology.core_first_stage
            and self.loop_cfg is not None
            and self.loop_cfg.num_passes > 1
        ):
            self.register_buffer(
                "_loop_anchor_buf",
                torch.empty(max_loop_tok, hc_width, dtype=loop_dtype),
                persistent=False,
            )
        else:
            self.register_buffer("_loop_anchor_buf", None, persistent=False)
        if (
            self.loop_topology is not None
            and self.loop_topology.pp_rank == self.loop_topology.core_last_stage
            and self.loop_cfg is not None
            and self.loop_cfg.num_passes > 1
        ):
            self.register_buffer(
                "_loop_href_buf",
                torch.empty(max_loop_tok, hc_width, dtype=loop_dtype),
                persistent=False,
            )
            self.register_buffer(
                "_loop_cd_omega_buf",
                torch.zeros(max_loop_tok, dtype=torch.float32),
                persistent=False,
            )
        else:
            self.register_buffer("_loop_href_buf", None, persistent=False)
            self.register_buffer("_loop_cd_omega_buf", None, persistent=False)
        self.is_fused_shared_expert_enabled = is_model_fused_shared_expert_compatible(
            self.layers,
            Qwen4ExpSparseMoeBlock,
            "mlp",
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @staticmethod
    def _start_layer_ple_prefetch(
        layer: nn.Module,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> None:
        """Start a layer's PLE prefetch when the required inputs exist."""
        ple: Qwen4ExpPLELayer | None = getattr(layer, "ple", None)
        if ple is None:
            return
        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        ple.start_prefetch(input_ids, query_start_loc, ngram_context)

    def attach_loop_adapters_and_load(self) -> None:
        """Wrap extra-pass core + coda projections in ``SlicedLoRALinear`` and load adapter ckpt.

        Called from ``process_weights_after_loading()`` after ``AutoWeightsLoader``
        and quantization kernel repacking have completed on untouched base layers.
        """
        if (
            self._loop_adapters_attached
            or self.loop_cfg is None
            or self.loop_cfg.num_passes <= 1
        ):
            return
        cfg = self.loop_cfg
        topo = self.loop_topology
        assert topo is not None

        # Resolve local device from loaded layers or final mixer.
        target_dev = torch.device("cpu")
        for lid in range(self.start_layer, self.end_layer):
            p = next(self.layers[lid].parameters(), None)
            if p is not None and p.device.type != "meta":
                target_dev = p.device
                break
        else:
            if self.hyper_connection_mixer is not None:
                p = next(self.hyper_connection_mixer.parameters(), None)
                if p is not None and p.device.type != "meta":
                    target_dev = p.device

        if self.loop_workspace_entry is not None:
            self.loop_workspace_entry.to(target_dev)
        self.loop_core_mixers.to(target_dev)
        if len(self.loop_residual_gates) > 0:
            self.loop_residual_gates.to(target_dev)
        if self._loop_recv_buf is not None:
            self._loop_recv_buf = self._loop_recv_buf.to(target_dev)
        if self._loop_send_buf is not None:
            self._loop_send_buf = self._loop_send_buf.to(target_dev)
        if self._loop_mprev_buf is not None:
            self._loop_mprev_buf = self._loop_mprev_buf.to(target_dev)
        if self._loop_anchor_buf is not None:
            self._loop_anchor_buf = self._loop_anchor_buf.to(target_dev)
        if self._loop_href_buf is not None:
            self._loop_href_buf = self._loop_href_buf.to(target_dev)
        if self._loop_cd_omega_buf is not None:
            self._loop_cd_omega_buf = self._loop_cd_omega_buf.to(target_dev)

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        compute_dtype = self._loop_vllm_config.model_config.dtype

        for extra_idx, pass_modules in enumerate(self.loop_pass_layers):
            p_idx = extra_idx
            rem_idx = cfg.num_passes - 2 - extra_idx
            for local_offset, lid in enumerate(topo.local_core_ids):
                wrappers = build_and_wrap_layer_loras(
                    target_layer=pass_modules[local_offset],
                    key_prefix=f"core_steps.{lid - cfg.core_start}.layer",
                    stores=self._loop_lora_stores,
                    model_config=self.config,
                    loop_cfg=cfg,
                    is_core=True,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    compute_dtype=compute_dtype,
                )
                self._loop_lora_wrappers.extend(wrappers)

        coda_end = min(self.config.num_hidden_layers, cfg.core_end + cfg.coda_lora_layers)
        for lid in topo.local_coda_ids:
            if lid >= coda_end:
                continue
            wrappers = build_and_wrap_layer_loras(
                target_layer=self.layers[lid],
                key_prefix=f"coda.{lid - cfg.core_end}",
                stores=self._loop_lora_stores,
                model_config=self.config,
                loop_cfg=cfg,
                is_core=False,
                p_idx=None,
                rem_idx=None,
                tp_rank=tp_rank,
                tp_size=tp_size,
                compute_dtype=compute_dtype,
            )
            self._loop_lora_wrappers.extend(wrappers)

        for store in self._loop_lora_stores.values():
            store.to(target_dev)

        self._loop_adapters_attached = True

        if cfg.ckpt_path:
            load_loop_checkpoint(self, cfg.ckpt_path)
        else:
            zero_loop_adapters(self)

        # Pre-populate folded gate tensors on target_dev before CUDA graph capture
        # so live /collective_rpc hot-swaps overwrite existing device buffers in place.
        max_slot = cfg.max_trained_slot
        for p in range(1, cfg.num_passes):
            p_idx = p - 1
            rem_idx = (cfg.num_passes - 1) - p
            if self.loop_workspace_entry is not None:
                self.loop_workspace_entry.pre_fold(p_idx, rem_idx, max_slot)
            for mixer in self.loop_core_mixers:
                mixer.pre_fold(p_idx, rem_idx, max_slot)

        for w in self._loop_lora_wrappers:
            w.set_ablate(bool(cfg.ablate))

    def _run_layer_slice(
        self,
        layer_pairs: Sequence[tuple[int, nn.Module]],
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        deepstack_input_embeds: IntermediateTensors | None,
        aux_hidden_states: list[torch.Tensor],
        record_aux: bool,
        block_output: torch.Tensor | None = None,
        injection: torch.Tensor | None = None,
        last_layer: nn.Module | None = None,
        m_prev_mix: torch.Tensor | None = None,
        mixers: Sequence[HCPreFoldedCrossPassMixer] | None = None,
        p_idx: int = 0,
        rem_idx: int = 0,
        max_slot: int | None = None,
        ablate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, nn.Module | None]:
        n = len(layer_pairs)
        if n == 0:
            return hidden_states, block_output, injection, last_layer
        self._start_layer_ple_prefetch(
            layer_pairs[0][1], input_ids, query_start_loc, ngram_context
        )
        for i, (layer_idx, layer) in enumerate(layer_pairs):
            if mixers is not None and not ablate:
                if block_output is not None and last_layer is not None:
                    hidden_states = last_layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                assert m_prev_mix is not None
                hidden_states = mixers[i](
                    hidden_states, m_prev_mix, p_idx, rem_idx, max_slot=max_slot
                )
            last_layer = layer
            if i + 1 < n:
                self._start_layer_ple_prefetch(
                    layer_pairs[i + 1][1], input_ids, query_start_loc, ngram_context
                )
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed
            if record_aux and (layer_idx + 1) in self.aux_hidden_state_layers:
                aux_hidden_states.append(
                    self._aux_hidden_state(layer, hidden_states, block_output, injection)
                )
        return hidden_states, block_output, injection, last_layer

    def _forward_looped(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        if not self._loop_adapters_attached:
            self.attach_loop_adapters_and_load()
        cfg = self.loop_cfg
        topo = self.loop_topology
        assert cfg is not None and topo is not None

        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                if (
                    self.use_sequence_parallel
                    and envs.VLLM_MOE_SKIP_PADDING
                    and is_forward_context_available()
                ):
                    forward_context = get_forward_context()
                    forward_context.is_padding = sp_padding_mask(
                        forward_context.is_padding, hidden_states
                    )
                hidden_states = sp_shard(hidden_states)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if self.loop_receives_pass0_static_p2p:
                full_num_tokens = positions.shape[-1]
                tp_size = get_tensor_model_parallel_world_size()
                n_tok_local = (
                    (full_num_tokens + tp_size - 1) // tp_size
                    if self.use_hc_sequence_parallel
                    else full_num_tokens
                )
                recv_view = self._loop_recv_buf[:n_tok_local]
                fallback_src = (
                    intermediate_tensors["hidden_states"][:n_tok_local]
                    if intermediate_tensors is not None
                    else recv_view
                )
                torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                    fallback_src,
                    recv_view,
                    OP_RECV_TENSOR,
                    topo.pp_rank - 1,
                    "",
                    [],
                )
                hidden_states = recv_view
            else:
                if intermediate_tensors is None:
                    raise ValueError("pipeline stage requires intermediate tensors")
                hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        n_tok = hidden_states.shape[0]
        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
        aux_hidden_states: list[torch.Tensor] = []
        block_output: torch.Tensor | None = None
        injection: torch.Tensor | None = None
        last_layer: nn.Module | None = None
        ablate = bool(cfg.ablate)
        max_slot = cfg.max_trained_slot
        T = cfg.num_passes

        # 1. Prelude layers on this rank
        prelude_pairs = [(lid, self.layers[lid]) for lid in topo.local_prelude_ids]
        hidden_states, block_output, injection, last_layer = self._run_layer_slice(
            prelude_pairs,
            hidden_states,
            positions,
            input_ids,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            aux_hidden_states,
            record_aux=True,
            block_output=block_output,
            injection=injection,
            last_layer=last_layer,
        )

        # Pure prelude stage (e.g. stage 0 of [12, 12, 12, 12]) finishes here.
        if not topo.is_core_stage and topo.local_start < cfg.core_start:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        # 2. Core passes 0..T-1 (on core stages)
        if topo.is_core_stage:
            anchor = hidden_states  # assigned properly at core_first_stage
            if topo.pp_rank == topo.core_first_stage:
                if last_layer is not None and block_output is not None:
                    hidden_states = last_layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                self._loop_anchor_buf[:n_tok].copy_(hidden_states)
                anchor = self._loop_anchor_buf[:n_tok]

            core_pass0_pairs = [(lid, self.layers[lid]) for lid in topo.local_core_ids]
            hidden_states, block_output, injection, last_layer = self._run_layer_slice(
                core_pass0_pairs,
                hidden_states,
                positions,
                input_ids,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
                aux_hidden_states,
                record_aux=(T == 1),
                block_output=block_output,
                injection=injection,
                last_layer=last_layer,
            )
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None

            self._loop_mprev_buf[:n_tok].copy_(hidden_states)
            m_prev_local = self._loop_mprev_buf[:n_tok]
            if topo.pp_rank == topo.core_last_stage:
                self._loop_href_buf[:n_tok].copy_(m_prev_local)
                h_ref = self._loop_href_buf[:n_tok]
            else:
                h_ref = m_prev_local

            if topo.is_cross_pp_core and topo.pp_rank < topo.core_last_stage:
                if self.loop_uses_static_pass0_p2p and not self.aux_hidden_state_layers:
                    send_view = self._loop_send_buf[:n_tok]
                    send_view.copy_(hidden_states)
                    torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                        send_view,
                        self._loop_recv_buf[:1],
                        OP_SEND_TENSOR,
                        topo.pp_rank + 1,
                        "",
                        [],
                    )
                else:
                    packed_aux = self.pack_local_aux_hidden_states(aux_hidden_states)
                    aux_keys = sorted(packed_aux.keys())
                    aux_tensors = [packed_aux[k] for k in aux_keys]
                    dummy_recv = self._loop_recv_buf[:1]
                    torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                        hidden_states,
                        dummy_recv,
                        OP_SEND_PASS0,
                        topo.pp_rank + 1,
                        ",".join(aux_keys),
                        aux_tensors,
                    )

            # Extra passes p = 1..T-1
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = (T - 1) - p

                if topo.is_cross_pp_core:
                    mprev_view = self._loop_mprev_buf[:n_tok]
                    if topo.pp_rank == topo.core_last_stage:
                        torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                            m_prev_local,
                            self._loop_recv_buf[:1],
                            OP_SEND_TENSOR,
                            topo.core_first_stage,
                            "",
                            [],
                        )
                        for mid in range(topo.core_first_stage + 1, topo.core_last_stage):
                            torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                                m_prev_local,
                                self._loop_recv_buf[:1],
                                OP_SEND_TENSOR,
                                mid,
                                "",
                                [],
                            )
                    else:
                        torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                            mprev_view,
                            mprev_view,
                            OP_RECV_TENSOR,
                            topo.core_last_stage,
                            "",
                            [],
                        )
                        m_prev_local = mprev_view

                if topo.pp_rank == topo.core_first_stage:
                    if ablate or cfg.mode == "anchor_reset":
                        hidden_states = anchor
                    elif cfg.mode == "gated_workspace":
                        assert self.loop_workspace_entry is not None
                        hidden_states = self.loop_workspace_entry(
                            anchor, m_prev_local, p_idx, rem_idx, max_slot=max_slot
                        )
                    elif cfg.mode == "residual_refine":
                        hidden_states = m_prev_local
                    else:
                        raise ValueError(f"Unknown looped mode {cfg.mode!r}")
                else:
                    recv_view = self._loop_recv_buf[:n_tok]
                    torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                        m_prev_local,
                        recv_view,
                        OP_RECV_TENSOR,
                        topo.pp_rank - 1,
                        "",
                        [],
                    )
                    hidden_states = recv_view

                extra_pairs = [
                    (lid, self.loop_pass_layers[p_idx][offset])
                    for offset, lid in enumerate(topo.local_core_ids)
                ]
                hidden_states, block_output, injection, last_layer = self._run_layer_slice(
                    extra_pairs,
                    hidden_states,
                    positions,
                    input_ids,
                    query_start_loc,
                    ngram_context,
                    None,
                    aux_hidden_states,
                    record_aux=(p == T - 1),
                    block_output=None,
                    injection=None,
                    last_layer=None,
                    m_prev_mix=m_prev_local,
                    mixers=self.loop_core_mixers,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    max_slot=max_slot,
                    ablate=ablate,
                )
                if last_layer is not None and block_output is not None:
                    hidden_states = last_layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None

                if topo.is_cross_pp_core and topo.pp_rank < topo.core_last_stage:
                    send_view = self._loop_send_buf[:n_tok]
                    send_view.copy_(hidden_states)
                    torch.ops.vllm.qwen4_exp_loop_pp_handoff(
                        send_view,
                        self._loop_recv_buf[:1],
                        OP_SEND_TENSOR,
                        topo.pp_rank + 1,
                        "",
                        [],
                    )

                if topo.pp_rank == topo.core_last_stage:
                    if (
                        cfg.mode == "residual_refine"
                        and not ablate
                        and len(self.loop_residual_gates) > 0
                    ):
                        rg = self.loop_residual_gates[
                            clamp_slot(p_idx, len(self.loop_residual_gates), max_slot)
                        ]
                        mp = m_prev_local.float()
                        hidden_states = (mp + rg * (hidden_states.float() - mp)).to(
                            hidden_states.dtype
                        )
                    if cfg.loop_cd_ref == "prev":
                        self._loop_href_buf[:n_tok].copy_(m_prev_local)
                    if p < T - 1:
                        self._loop_mprev_buf[:n_tok].copy_(hidden_states)
                    elif not ablate and self._loop_cd_omega_buf is not None:
                        omega_tok = self._loop_cd_omega_buf[:full_num_tokens]
                        if self.use_hc_sequence_parallel:
                            omega_tok = sp_shard(omega_tok)
                        hidden_states = apply_loopcd_hidden_masked(
                            hidden_states,
                            h_ref,
                            omega_tok,
                            rms_match=cfg.loop_cd_rms_match,
                            eps=self.config.rms_norm_eps,
                        )

            if topo.skips_worker_pp_send:
                out_view = self._loop_send_buf[:n_tok] if self._loop_send_buf is not None else hidden_states
                return IntermediateTensors({"hidden_states": out_view})

        # 3. Coda layers on this rank (reached by core_last_stage and pure-coda stages)
        coda_pairs = [(lid, self.layers[lid]) for lid in topo.local_coda_ids]
        hidden_states, block_output, injection, last_layer = self._run_layer_slice(
            coda_pairs,
            hidden_states,
            positions,
            input_ids,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds if not topo.is_core_stage else None,
            aux_hidden_states,
            record_aux=True,
            block_output=block_output,
            injection=injection,
            last_layer=last_layer,
        )

        if not get_pp_group().is_last_rank:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if self.aux_hidden_state_layers:
            if self.use_hc_sequence_parallel and aux_hidden_states:
                hidden_size = self.config.hidden_size
                packed_aux = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))[
                    :full_num_tokens
                ]
                aux_hidden_states = list(packed_aux.split(hidden_size, dim=-1))
            return sample_hidden_states, remote_aux + aux_hidden_states
        return sample_hidden_states

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if self.loop_cfg is not None and self.loop_cfg.num_passes > 1:
            return self._forward_looped(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
            )
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                if (
                    self.use_sequence_parallel
                    and envs.VLLM_MOE_SKIP_PADDING
                    and is_forward_context_available()
                ):
                    forward_context = get_forward_context()
                    forward_context.is_padding = sp_padding_mask(
                        forward_context.is_padding, hidden_states
                    )
                hidden_states = sp_shard(hidden_states)
            # Expand only the local token rows when SP is enabled.
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        # Taps from earlier PP stages, then this stage's (DFlash2 only).
        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
        aux_hidden_states: list[torch.Tensor] = []
        block_output = None
        injection = None
        last_layer = None
        if self.start_layer < self.end_layer:
            self._start_layer_ple_prefetch(
                self.layers[self.start_layer],
                input_ids,
                query_start_loc,
                ngram_context,
            )
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if layer_idx + 1 < self.end_layer:
                self._start_layer_ple_prefetch(
                    self.layers[layer_idx + 1],
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed
            if (layer_idx + 1) in self.aux_hidden_state_layers:
                aux_hidden_states.append(
                    self._aux_hidden_state(
                        layer, hidden_states, block_output, injection
                    )
                )

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                # Gather LM-head and MTP states together when both are needed.
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if self.aux_hidden_state_layers:
            if self.use_hc_sequence_parallel and aux_hidden_states:
                hidden_size = self.config.hidden_size
                packed_aux = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))[
                    :full_num_tokens
                ]
                aux_hidden_states = list(packed_aux.split(hidden_size, dim=-1))
            return sample_hidden_states, remote_aux + aux_hidden_states
        return sample_hidden_states

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # Under HC-SP the relayed taps would be row-sharded; only the last
        # stage's own taps are gathered, so refuse the combination.
        if layers and self.use_hc_sequence_parallel and get_pp_group().world_size > 1:
            raise NotImplementedError(
                "Qwen4Exp aux hidden-state capture does not support HC sequence "
                "parallel together with pipeline parallel"
            )
        super()._set_aux_hidden_state_layers(layers)

    def _aux_hidden_state(
        self,
        layer: "Qwen4ExpDecoderLayer",
        hidden_states: torch.Tensor,
        block_output: torch.Tensor | None,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        """One DFlash2 tap: the completed multi-stream layer output, mean over
        the hc_count streams -> [T, hidden_size].

        The pending combine is computed as a side value; the forward keeps its
        delayed-combine tuple, so target numerics do not change.
        """
        if block_output is not None:
            hidden_states = layer.mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return hidden_states.unflatten(
            -1, (self.config.hc_count, self.config.hidden_size)
        ).mean(dim=-2)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            enabled=self.is_fused_shared_expert_enabled,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        # The final HC mixer only exists on the last PP rank; earlier ranks
        # must drop its checkpoint weights instead of failing to place them.
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsEagle3,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
    SupportsReplaySSM,
):
    packed_modules_mapping = {
        # Port of vllm#62318: the QSA
        # indexer is not listed: quant configs read this mapping before the
        # model is built, and `Qwen4ExpQSAAttention` fuses
        # `indexer.index_qk_proj` into `qkv_proj` only when it is quantized
        # like q/k/v.
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert_graph_profile_is_executable(vllm_config, role="target")
        assert_ple_mode(vllm_config, role="target")
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config

        # Port of vllm#62318: packed_modules_mapping never lists the indexer
        # projection; QSA fuses it into qkv_proj itself (qsa.py) only without
        # LoRA and with a matching quant method.
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # has_compiled_submodule() (vllm/v1/worker/gpu/cudagraph_utils.py) is what
        # capture actually tests; check the same property here.
        assert_compiled_submodule(self.model, vllm_config, role="target")
        # PP ownership: logits are computed on the last stage only.
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        if self.model_config.dtype == torch.bfloat16:
            # Precompile the fused HC down+SiLU kernels for every CUDA-graph
            # capture size in the fused dispatch range, so no CuTe-DSL JIT
            # happens during graph capture.
            request_hc_down_silu_warmup(
                vllm_config.compilation_config.cudagraph_capture_sizes or (),
                self.config.hc_lowrank,
                self.config.hc_count,
                self.config.hidden_size * self.config.hc_count,
            )

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def _uses_gdn_recoverssm(cls, vllm_config: VllmConfig) -> bool:
        """One predicate for the replay record's shape AND dtype (they must
        agree for the MambaSpec)."""
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        from vllm.model_executor.layers.mamba.recoverssm_utils import uses_recoverssm

        return uses_recoverssm(vllm_config.cache_config, num_spec or 0)

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        dtypes: tuple[torch.dtype, ...] = (
            MambaStateDtypeCalculator.gated_delta_net_state_dtype(
                vllm_config.model_config.dtype,
                vllm_config.cache_config.mamba_cache_dtype,
                vllm_config.cache_config.mamba_ssm_cache_dtype,
            )
        )
        if cls._uses_gdn_recoverssm(vllm_config):  # replay record, fp32
            dtypes = (*dtypes, torch.float32)
        return dtypes

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )
        if cls._uses_gdn_recoverssm(
            vllm_config
        ):  # replay record [HV, spec_query_len, V + K + 1]
            shapes = (
                *shapes,
                (
                    hf_config.linear_num_value_heads // tp_size,
                    num_spec + 1,
                    hf_config.linear_value_head_dim + hf_config.linear_key_head_dim + 1,
                ),
            )
        return shapes

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        # Absent PLE needs neither its config nor its state.
        specs = (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),

        )

        if not getattr(vllm_config.model_config.hf_text_config, "ple_layer_ids", None):
            return specs
        return (*specs, MambaSpec(
            shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
            dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
            block_size=-1,
            tp_replicated=True,
        ))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _maybe_load_qsa_static_kv_scales(self)
        return loaded

    def process_weights_after_loading(self) -> None:
        self.model.attach_loop_adapters_and_load()

    def reload_loop_adapters(self, ckpt_path: str) -> dict[str, int]:
        self.model.attach_loop_adapters_and_load()
        return load_loop_checkpoint(self.model, ckpt_path)

    def set_loop_cd_omega(self, omega: float) -> None:
        set_loop_cd_omega(self, omega)


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    SupportsHCSP,
    Qwen4ExpMixtureOfExperts,
    SupportsReplaySSM,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "qkv_proj": Qwen4ExpForCausalLM.packed_modules_mapping["qkv_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config

        # Port of vllm#62318: packed_modules_mapping never lists the indexer
        # projection; QSA fuses it into qkv_proj itself (qsa.py) only without
        # LoRA and with a matching quant method.
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        self._owns_vision_tower = (
            not self.language_model_only and get_pp_group().is_first_rank
        )
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        elif not self._owns_vision_tower:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        # No deepstack buffers on later PP ranks of a
        # language-only model
        if (
            not get_pp_group().is_first_rank
            and not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _maybe_load_qsa_static_kv_scales(self)
        return loaded

    def process_weights_after_loading(self) -> None:
        self.language_model.model.attach_loop_adapters_and_load()

    def reload_loop_adapters(self, ckpt_path: str) -> dict[str, int]:
        self.language_model.model.attach_loop_adapters_and_load()
        return load_loop_checkpoint(self.language_model.model, ckpt_path)

    def set_loop_cd_omega(self, omega: float) -> None:
        set_loop_cd_omega(self, omega)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(  # type: ignore[override]
        cls,
        vllm_config: VllmConfig,
    ) -> MambaStateShapes:
        # GDN RecoverSSM adds a third state (the replay record) to Qwen3.5's two.
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
