import math
from copy import deepcopy
from functools import cache
from typing import Literal

from configs_hydra.dataclasses_hydra.arch import (
    PrecisionType,
    get_required_peak_flops,
)
from configs_hydra.dataclasses_hydra.benchmark import BenchmarkConfig, EnvMode
from omegaconf import DictConfig

from .base import ConstraintRule, RuleResult


class GradientAccummulationStepsValidityRule(ConstraintRule):
    """COnfiguration profile cannot run because framework lack of execution environment support"""

    @property
    def rule_name(
        self,
    ):
        return "gradient_accummulation_steps_validity"

    @classmethod
    def is_power_of_two(cls, n: int):
        return n > 0 and (n & (n - 1)) == 0

    def check(self, c: BenchmarkConfig) -> RuleResult:

        if c.model.training.grad_accum < 1 and not self.is_power_of_two(
            c.model.training.grad_accum
        ):
            return RuleResult(
                False,
                self.rule_name,
                f"Incorrect Gradient Accumulation Steps = {c.model.training.grad_accum}",
            )
        return RuleResult(
            True,
            self.rule_name,
        )


class ExecutionEnvironmentValidityRule(ConstraintRule):
    """COnfiguration profile cannot run because framework lack of execution environment support"""

    @property
    def rule_name(
        self,
    ):
        return "execution_env_validity_check"

    def check(self, c: BenchmarkConfig) -> RuleResult:
        if (
            c.machine.runtime_env_mode == EnvMode.venv
            and c.framework.python_environment is None
        ):
            return RuleResult(
                False,
                self.rule_name,
                f"Framework {c.framework.name} doesn't have any value for 'c.framework.python_environment: {c.framework.python_environment}'!",
            )

        if (
            c.machine.env == EnvMode.singularity
            and c.framework.singularity_container is None
        ):
            return RuleResult(
                False,
                self.rule_name,
                f"Framework {c.framework.name} doesn't have any value for 'c.framework.singularity_container: {c.framework.singularity_container}'!",
            )
        return RuleResult(
            True,
            "execution_env_validity_check",
        )


class PrecisionSupportedByArchRule(ConstraintRule):
    """Precision needs hardware support: skip it if the GPU's theoretical peak for it is 0 (e.g. fp8 on A100)."""

    # precision -> theoretical-peak fields that must all be > 0
    REQUIRED_PEAKS = get_required_peak_flops()

    def check(self, c: BenchmarkConfig) -> RuleResult:
        precision = c.model.training.precision
        for field in self.REQUIRED_PEAKS.get(PrecisionType(precision), ()):
            peak_flops = c.arch.gpu[field]
            if peak_flops is None:
                return RuleResult(
                    False,
                    "precision_supported_by_arch",
                    f"Precision '{precision}' not supported by {c.arch.gpu.name}: {field} is {peak_flops}",
                )
            if peak_flops <= 0:
                return RuleResult(
                    False,
                    "precision_supported_by_arch",
                    f"Precision '{precision}' not supported by {c.arch.gpu.name}: {field}={peak_flops} <= 0",
                )
        return RuleResult(True, "precision_supported_by_arch")


class ParallelismGPUFloor(ConstraintRule):
    """ZeRO/FSDP/DDP require >1 GPU. 'none' requires exactly 1."""

    def check(self, c: BenchmarkConfig) -> RuleResult:
        if c.framework.megatron_parallelism:
            _check = RuleResult(
                False, "parallelism_gpu_floor", "Default fail! Check code for bug!"
            )
            for p, min_max in c.framework.parallelism.items():
                _c = deepcopy(c)
                _c.framework.parallelism = {p: min_max}
                _check = self._check(_c)
                if not _check.passed:
                    return _check
            return _check
        return self._check(c)

    def _check(self, c: BenchmarkConfig) -> RuleResult:
        gpus = c.slurm.sbatch.nodes * c.slurm.sbatch.gpus_per_node

        _p = list(c.framework.parallelism.keys())
        if len(_p) > 1:
            raise Exception(
                f"Fuction ParallelismGPUFloor.check() received List instead of Dict for cfg.framework.parallelism: '{c.framework.parallelism}'"
            )
        p = c.framework.parallelism[_p[0]]

        min_gpus = p.min_gpus
        max_gpus = p.max_gpus if p.max_gpus else 1024
        if gpus < min_gpus:
            return RuleResult(
                False,
                "parallelism_gpu_floor",
                f"{p} needs ≥{min_gpus} GPUs, got {gpus}",
            )
        if gpus > max_gpus:
            return RuleResult(
                False,
                "parallelism_gpu_ceiling",
                f"{p} needs ≤{max_gpus} GPUs, got {gpus}",
            )
        return RuleResult(True, "parallelism_gpu_floor")


class FrameworkParallelismValidityRule(ConstraintRule):
    """ZeRO/FSDP/DDP require >1 GPU. 'none' requires exactly 1."""

    @property
    def rule_name(
        self,
    ):
        return "framework_parallelism_validity_check"

    def check(self, c: BenchmarkConfig) -> RuleResult:
        if c.framework.megatron_parallelism:
            supported_parallelisms, framework_parallelism = (
                c.model.megatron_parallelism_supported,
                list(c.framework.parallelism.keys()),
            )
            for supported_parallelism in supported_parallelisms:
                # print(f"{framework_parallelism} ~  {supported_parallelisms}")
                if supported_parallelism not in framework_parallelism:
                    return RuleResult(
                        False,
                        self.rule_name,
                        f"Parallelism '{framework_parallelism}' is invalid for framework '{c.framework.name}'! Skipping...",
                    )
            return RuleResult(True, "parallelism_gpu_floor")
        return self._check(c)

    def _check(self, c: DictConfig) -> RuleResult:
        supported_parallelisms, framework_parallelism = (
            c.model.parallelism_supported,
            list(c.framework.parallelism.keys())[0],
        )
        if framework_parallelism not in supported_parallelisms:
            return RuleResult(
                False,
                self.rule_name,
                f"Parallelism '{framework_parallelism}' is invalid for framework '{c.framework.name}'! Skipping...",
            )
        return RuleResult(True, "parallelism_gpu_floor")


BYTES_PER_PARAM = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "bf16_fp8": 2,
    "fp16_fp8": 2,
    "fp8": 1,
}
# Adam-moment bytes per parameter (exp_avg + exp_avg_sq). Mixed-precision
# training additionally keeps an fp32 master copy of every parameter — see
# optimizer_bytes_per_param().
OPTIMIZER_BYTES = {"adamw": 8, "adam": 8, "sgd": 0, "adafactor": 4}
MAX_GPUS_SCALE = 256


def optimizer_bytes_per_param(optimizer: str, precision: str) -> int:
    """Total optimizer-state bytes per parameter for `precision` training.

    Megatron's distributed optimizer keeps, per parameter, an fp32 master
    copy plus the two Adam moments. The master copy is allocated whenever
    `use_precision_aware_optimizer` is off — the default, and what the
    benchmark scripts use — verified in
    megatron/core/optimizer/distrib_optimizer.py ("Generate main param":
    `shard_main_param = shard_model_param.clone().float()`; only the
    precision-aware branch skips it). Pure fp32 training reuses the params
    as master weights, so only the moments are stored.
    """
    master = 0 if precision == "fp32" else 4
    return OPTIMIZER_BYTES.get(optimizer, 8) + master


# Per-component memory divisors for the single-axis (DDP/FSDP/ZeRO) schemes:
# each entry maps a sharding size n to (params_divisor, gradients_divisor,
# optimizer_divisor).
# NOTE: activations are NOT divided by n — every rank runs the full
# micro-batch forward/backward and holds its own activation buffers, so
# activation memory is independent of the sharding size. (The legacy
# PARALLELISM_DIVISOR lumped activations into M_total and divided everything,
# which under-estimated memory at large batch sizes / long sequences.)
STATE_DIVISORS = {
    # M = params + gradients + optimizer states + activations;
    # optimizer_bytes_per_param totals 16 B/param in both fp32 (4+4+8)
    # and mixed precision (2+2+12).
    "none": lambda n: (1, 1, 1),
    "ddp": lambda n: (1, 1, 1),
    # Zero 1 shards only optimizer states
    "zero1": lambda n: (1, 1, n),
    # Zero 2 shards gradients and optimizer states
    "zero2": lambda n: (1, n, n),
    # Zero 3 / FSDP shard params, gradients and optimizer states
    "zero3": lambda n: (n, n, n),
    "fsdp": lambda n: (n, n, n),
}


def state_memory_per_gpu(
    parallelism: str,
    n: int,
    m_params: float,
    m_gradients: float,
    m_optimizer: float,
    m_activations: float,
) -> float:
    """Per-GPU model-state memory when `n` GPUs cooperate under `parallelism`."""
    d_params, d_grads, d_opt = STATE_DIVISORS.get(parallelism, lambda n: (1, 1, 1))(n)
    return (
        m_params / d_params
        + m_gradients / d_grads
        + m_optimizer / d_opt
        + m_activations
    )


def _cfg_get(node, key, default=None):
    """Read `key` off a DictConfig-or-plain-object node without blowing up
    if it isn't present (OmegaConf's `.get` and plain attribute access both
    show up in this codebase, so support either)."""
    if node is None:
        return default
    if hasattr(node, "get"):
        val = node.get(key, default)
        return default if val is None else val
    return getattr(node, key, default)


def megatron_divisors(
    combo: dict[str, int],
    arch_type: Literal["dense", "moe"],
    use_distributed_optimizer: bool = True,
    expert_ratio: float = 0.80,
) -> dict[str, float]:
    """Per-component memory divisors to compute single-GPU memory footprint.

    Divisor definition:
        single_gpu_memory_component = total_model_component_memory / divisor

    Args:
        combo: Parallelism configuration dict containing any subset of:
               {"tp", "pp", "cp", "dp", "ep", "sp"}
        arch_type: "dense" or "moe"
        use_distributed_optimizer: Megatron's --use-distributed-optimizer (ZeRO-1).
        expert_ratio: For MoE models, the fraction of total parameters that reside
                      inside expert layers (default 0.80 = 80% expert, 20% dense).

    Returns:
        Dict of memory divisors per component: params, gradients, optimizer, activations.
    """
    tp = combo.get("tp", 1)
    pp = combo.get("pp", 1)
    cp = combo.get("cp", 1)
    dp = combo.get("dp", 1)
    sp = combo.get("sp", 1)
    ep = combo.get("ep", 1)

    # ---------------------------------------------------------------------
    # 1. PARAMETERS & GRADIENTS
    # ---------------------------------------------------------------------
    # Dense parameters shard across TP (intra-layer) and PP (inter-layer)
    dense_param_divisor = max(tp * pp, 1)

    if arch_type == "moe":
        #########################################################################
        # ToDo: Introduc'e paramenter field 'expert_ratio' in model config      #
        #       Or calculate it using a combination of model field/properties   #
        #########################################################################

        # Expert parameters shard across TP, PP, AND EP
        expert_param_divisor = max(tp * pp * ep, 1)

        # Weighted Harmonic Mean to find the exact effective divisor
        # across the composite (Dense + MoE) model footprint
        param_grad_divisor = 1.0 / (
            ((1.0 - expert_ratio) / dense_param_divisor)
            + (expert_ratio / expert_param_divisor)
        )
    else:
        param_grad_divisor = float(dense_param_divisor)

    # ---------------------------------------------------------------------
    # 2. OPTIMIZER STATES
    # ---------------------------------------------------------------------
    if use_distributed_optimizer:
        # ZeRO-1 shards optimizer states across DP and CP ranks.
        # Dense Optim Divisor  = tp * pp * (dp * cp)
        # Expert Optim Divisor = (tp * pp * ep) * ((dp / ep) * cp) = tp * pp * dp * cp
        # Because both evaluate to (tp * pp * dp * cp), the optimizer divisor is exact!
        optim_divisor = max(tp * pp * dp * cp, 1)
    else:
        # Without Distributed Optimizer, optimizer states mirror parameters
        optim_divisor = param_grad_divisor

    # ---------------------------------------------------------------------
    # 3. ACTIVATIONS
    # ---------------------------------------------------------------------
    # Sequence parallelism (sp) or Tensor parallelism (tp) shards sequence activations.
    # Context parallelism (cp) further chunks sequence length across CP ranks.
    act_tp_sp = max(tp, sp)
    activation_divisor = max(act_tp_sp * cp, 1)

    return {
        "params": float(param_grad_divisor),
        "gradients": float(param_grad_divisor),
        "optimizer": float(optim_divisor),
        "activations": float(activation_divisor),
    }


class MinNodesMemoryRule(ConstraintRule):
    SAFETY_MARGIN = 0.85
    # Megatron/NeMo allocates additional buffers for distributed execution,
    # compilation, and temporary collectives beyond the model estimate.
    MEGATRON_SAFETY_MARGIN = 0.70
    # Fixed per-GPU runtime overhead invisible to the static model: CUDA
    # context, NCCL communicator/proxy buffers, cuBLAS workspaces, and
    # allocator reserved-but-uncommitted slack. NVML-measured peaks include
    PER_GPU_OVERHEAD = 8e9

    def check(self, c: DictConfig) -> RuleResult:

        if c.framework.megatron_parallelism:
            actual_gpus = c.arch.node.gpus_per_node * c.slurm.sbatch.nodes
            parallelism = c.framework.megatron_parallelism
            combo = {
                axis: getattr(parallelism, axis)
                for axis in ("tp", "pp", "cp", "dp", "ep")
                if axis in c.model.megatron_parallelism_supported
            }
            combo_gpus = math.prod(combo.values())
            if combo_gpus == actual_gpus:
                breakdown = self._megatron_combo_memory(c, combo)
                if breakdown["per_gpu"] > breakdown["gpu_usable"]:
                    return RuleResult(
                        False,
                        "min_nodes_memory",
                        f"Requested Megatron tiling {combo} needs ~{breakdown['per_gpu_gb']} GB per GPU; "
                        f"usable memory is ~{breakdown['gpu_usable_gb']} GB. "
                        f"Breakdown: {breakdown}",
                    )
                return RuleResult(True, "min_nodes_memory", str(breakdown))

        min_gpus, breakdown = self._min_gpus_required(c)
        if min_gpus == -1:
            return RuleResult(
                False,
                "min_nodes_memory",
                f"Model needs ~{breakdown['total_gb']} GB total or ~{breakdown.get('per_gpu_gb')} GB per gpu; "
                f"no feasible config found up to {self._gpu_candidates(c.arch.node.gpus_per_node)[-1]} GPUs",
            )

        actual_gpus = c.arch.node.gpus_per_node * c.slurm.sbatch.nodes
        if actual_gpus < min_gpus:
            min_nodes = math.ceil(min_gpus / c.arch.node.gpus_per_node)
            return RuleResult(
                False,
                "min_nodes_memory",
                f"{c.model.name} needs ≥{min_gpus} GPUs / ≥{min_nodes} nodes. \n"
                f"{breakdown}",
            )
        return RuleResult(True, "min_nodes_memory", str(breakdown))

    def _megatron_combo_memory(self, c: DictConfig, combo: dict[str, int]) -> dict:
        """Estimate memory for the exact Megatron tiling being submitted."""
        arch_type = c.model.architecture_type
        precision = c.model.training.precision
        optimizer = _cfg_get(c.model.training, "optimizer", "adamw")
        bpp = BYTES_PER_PARAM[precision]
        opt_bytes = optimizer_bytes_per_param(optimizer, precision)
        safety_margin = (
            self.MEGATRON_SAFETY_MARGIN
            if c.framework.megatron_parallelism
            else self.SAFETY_MARGIN
        )
        gpu_vram = c.arch.gpu.vram_gb * 1e9 * safety_margin

        if arch_type == "moe":
            params = c.model.total_params_billions * 1e9
            compute_params = c.model.active_params_billions * 1e9
        else:
            params = c.model.total_params_billions * 1e9
            compute_params = params

        m_params = params * bpp
        m_gradients = compute_params * bpp
        m_optimizer = compute_params * opt_bytes
        divisors = megatron_divisors(
            combo,
            arch_type,
            bool(_cfg_get(c.model.training, "use_distributed_optimizer", True)),
        )
        layers_per_stage = math.ceil(c.model.num_layers / combo["pp"])
        # Activation sharding (TP/SP/CP) is applied inside _activation_memory.
        # megatron_divisors()["activations"] is deliberately not used here: it
        # divides by TP even without sequence parallelism, which under-counts
        # the checkpointed residual stream (replicated across TP ranks when
        # sp is off).
        sp_enabled = bool(_cfg_get(c.framework.megatron_parallelism, "sp", False))
        activations = self._activation_memory(
            c,
            arch_type,
            c.model.training.batch_size,
            c.model.training.max_model_length,
            bpp,
            num_layers_override=layers_per_stage,
            tp=combo.get("tp", 1),
            sp=sp_enabled,
            cp=combo.get("cp", 1),
        )
        per_gpu = (
            m_params / divisors["params"]
            + m_gradients / divisors["gradients"]
            + m_optimizer / divisors["optimizer"]
            + activations
            + self.PER_GPU_OVERHEAD
        )
        return {
            "params_gb": round(m_params / divisors["params"] / 1e9, 2),
            "gradients_gb": round(m_gradients / divisors["gradients"] / 1e9, 2),
            "optimizer_gb": round(m_optimizer / divisors["optimizer"] / 1e9, 2),
            "activations_gb": round(activations / 1e9, 2),
            "overhead_gb": round(self.PER_GPU_OVERHEAD / 1e9, 2),
            "per_gpu_gb": round(per_gpu / 1e9, 2),
            "gpu_usable_gb": round(gpu_vram / 1e9, 2),
            "per_gpu": per_gpu,
            "gpu_usable": gpu_vram,
            "combo": combo,
        }

    def _min_nodes_required(self, c: BenchmarkConfig) -> int:
        min_gpus, _ = self._min_gpus_required(c)
        return math.ceil(min_gpus / c.arch.node.gpus_per_node)

    def _min_gpus_required(self, c: BenchmarkConfig) -> tuple[int, dict]:

        arch_type = c.model.architecture_type
        precision = c.model.training.precision
        optimizer = c.model.training.get("optimizer", "adamw")

        gpu_vram = c.arch.gpu.vram_gb * 1e9 * self.MEGATRON_SAFETY_MARGIN

        bpp = BYTES_PER_PARAM[precision]
        opt_bytes = optimizer_bytes_per_param(optimizer, precision)

        # ── parameter memory ──────────────────────────────────────────
        # MoE: ALL experts must be in VRAM even though only top-k run
        # Dense / GQA: straightforward
        if arch_type == "moe":
            P_vram = c.model.total_params_billions * 1e9  # full weight load
            P_compute = c.model.active_params_billions * 1e9  # for grad/optim
        else:
            P_vram = c.model.total_params_billions * 1e9
            P_compute = P_vram

        M_params = P_vram * bpp
        M_gradients = P_compute * bpp  # grads only for active params in MoE
        M_optimizer = P_compute * opt_bytes  # optimizer states for active params

        if c.framework.megatron_parallelism:
            return self._min_gpus_required_megatron(
                c=c,
                bpp=bpp,
                M_params=M_params,
                M_gradients=M_gradients,
                M_optimizer=M_optimizer,
                gpu_vram=gpu_vram,
            )

        batch = c.model.training.batch_size
        seq_len = c.model.training.max_model_length
        gpus_per_node = c.arch.node.gpus_per_node

        # ── single-axis path (none/ddp/fsdp/zero*), unchanged ─────────
        M_activations = self._activation_memory(c, arch_type, batch, seq_len, bpp)
        M_total = M_params + M_gradients + M_optimizer + M_activations

        assert isinstance(c.framework.parallelism, DictConfig) and (
            len(c.framework.parallelism) == 1
        ), (
            f"c.framework.parallelism is expected to be dict of length 1, instead received: {c.framework.parallelism}"
        )
        parallelism = list(c.framework.parallelism.keys())[0]

        per_gpu = n = -1
        for n in self._gpu_candidates(gpus_per_node):
            per_gpu = state_memory_per_gpu(
                parallelism, n, M_params, M_gradients, M_optimizer, M_activations
            )
            if per_gpu <= gpu_vram:
                return n, {
                    "params_gb": round(M_params / 1e9, 2),
                    "gradients_gb": round(M_gradients / 1e9, 2),
                    "optimizer_gb": round(M_optimizer / 1e9, 2),
                    "activations_gb": round(M_activations / 1e9, 2),
                    "total_gb": round(M_total / 1e9, 2),
                    "per_gpu_gb": round(per_gpu / 1e9, 2),
                    "gpu_usable_gb": round(gpu_vram / 1e9, 2),
                    "min_gpus": n,
                    "arch_type": arch_type,
                }

        return -1, {
            "params_gb": round(M_params / 1e9, 2),
            "gradients_gb": round(M_gradients / 1e9, 2),
            "optimizer_gb": round(M_optimizer / 1e9, 2),
            "activations_gb": round(M_activations / 1e9, 2),
            "total_gb": round(M_total / 1e9, 2),
            "per_gpu_gb": round(per_gpu / 1e9, 2),
            "gpu_usable_gb": round(gpu_vram / 1e9, 2),
            "min_gpus": n,
            "arch_type": arch_type,
        }

    def compute_shard_group(
        self, c: BenchmarkConfig, world_gpus: int
    ) -> tuple[int, int, dict]:
        """Decide the sharding group size for one data-parallel copy.

        "Shard to fit, replicate to fill": S is the smallest node-aligned shard
        group that holds the full model state (per current batch/seq/precision),
        and the rest of the world runs as data-parallel replicas: R = W / S.
        Shard groups of size <= gpus_per_node stay on the intra-node fabric.

        An explicit `model.shard_group_size` overrides the automatic sizing
        (it must divide the world and still fit in memory).

        Returns (shard_group_size, dp_replicas, breakdown).
        """
        s_min, breakdown = self._min_gpus_required(c)

        override = _cfg_get(c.model, "shard_group_size", None)
        if override:
            if world_gpus % override != 0:
                raise ValueError(
                    f"model.shard_group_size={override} does not divide "
                    f"world_gpus={world_gpus}"
                )
            if s_min > 0 and override < s_min:
                raise ValueError(
                    f"model.shard_group_size={override} is below the memory "
                    f"minimum of {s_min} GPUs for this combo; breakdown: {breakdown}"
                )
            breakdown = {
                **breakdown,
                "shard_group_size": override,
                "dp_replicas": world_gpus // override,
                "shard_override": True,
            }
            return override, world_gpus // override, breakdown

        if s_min <= 0:
            # Model cannot fit even at the largest candidate — fall back to
            # sharding the whole world (the memory rule still rejects the
            # step if it is infeasible).
            return world_gpus, 1, breakdown

        shard = next(
            (s for s in self._shard_candidates(world_gpus) if s >= s_min),
            world_gpus,
        )
        breakdown = {
            **breakdown,
            "shard_group_size": shard,
            "dp_replicas": world_gpus // shard,
        }
        return shard, world_gpus // shard, breakdown

    @staticmethod
    def _shard_candidates(world_gpus: int) -> list[int]:
        """Power-of-two shard sizes that tile the world.

        Sizes <= gpus_per_node keep the shard group (sub-)intra-node, i.e. on
        the NVLink fabric; larger sizes span whole nodes."""
        candidates, n = [], 1
        while n <= world_gpus:
            if world_gpus % n == 0:
                candidates.append(n)
            n *= 2
        return candidates

    def _min_gpus_required_megatron(
        self,
        c: BenchmarkConfig,
        bpp: int,
        M_params: float,
        M_gradients: float,
        M_optimizer: float,
        gpu_vram: float,
    ) -> tuple[int, dict]:
        """Search node counts, and within each node count every valid
        (tp, pp, cp, dp) tiling of the cluster, picking the smallest total
        GPU count for which *some* tiling fits in VRAM (and among tilings
        at that GPU count, the one that uses the least memory per GPU)."""
        gpus_per_node = c.arch.node.gpus_per_node
        arch_type = c.model.architecture_type
        batch = c.model.training.batch_size
        seq_len = c.model.training.max_model_length

        megatron_parallelisms = c.model.megatron_parallelism_supported

        assert "pp" in megatron_parallelisms, (
            f"Megatron parallelism axis 'pp' not found in model.megatron_parallelism_supported {megatron_parallelisms}"
        )
        use_dist_optim = bool(
            _cfg_get(c.model.training, "use_distributed_optimizer", True)
        )

        # Optional fixed dimensions from config — if the user pinned tp/pp/cp
        # explicitly, only consider tilings that match.

        num_layers = getattr(c.model, "num_layers", None)

        best_infeasible_breakdown = None

        # Iterate over candidate nodes based on gpus_per_node of system
        for nnodes in self._nodes_candidates(gpus_per_node):
            total_gpus = nnodes * gpus_per_node
            # Get all possible megatron parallelism combos based on nnodes
            combos = megatron_parallelism_combos(
                gpus_per_node,
                nnodes,
                megatron_parallelisms,
                allowed={
                    k: list(v)
                    for k, v in (
                        _cfg_get(c.model, "megatron_parallelism_allowed", None) or {}
                    ).items()
                },
            )

            best_for_this_gpu_count = None  # dict with lowest per_gpu memory

            for combo in combos:
                divisors = megatron_divisors(combo, arch_type, use_dist_optim)
                layers_per_stage = (
                    math.ceil(num_layers / combo["pp"]) if num_layers else None
                )
                # sp-aware activation sharding inside _activation_memory (see
                # _megatron_combo_memory for rationale).
                M_activations_per_gpu = self._activation_memory(
                    c,
                    arch_type,
                    batch,
                    seq_len,
                    bpp,
                    num_layers_override=layers_per_stage,
                    tp=combo.get("tp", 1),
                    sp=bool(combo.get("sp", False)),
                    cp=combo.get("cp", 1),
                )

                per_gpu = (
                    M_params / divisors["params"]
                    + M_gradients / divisors["gradients"]
                    + M_optimizer / divisors["optimizer"]
                    + M_activations_per_gpu
                    + self.PER_GPU_OVERHEAD
                )

                if (
                    best_for_this_gpu_count is None
                    or per_gpu < best_for_this_gpu_count["per_gpu"]
                ):
                    best_for_this_gpu_count = {
                        "per_gpu": per_gpu,
                        "activations": M_activations_per_gpu,
                        "combo": combo,
                    }

            if best_for_this_gpu_count is None:
                continue  # no valid tp/pp/cp/dp tiling for this node count

            per_gpu = best_for_this_gpu_count["per_gpu"]
            combo = best_for_this_gpu_count["combo"]
            breakdown = {
                "params_gb": round(M_params / 1e9, 2),
                "gradients_gb": round(M_gradients / 1e9, 2),
                "optimizer_gb": round(M_optimizer / 1e9, 2),
                "activations_gb": round(
                    best_for_this_gpu_count["activations"] / 1e9, 2
                ),
                "overhead_gb": round(self.PER_GPU_OVERHEAD / 1e9, 2),
                "total_gb": round(
                    (
                        M_params
                        + M_gradients
                        + M_optimizer
                        + best_for_this_gpu_count["activations"]
                    )
                    / 1e9,
                    2,
                ),
                "per_gpu_gb": round(per_gpu / 1e9, 2),
                "gpu_usable_gb": round(gpu_vram / 1e9, 2),
                "min_gpus": total_gpus,
                "arch_type": arch_type,
                "tp": combo.get("tp", None),
                "pp": combo.get("pp", None),
                "cp": combo.get("cp", None),
                "dp": combo.get("dp", None),
                "ep": combo.get("ep", None),
                "sp": combo.get("sp", None),
                "use_distributed_optimizer": use_dist_optim,
            }

            if per_gpu <= gpu_vram:
                return total_gpus, breakdown

            # keep the closest-fitting infeasible result around in case we
            # exhaust every node candidate, so the failure message is useful
            best_infeasible_breakdown = breakdown

        return -1, best_infeasible_breakdown or {
            "total_gb": round((M_params + M_gradients + M_optimizer) / 1e9, 2),
            "per_gpu_gb": None,
            "gpu_usable_gb": round(gpu_vram / 1e9, 2),
            "min_gpus": -1,
            "arch_type": arch_type,
            "note": "no feasible tp/pp/cp/dp tiling found for any candidate node count",
        }

    def _activation_memory(
        self,
        c,
        arch_type,
        batch,
        seq_len,
        bpp,
        num_layers_override: int | None = None,
        tp: int = 1,
        sp: bool = False,
        cp: int = 1,
    ) -> int:
        """Per-GPU activation memory for one pipeline stage.

        `tp`/`sp`/`cp` describe the Megatron tiling the activations are
        computed for; the defaults (1/False/1) leave them unsharded, which
        is correct for the single-axis schemes (DDP/FSDP/ZeRO) where every
        rank runs the full micro-batch.
        """
        m = c.model
        use_grad_checkpointing = m.training.get("gradient_checkpointing", True)
        attention = str(m.training.get("attention_mechanism", "") or "").lower()
        # Flash-attention kernels never materialize the s×s QK^T score matrix.
        flash = "flash" in attention

        if not (hasattr(m, "num_layers") and hasattr(m, "hidden_dim")):
            # fallback: empirical ~1 GB per billion active params per batch item
            P_active = m.get("active_params_billions", m.params_billions)
            return int(P_active * 1e9 * batch * 0.1)

        # `num_layers_override` lets callers pass the layer count for a
        # single pipeline stage (ceil(total_layers / pp)) instead of the
        # model's full depth, so PP's reduction in activation memory is
        # reflected without changing the base single-GPU calculation.
        L = num_layers_override if num_layers_override is not None else m.num_layers
        H = m.hidden_dim
        FFN = m.get("ffn_intermediate_dim", 4 * H)

        # attention activations — GQA reduces KV side
        n_q = m.num_attention_heads
        n_kv = m.get("num_kv_heads", n_q)  # = n_q for MHA, < n_q for GQA/MQA
        head_dim = H // n_q

        M_attn_scores = 0 if flash else batch * n_q * seq_len * seq_len * bpp
        M_kv_cache = batch * n_kv * seq_len * head_dim * 2 * bpp  # K and V buffers

        # FFN activations
        if arch_type == "moe":
            # only top_k experts run per token, but all are loaded
            # activation buffer = top_k experts × FFN size
            top_k = m.get("top_k_experts", 2)
            M_ffn = batch * seq_len * FFN * top_k * bpp
        else:
            M_ffn = batch * seq_len * FFN * 2 * bpp  # gate + up projections

        M_per_layer = M_attn_scores + M_kv_cache + M_ffn

        # Sharding: CP splits the sequence everywhere; the per-layer interior
        # tensors (attention heads, FFN intermediate) are TP-split; the
        # residual stream — and therefore the checkpointed layer inputs — is
        # TP-split only under sequence parallelism.
        cp_div = max(cp, 1)
        interior_div = cp_div * max(tp, 1)
        residual_div = cp_div * (max(tp, 1) if sp else 1)

        if use_grad_checkpointing:
            # Megatron/NeMo full activation checkpointing stores each layer's
            # input (the residual stream, s×b×H) and recomputes the layer
            # interior on backward: L stored inputs + one layer's transient.
            M_stored = L * batch * seq_len * H * bpp / residual_div
            M_recompute = M_per_layer / interior_div
            return int(M_stored + M_recompute)

        return int(M_per_layer * L / interior_div)

    @staticmethod
    def _gpu_candidates(
        gpus_per_node: int, max_gpus_scale: int = MAX_GPUS_SCALE
    ) -> list[int]:
        candidates, n = [1], gpus_per_node
        while n <= max_gpus_scale:
            if n not in candidates:
                candidates.append(n)
            n *= 2
        return sorted(candidates)

    @staticmethod
    def _nodes_candidates(
        gpus_per_node: int, max_gpus_scale: int = MAX_GPUS_SCALE
    ) -> list[int]:

        candidates, n = [1], 2
        assert max_gpus_scale % gpus_per_node == 0, (
            "_nodes_candidates: max_gpus_scale must be multiple of gpus_per_node"
        )
        max_nodes_scale = max_gpus_scale / gpus_per_node
        while n <= max_nodes_scale:
            if n not in candidates:
                candidates.append(n)
            n *= 2
        return sorted(candidates)


# Registry — just add new rules here, no other changes needed
ALL_RULES = [
    ExecutionEnvironmentValidityRule(),
    PrecisionSupportedByArchRule(),
    ParallelismGPUFloor(),
    FrameworkParallelismValidityRule(),
    MinNodesMemoryRule(),
    GradientAccummulationStepsValidityRule(),
]


def validate(combo: DictConfig) -> list[RuleResult]:
    return [r.check(combo) for r in ALL_RULES]


def is_valid(combo: DictConfig) -> tuple[bool, list[RuleResult]]:
    checks = validate(combo)
    scores = [r.passed for r in checks]
    passed = all(scores)
    if passed:
        return passed, checks
    fails = [f for f, p in zip(checks, scores) if not p]
    return passed, fails


def megatron_parallelism_combos(
    gpus_per_node: int,
    nnodes: int,
    axes: list[str],
    allowed: dict[str, list[int]] | None = None,
) -> list[dict[str, int]]:
    """Return all valid parallelism combinations for given hardware and selected axes.

    Args:
        gpus_per_node: Number of GPUs per node.
        nnodes: Number of nodes.
        axes: List of target parallelism axes (e.g., ["tp", "pp", "cp", "dp", "ep", "sp"]).
        allowed: Optional {axis: [sizes]} restricting axes to the listed values. Such
            axes must be in `axes` and skip the default range limits for that axis.

    Rules & Constraints:
        - `sp` is a boolean flag (sequence parallelism on/off), NOT a multiplicative
          axis: it is excluded from the GPU product and can only be True if `tp > 1`.
        - Product of the multiplicative axes (any of tp/pp/cp/dp/ep present in
          `axes`) equals `total_gpus`. All axis values >= 1.
        - `tp <= gpus_per_node` (keep TP groups intra-node, where NVLink lives).
        - `pp <= nnodes` (if present in `axes`).
    """
    allowed = {k: set(v) for k, v in allowed.items() if v}

    unknown = [k for k in allowed if k not in axes or k == "sp"]
    assert not unknown, (
        f"megatron_parallelism_allowed axes {unknown} must be multiplicative axes "
        f"listed in megatron_parallelism_supported {axes}"
    )
    MAX_PP = nnodes
    MIN_TP = int(gpus_per_node / 2)
    MAX_TP = gpus_per_node
    MIN_EP = 2
    MAX_EP = gpus_per_node
    MAX_CP = 2
    EP_ENABLED = "ep" in axes
    # Remove duplicates while maintaining insertion order
    clean_axes = list(dict.fromkeys(axes))
    total_gpus = gpus_per_node * nnodes

    # sp is boolean: it does not participate in the GPU product
    has_sp = "sp" in clean_axes
    multiplicative_axes = [a for a in clean_axes if a != "sp"]

    def with_sp_variants(assignment: dict[str, int]) -> list[dict[str, int]]:
        """Expand a multiplicative-axes assignment into its valid sp variants."""
        base = {"nnodes": nnodes, **assignment}
        if not has_sp:
            return [base]
        variants = [{**base, "sp": False}]
        if assignment.get("tp", 1) > 1:
            variants.append({**base, "sp": True})
        return variants

    # Special Case: no multiplicative axes to tile (e.g. axes == ["sp"])
    if not multiplicative_axes:
        if total_gpus != 1:
            return []
        return with_sp_variants({})

    @cache
    def find_factor_tuples(target: int, count: int) -> list[tuple[int, ...]]:
        """Find all tuples of length `count` of positive integers multiplying to `target`."""
        if count == 1:
            return [(target,)]

        combos = []
        for factor in range(1, target + 1):
            if target % factor == 0:
                sub_tuples = find_factor_tuples(target // factor, count - 1)
                for st in sub_tuples:
                    combos.append((factor,) + st)
        return combos

    results: list[dict[str, int]] = []

    # Get all possible integer partitions for the multiplicative axes
    all_tuples = find_factor_tuples(total_gpus, len(multiplicative_axes))

    # Map and validate combinations against rules
    for combo in all_tuples:
        assignment = dict(zip(multiplicative_axes, combo))

        if any(assignment[k] not in v for k, v in allowed.items()):
            continue

        # Enforce TP constraint (TP stays intra-node)
        tp = assignment.get("tp", 1)
        pp = assignment.get("pp", 1)
        ep = assignment.get("ep", 1)
        cp = assignment.get("cp", 1)
        if tp < MIN_TP or tp > MAX_TP:
            continue

        # Enforce PP constraint
        if pp > MAX_PP:
            continue

        if cp > MAX_CP:
            continue

        if EP_ENABLED and (ep < MIN_EP or ep > MAX_EP):
            continue
        total_parallelism = tp * pp * cp
        if EP_ENABLED:
            total_parallelism *= ep

        if total_parallelism > gpus_per_node * nnodes:
            continue
        results.extend(with_sp_variants(assignment))

    return results
