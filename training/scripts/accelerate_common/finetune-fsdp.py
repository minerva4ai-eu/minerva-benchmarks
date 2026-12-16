import functools
import gc
import logging
import math
import os
import time

import torch
import torch.distributed as dist
from scripts.shared.args import construct_config, get_attn_implementation
from scripts.shared.args import get_fsdp_parser as get_parser
from scripts.shared.data import (
    collate_fn,
    get_train_eval_path,
    load_prepared_packed_dataset,
)
from scripts.shared.flops import mfu_callback_from_hf_config
from scripts.shared.gpu_monitor import start_gpu_monitor
from scripts.shared.hsdp import build_hsdp_mesh
from scripts.shared.logger import RankAdapter, setup_logging
from scripts.shared.utils import (
    is_main_process,
    save_error_summary,
    save_training_summary,
    setup_distributed,
)
from scripts.slurm.utils import load_config
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

# [REC 1] used to broadcast rank-0 weights to every rank / replica after fully_shard
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_model_state_dict,
)
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

rank, world_size, local_rank = setup_distributed()
config = load_config(get_parser().parse_args().yaml_file)
setup_logging(
    level=logging.INFO,
    cfg=config,
)

logger = logging.getLogger(f"MINERVA_BENCH.{__name__}")
logger_rank = RankAdapter(logger, {})

# [REC 5] step at which to re-check that DP replicas are still identical
# (set HSDP_VERIFY_STEP=0 to disable the in-training check)
HSDP_VERIFY_STEP = int(os.environ.get("HSDP_VERIFY_STEP", 3))


def load_model(model_path, dtype, attention_mechanism="default"):
    """
    dist.is_initialized() is already True by the time this runs (see setup_distributed
    above), and ACCELERATE_USE_FSDP / FSDP_CPU_RAM_EFFICIENT_LOADING are exported in the
    SLURM launch script. That means transformers' internal is_fsdp_enabled() check now
    correctly evaluates True, and from_pretrained will put non-loading ranks on the meta
    device automatically -- no need to hand-roll that logic here.

    NOTE: this means ONLY rank 0 holds real weights. wrap_fsdp() below is responsible
    for broadcasting them to all other ranks (and therefore to all HSDP replicas).
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        attn_implementation=get_attn_implementation(attention_mechanism),
        low_cpu_mem_usage=True,
    )
    return model


def get_transformer_layer_classes(model):
    """Resolve the actual decoder-layer class(es) generically via _no_split_modules,
    rather than relying on a hardcoded name lookup."""
    no_split = getattr(model, "_no_split_modules", None)
    if not no_split:
        raise ValueError(
            "Model has no `_no_split_modules`; set the layer class explicitly instead."
        )
    classes = set()
    for module in model.modules():
        if type(module).__name__ in no_split:
            classes.add(type(module))
    if not classes:
        raise ValueError(
            f"Could not find any modules matching {no_split} in the model."
        )
    return classes


def verify_replica_consistency(model, shard_size, tag, fail=False, rtol=1e-6):
    """[REC 5] Check that DP replicas hold identical parameter shards.

    Assumes a (replicate, shard) mesh laid out row-major, i.e. shard groups are
    contiguous ranks and shard index = rank % shard_size. Ranks with the same shard
    index (across replicas) must have identical local shards. Every rank must call
    this (it does an all_gather).
    """
    if not dist.is_initialized():
        return
    world = dist.get_world_size()
    if shard_size is None or shard_size >= world:
        return  # no replicas -> nothing to compare

    device = torch.cuda.current_device()
    checksum = torch.zeros(2, dtype=torch.float64, device=device)
    with torch.no_grad():
        for p in model.parameters():
            local = p.to_local() if hasattr(p, "to_local") else p
            local = local.detach().double()
            checksum[0] += local.sum()
            checksum[1] += local.abs().sum()

    gathered = [torch.zeros_like(checksum) for _ in range(world)]
    dist.all_gather(gathered, checksum)
    stacked = torch.stack(gathered)  # [world, 2]

    max_rel = 0.0
    for shard_idx in range(shard_size):
        group = stacked[shard_idx::shard_size]  # same shard, different replicas
        ref = group[0]
        diff = (group - ref).abs().max(dim=0).values
        rel = (diff / ref.abs().clamp_min(1e-12)).max().item()
        max_rel = max(max_rel, rel)

    ok = max_rel <= rtol
    if is_main_process(dist.get_rank()):
        msg = (
            f"HSDP replica check [{tag}]: max relative checksum diff across "
            f"replicas = {max_rel:.3e} -> {'OK' if ok else 'MISMATCH'}"
        )
        (logger.info if ok else logger.error)(msg)
    if not ok and fail:
        raise RuntimeError(
            f"HSDP replicas diverged at '{tag}' (max rel diff {max_rel:.3e})."
        )


def wrap_fsdp(
    model, dtype, v2: bool = True, max_comm_comp_overlap: bool = False, mesh=None
):

    layer_classes = get_transformer_layer_classes(model)
    logger.info(f"FSDP auto-wrap layer classes: {[c.__name__ for c in layer_classes]}")

    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=layer_classes,
    )

    mixed_precision = MixedPrecision(
        param_dtype=dtype,
        reduce_dtype=dtype,
        buffer_dtype=dtype,
    )

    current_device = torch.cuda.current_device()

    if is_main_process(dist.get_rank()):
        logger.info(
            f"BEFORE FSDP WRAP | sample weight sum: {next(model.parameters()).sum().item()}",
        )
    torch.cuda.synchronize()
    if v2:
        # [REC 3] reduce in fp32 (also used for the cross-replica all-reduce in HSDP)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=dtype,
            reduce_dtype=torch.float32,
        )
        layer_classes = tuple(get_transformer_layer_classes(model))
        device = torch.device("cuda", current_device)
        my_rank = dist.get_rank()

        # [REC 1] Snapshot rank 0's real weights + buffers BEFORE sharding.
        # FSDP2's fully_shard does NOT broadcast (FSDP1's sync_module_states=True did),
        # and non-zero ranks are on the meta device. Without this, every replica that
        # does not contain rank 0 trains from uninitialized memory.
        # Clone so we don't depend on fully_shard leaving the original storage intact.
        if my_rank == 0:
            if any(p.is_meta for p in model.parameters()):
                raise RuntimeError(
                    "Rank 0 has meta parameters; it must hold the real weights."
                )
            full_sd = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            rank0_buffers = {
                n: b.detach().cpu().clone() for n, b in model.named_buffers()
            }
        else:
            full_sd, rank0_buffers = {}, {}

        layers = [m for m in model.modules() if isinstance(m, layer_classes)]
        for module in layers:
            fully_shard(
                module,
                mp_policy=mp_policy,
                mesh=mesh,
            )
        fully_shard(
            model,
            mp_policy=mp_policy,
            mesh=mesh,
        )

        # [REC 4] Explicit prefetch (the old `set_modules_to_backward_prefetch([])`
        # DISABLED prefetching, the opposite of the comment). `layers` is in forward
        # order, so forward prefetches the next layers and backward the previous ones.
        if max_comm_comp_overlap:
            n_prefetch = 2
            for i, layer in enumerate(layers):
                layer.set_modules_to_forward_prefetch(
                    layers[i + 1 : i + 1 + n_prefetch]
                )
                layer.set_modules_to_backward_prefetch(
                    layers[max(0, i - n_prefetch) : i][::-1]
                )

        # [REC 1] Materialize sharded params on GPU (replaces the per-param
        # `param.data = torch.empty_like(...)` loop), then broadcast rank 0's weights.
        model.to_empty(device=device)
        set_model_state_dict(
            model,
            full_sd,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
        )
        del full_sd

        # [REC 1] Buffers (e.g. non-persistent rotary inv_freq) are not in the state
        # dict and are garbage after to_empty -> copy from rank 0 and broadcast.
        with torch.no_grad():
            for name, buf in model.named_buffers():
                if my_rank == 0:
                    buf.copy_(rank0_buffers[name].to(device))
                dist.broadcast(buf, src=0)
        del rank0_buffers
        # HF rotary modules keep an alias to the original buffer object; re-point it.
        for module in model.modules():
            if hasattr(module, "original_inv_freq") and hasattr(module, "inv_freq"):
                module.original_inv_freq = module.inv_freq

        model.config.use_cache = False
        # [REC 3] non-reentrant checkpointing is what FSDP2 expects
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        # DEPRECATED: Moved to FSDP2, wrapping with fully_shard()
        if mesh is not None:
            logger.warning(
                "HSDP mesh is only supported in the FSDP2 (v2) path; "
                "falling back to full-world FSDP1 sharding."
            )
        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mixed_precision,
            device_id=current_device,
            sync_module_states=True,
            use_orig_params=True,
            limit_all_gathers=not max_comm_comp_overlap,
            forward_prefetch=max_comm_comp_overlap,
            backward_prefetch=(
                BackwardPrefetch.BACKWARD_PRE
                if max_comm_comp_overlap
                else BackwardPrefetch.BACKWARD_POST
            ),
        )
        logger.info("Model FSDP wrapped...")

        # Activation checkpointing, equivalent to fsdp_config["activation_checkpointing"]=True
        check_fn = lambda submodule: isinstance(submodule, tuple(layer_classes))
        checkpoint_fn = functools.partial(
            checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        )
        apply_activation_checkpointing(
            model, checkpoint_wrapper_fn=checkpoint_fn, check_fn=check_fn
        )

    # [REC 1] Log a LOCAL shard checksum on every rank. The old log called .item() on a
    # sharded DTensor, and the "BEFORE" log only ran on rank 0, so neither could reveal
    # uninitialized weights on other ranks.
    p0 = next(model.parameters())
    local_p0 = p0.to_local() if hasattr(p0, "to_local") else p0
    logger.info(
        f"AFTER FSDP WRAP | rank {dist.get_rank()} local shard sum: "
        f"{local_p0.detach().double().sum().item():.6f}",
    )
    logger.info("FSDP Model settings set...")
    return model


def save_model(model, tokenizer, output_dir, rank):
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        state_dict = model.state_dict()
    if is_main_process(rank):
        os.makedirs(output_dir, exist_ok=True)
        # unwrap: model is FSDP(model) with no other wrapper, so .module gives the raw model
        model.module.save_pretrained(output_dir, state_dict=state_dict)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"Saved model + tokenizer to {output_dir}")
    dist.barrier()


def main(repeatid: int):

    # Get main id
    jobid = os.environ["SLURM_JOB_ID"]
    jobstepid = os.environ["SLURM_STEP_ID"]
    jobsteprocid = os.environ["SLURM_PROCID"]

    args = construct_config(get_parser().parse_args())

    model_path = args.model_path
    model_name = args.model_name
    train_path, eval_path = get_train_eval_path(args)

    rank, world_size, local_rank = setup_distributed()
    torch.cuda.empty_cache()

    output_dir = args.output_dir
    if is_main_process(rank):
        os.makedirs(output_dir, exist_ok=True)

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
        args.precision, torch.float32
    )
    logger.info(f"Training dtype: {dtype}")

    # --- Tokenizer ---
    logger.info(f"Loading tokenizer {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    train_dataset = load_prepared_packed_dataset(train_path)
    eval_dataset = load_prepared_packed_dataset(eval_path)

    logger.info(
        f"Packed train dataset size: {len(train_dataset)} blocks of {args.max_length} tokens",
    )

    # Every rank (including ranks in the same shard group) gets different data.
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=32
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.dataloader_num_workers > 1,
        prefetch_factor=4 if args.dataloader_num_workers > 0 else None,
    )
    # --- Model + FSDP ---
    logger.info(f"Loading model {model_path}...")
    model = load_model(model_path, dtype, args.attention_mechanism)
    logger.info(
        f"Max communication-computation overlap: {args.fsdp_max_comm_comp_overlap}"
    )
    # --- HSDP: "shard to fit, replicate to fill" ----------------------
    # framework.shard_group_size (S) is resolved per step by the config
    # generator; the rest of the world runs as DP replicas (R = W / S).
    framework_cfg = config.framework
    _framework_get = getattr(framework_cfg, "get", None)
    shard_group_size = (
        _framework_get("shard_group_size")
        if callable(_framework_get)
        else getattr(framework_cfg, "shard_group_size", None)
    )
    if shard_group_size is not None:
        shard_group_size = int(shard_group_size)  # type: ignore[reportArgumentType]
    hsdp_mesh = build_hsdp_mesh(world_size, shard_group_size)
    effective_shard = shard_group_size or world_size
    dp_replicas = world_size // effective_shard
    if is_main_process(rank):
        if hsdp_mesh is None:
            logger.info(f"FSDP layout: full-shard across world={world_size}")
        else:
            logger.info(
                f"FSDP layout: HSDP mesh {tuple(hsdp_mesh.shape)} — "
                f"{dp_replicas} DP replica(s) x {effective_shard}-GPU shard group"
            )
    model = wrap_fsdp(
        model,
        dtype,
        max_comm_comp_overlap=args.fsdp_max_comm_comp_overlap,
        mesh=hsdp_mesh,
    )
    fsdp_module = model  # torch.compile below may wrap `model`
    logger.info("Model wrapped with FSDP.")

    # [REC 5] Hard check: replicas must start from identical weights.
    if hsdp_mesh is not None:
        verify_replica_consistency(
            fsdp_module, effective_shard, tag="after wrap", fail=True
        )

    if args.enable_compile:
        logger.info("torch.compile enabled.")
        model = torch.compile(model, backend="inductor", mode="default")
        logger.info("Model compilation finished.")

    # --- Optimizer / schedule ---
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    grad_accum_steps = args.gradient_accumulation_steps

    # [REC 2] Only run whole accumulation windows per epoch. Leftover micro-batches
    # would leave a partial gradient/reduce buffer that leaks into the next epoch's
    # first step (zero_grad() does not clear FSDP's pending reduction state).
    usable_micro_batches = (
        len(train_dataloader) // grad_accum_steps
    ) * grad_accum_steps
    if usable_micro_batches == 0:
        raise ValueError(
            f"len(train_dataloader)={len(train_dataloader)} < "
            f"gradient_accumulation_steps={grad_accum_steps}; no full optimizer step possible."
        )
    steps_per_epoch = usable_micro_batches // grad_accum_steps

    num_epochs = args.epochs if args.epochs is not None else 1
    num_epochs = 1
    total_steps = (
        int(args.max_steps)
        if args.max_steps is not None
        else steps_per_epoch * num_epochs
    )

    if args.max_steps is not None:
        total_steps = int(args.max_steps)
        if total_steps > steps_per_epoch * num_epochs:
            num_epochs = math.ceil(total_steps / steps_per_epoch)

    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.03 * total_steps)),
        num_training_steps=total_steps,
    )

    logger.info(f"GPU: {args.gpu_name} | peak TFLOPs for MFU: {args.peak_flops}")

    try:
        gpu_stats_during, stop_flag = start_gpu_monitor(
            interval_sec=5, n_gpus=int(os.environ.get("GPUS_PER_NODE", 1))
        )

        # --- Training loop ---
        model.train()
        total_tokens_this_gpu = 0
        global_step = 0
        step_loss = torch.tensor(0, dtype=torch.float, device=local_rank)
        last_step_loss = step_loss.clone()
        start_time = time.time()

        flopsCallback_megatronLM = mfu_callback_from_hf_config(
            AutoConfig.from_pretrained(model_path),
            tokenizer,
            gpu_peak_flops=args.peak_flops,
            seq_length=args.max_length,
            trainer_callback="custom",
        )

        logger.info("Beginning of training...")
        for epoch in range(num_epochs):
            train_sampler.set_epoch(epoch)
            optimizer.zero_grad()
            if global_step == 0:
                flopsCallback_megatronLM.on_step_begin()
            for micro_step, batch in enumerate(train_dataloader):
                # [REC 2] drop the incomplete trailing accumulation window
                if micro_step >= usable_micro_batches:
                    break

                batch = {
                    k: v.to(local_rank, non_blocking=True) for k, v in batch.items()
                }

                is_last_micro_step = (micro_step + 1) % grad_accum_steps == 0
                if hsdp_mesh is not None:
                    # reduce-scatter runs every micro-batch; the all-reduce between
                    # replicas only runs on the last micro-batch of the step
                    fsdp_module.set_requires_all_reduce(is_last_micro_step)
                outputs = model(**batch)
                loss = outputs.loss / grad_accum_steps
                loss.backward()
                step_loss += outputs.loss.detach()
                total_tokens_this_gpu += batch["input_ids"].numel()

                if is_last_micro_step:
                    logger.info(
                        f"global_step:{global_step} ",
                    )
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    flopsCallback_megatronLM.on_step_end(
                        micro_batch_size=args.batch_size,
                        world_size=world_size,
                        gradient_accumulation_steps=grad_accum_steps,
                        global_step=global_step,
                    )

                    # [REC 5] Replicas must still match after optimizer steps. Placed
                    # between on_step_end and on_step_begin so it isn't counted in MFU.
                    # if (
                    #    hsdp_mesh is not None
                    #    and HSDP_VERIFY_STEP > 0
                    #    and global_step == HSDP_VERIFY_STEP
                    # ):
                    #    verify_replica_consistency(
                    #        fsdp_module,
                    #        effective_shard,
                    #        tag=f"after step {global_step}",
                    #        fail=False,
                    #    )

                    step_loss = step_loss / grad_accum_steps
                    last_step_loss = step_loss.clone()
                    if global_step % args.logging_steps == 0:
                        logger.info(
                            f"epoch {epoch} step {global_step}/{total_steps} | "
                            f"loss {outputs.loss.item():.4f} | "
                            f"lr {lr_scheduler.get_last_lr()[0]:.5e} | "
                            f"TFLOPs/s/GPU {flopsCallback_megatronLM.state.tflops_this_gpu[-1]:.2f} | "
                            f"MFU {flopsCallback_megatronLM.state.mfu_this_gpu[-1]} | "
                            f"gpu_mem_alloc {torch.cuda.memory_allocated() / 1e9:.2f}GB",
                        )

                    if args.max_steps is not None and global_step >= int(
                        args.max_steps
                    ):
                        break

                    flopsCallback_megatronLM.on_step_begin()
                    step_loss = torch.tensor(0, dtype=torch.float, device=local_rank)

            if args.max_steps is not None and global_step >= int(args.max_steps):
                break

        elapsed_total = time.time() - start_time
        stop_flag["stop"] = True
        time.sleep(2)

        # --- Global token count + summary ---
        tokens_tensor = torch.tensor(total_tokens_this_gpu, device=local_rank)
        dist.all_reduce(tokens_tensor, op=dist.ReduceOp.SUM)
        total_tokens_global = tokens_tensor.item()

        avg_final_loss = last_step_loss
        dist.all_reduce(avg_final_loss, op=dist.ReduceOp.AVG)

        avg_mfu = (
            sum(flopsCallback_megatronLM.state.mfu_this_gpu)
            / len(flopsCallback_megatronLM.state.mfu_this_gpu)
            if flopsCallback_megatronLM.state.mfu_this_gpu
            else None
        )
        avg_tflops = (
            sum(flopsCallback_megatronLM.state.tflops_this_gpu)
            / len(flopsCallback_megatronLM.state.tflops_this_gpu)
            if flopsCallback_megatronLM.state.tflops_this_gpu
            else None
        )
        summary_log = [
            f"* Total training time (s): {elapsed_total:.2f}",
            f"* Tokens/sec global: {total_tokens_global / elapsed_total:.2f}",
            f"* Avg TFLOPs/s/GPU: {avg_tflops}",
            f"* Avg MFU: {avg_mfu}",
        ]

        logger_rank.info("=== TRAINING SUMMARY ===")
        logger_rank.info("\n".join(summary_log))

        save_training_summary(
            output_file=os.path.join(
                args.output_dir,
                f"repeatid-{repeatid}",
                f"training_summary_job{jobid}-step{jobstepid}-nodeid{jobsteprocid}-deviceid{rank}.json",
            ),
            rank=rank,
            model_name=model_name,
            dataset_name=args.dataset_name,
            framework=config.framework.name,
            parallelism_type=config.framework.parallelism_name,
            batch_size=args.batch_size,
            gradient_accumulation=args.gradient_accumulation_steps,
            learning_rate=args.lr,
            total_training_time_secs=elapsed_total,
            total_tokens_this_gpu=total_tokens_this_gpu,
            total_tokens_global=int(total_tokens_global),
            avg_gpu_flops=avg_tflops,
            avg_gpu_mfu=avg_mfu,
            global_steps=global_step,
            steps_per_epoch=steps_per_epoch,
            gpu_stats=gpu_stats_during,
            training_loss=avg_final_loss.item(),
            # comm_metrics=collect_comm_metrics(skip_steps=1),
            shard_group_size=effective_shard,
            dp_replicas=dp_replicas,
        )
        logger.info("Fine-tuning completed successfully.")
    except Exception as e:
        logger.exception("Fine-tuning failed with error!")
        save_training_summary(
            output_file=os.path.join(
                args.output_dir,
                f"repeatid-{repeatid}",
                f"training_summary_job{jobid}-step{jobstepid}-nodeid{jobsteprocid}-deviceid{rank}.json",
            ),
            rank=rank,
            model_name=model_name,
            dataset_name=args.dataset_name,
            framework=config.framework.name,
            parallelism_type=config.framework.parallelism_name,
            batch_size=args.batch_size,
            gradient_accumulation=args.gradient_accumulation_steps,
            learning_rate=args.lr,
            exception_msg=str(e),
        )
        raise e
    finally:
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    repeatid = int(os.environ.get("REPEAT_ID", 0))
    try:
        logger.info("_________________________________")
        logger.info(f"Running repeatid: {repeatid}")
        logger.info("_________________________________")
        main(repeatid)
    except Exception as e:
        logger.exception("Fine-tuning failed with error!")
        try:
            _args = construct_config(get_parser().parse_args())
            save_error_summary(
                output_file=os.path.join(
                    _args.output_dir,
                    f"repeatid-{repeatid}",
                    f"training_summary_job{os.environ.get('SLURM_JOB_ID', 'unknown')}"
                    f"-step{os.environ.get('SLURM_STEP_ID', '0')}"
                    f"-nodeid{os.environ.get('SLURM_PROCID', '0')}"
                    f"-deviceid{rank}.json",
                ),
                rank=rank,
                model_name=_args.model_name,
                dataset_name=_args.dataset_name,
                framework=config.framework.name,
                parallelism_type=config.framework.parallelism_name,
                batch_size=_args.batch_size,
                gradient_accumulation=_args.gradient_accumulation_steps,
                learning_rate=_args.lr,
                exception_msg=str(e),
            )
        except Exception:
            logger.exception("Failed to save error summary.")
        raise e
