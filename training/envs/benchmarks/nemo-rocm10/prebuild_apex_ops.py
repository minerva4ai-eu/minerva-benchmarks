"""
Pre-build (JIT) the ROCm apex kernels used by Megatron-Core / NeMo at image build time.

The apex ROCm wheel ships its CUDA/HIP extensions as sources and compiles them on first
import (apex.op_builder, DeepSpeed-style) into $TORCH_EXTENSIONS_DIR. Compiling them here,
into a directory baked in the image, means jobs only get a ninja no-op at runtime instead
of every rank recompiling for minutes.

There is no GPU during the image build, so rocminfo cannot detect the target: force the
MI300A values (gfx942, wavefront 64).

A JIT "cache hit" is not reliable at runtime: apex regenerates build.ninja on every load
(source order is not stable, arch/wavefront come from rocminfo), ninja then recompiles
into the container overlay, and --writable-tmpfs fills up (ENOSPC). So after building, the
.so files are installed as apex.<op> and marked as pre-installed in
apex/git_version_info_installed.py: OpBuilder.load() then imports them directly, with no
hipify / ninja / rocminfo at runtime.

Usage: python prebuild_apex_ops.py [BuilderName ...]   (default: all ops below)
"""

import os
import sys
import time

GPU_ARCH = os.environ.get("APEX_PREBUILD_GPU_ARCH", "gfx942")
WAVEFRONT_SIZE = os.environ.get("APEX_PREBUILD_WAVEFRONT_SIZE", "64")

# Ops reached by Megatron-Core 0.14 / NeMo 2.5 (fused optimizers, multi-tensor ops,
# fused LayerNorm/RMSNorm, fused softmax variants, RoPE, wgrad accumulation fusion).
DEFAULT_OPS = [
    "AmpCBuilder",
    "FusedAdamBuilder",
    "FusedLayerNormBuilder",
    "FusedRopeBuilder",
    "FusedWeightGradientMlpCudaBuilder",
    "GenericScaledMaskedSoftmaxCudaBuilder",
    "ScaledMaskedSoftmaxCudaBuilder",
    "ScaledSoftmaxCudaBuilder",
    "ScaledUpperTriangMaskedSoftmaxCudaBuilder",
]


def main(names: list[str]) -> int:
    from apex import op_builder
    from apex.op_builder.builder import OpBuilder

    OpBuilder._rocm_gpu_arch = GPU_ARCH
    OpBuilder._rocm_wavefront_size = WAVEFRONT_SIZE
    print(f"TORCH_EXTENSIONS_DIR={os.environ.get('TORCH_EXTENSIONS_DIR', '<torch default>')}")
    print(f"target: {GPU_ARCH}, wavefront {WAVEFRONT_SIZE}")

    failed = []
    for name in names:
        start = time.time()
        try:
            getattr(op_builder, name)().jit_load(verbose=False)
            print(f"[ok]   {name} ({time.time() - start:.0f}s)", flush=True)
        except Exception as e:  # keep going: report every failing op at the end
            print(f"[FAIL] {name}: {e}", flush=True)
            failed.append(name)

    if failed:
        print(f"Failed ops: {failed}")
        return 1
    install([getattr(op_builder, name)() for name in names])
    return 0


def install(builders) -> None:
    """Copy the JIT-built .so to apex/<op>.so and mark the ops as pre-installed."""
    import shutil

    import apex
    import apex.git_version_info_installed as info
    import torch
    from torch.utils.cpp_extension import _get_build_directory

    apex_dir = os.path.dirname(apex.__file__)
    installed_ops = dict(info.installed_ops)
    for b in builders:
        assert b.absolute_name() == f"apex.{b.name}", b.absolute_name()
        so = os.path.join(_get_build_directory(b.name, verbose=False), f"{b.name}.so")
        shutil.copy2(so, os.path.join(apex_dir, f"{b.name}.so"))
        installed_ops[b.name] = True
        print(f"[inst] apex/{b.name}.so")

    # OpBuilder.validate_torch_version / validate_torch_op_version compare these with
    # the runtime (the wheel records the torch it was built with, 2.15).
    torch_info = dict(info.torch_info)
    torch_info["version"] = ".".join(torch.__version__.split(".")[:2])
    torch_info["hip_version"] = ".".join(torch.version.hip.split(".")[:2])

    with open(info.__file__, "w") as f:
        f.write(f"version={info.version!r}\n")
        f.write(f"git_hash={info.git_hash!r}\n")
        f.write(f"git_branch={info.git_branch!r}\n")
        f.write(f"installed_ops={installed_ops!r}\n")
        f.write(f"build_flags={info.build_flags!r}\n")
        f.write(f"torch_info={torch_info!r}\n")
    print(f"[inst] {info.__file__}: torch_info={torch_info}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or DEFAULT_OPS))
