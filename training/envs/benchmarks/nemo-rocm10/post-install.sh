#!/bin/bash
# Post-install for the NeMo ROCm 10.1.0 venv (run by install/install-all-envs.sh from this folder,
# after 'uv sync'). Same steps as singularity_nemo-rocm10.def %post, for venv runs
# (machine/Adastra/Adastra-venv.yaml):
#   1. patch site-packages for torch 2.14 / no-TE Megatron (patch_site_packages.py, idempotent)
#   2. expand the ROCm devel tree (hipcc, headers) from the rocm-sdk-devel wheel
#   3. expose libhsa-runtime64.so / libamdhip64.so unversioned in .venv/rocm-unversioned
#      (libfabric hmem/rocr dlopen, see ../rocm10/post-install.sh)
#   4. pre-build the apex ROCm kernels as apex/<op>.so (no JIT at runtime)
#   5. optional, INSTALL_TE=1 bash post-install.sh: Transformer Engine (ROCm fork) for gfx942,
#      CK fused attention, no AOTriton (~3 h with MAX_JOBS=48 on a login node)
set -euo pipefail
cd "$(dirname "$0")"
INSTALL_TE="${INSTALL_TE:-0}"
TE_TAG="${TE_TAG:-v2.8_rocm}"
export MAX_JOBS="${MAX_JOBS:-32}"

VENV="$PWD/.venv"
SP="$VENV/lib/python3.12/site-packages"
export PATH="$VENV/bin:$PATH"

python patch_site_packages.py "$SP"

rocm-sdk init
export ROCM_HOME="$(rocm-sdk path --root)"
export ROCM_PATH="$ROCM_HOME" HIP_PATH="$ROCM_HOME" CMAKE_PREFIX_PATH="$ROCM_HOME"  # TE CMake: hip/hipblaslt configs
export PATH="$ROCM_HOME/bin:$PATH"
export PYTORCH_ROCM_ARCH=gfx942

ROCM_CORE_LIB="$SP/_rocm_sdk_core/lib"
mkdir -p .venv/rocm-unversioned
ln -sf "$(realpath "$(ls "$ROCM_CORE_LIB"/libhsa-runtime64.so.* | head -1)")" .venv/rocm-unversioned/libhsa-runtime64.so
ln -sf "$(realpath "$(ls "$ROCM_CORE_LIB"/libamdhip64.so.* | head -1)")" .venv/rocm-unversioned/libamdhip64.so

python prebuild_apex_ops.py

if [ "$INSTALL_TE" = "1" ]; then
    uv pip install --python "$VENV/bin/python" "cmake<4"   # TE 3rdparty CMake files predate cmake 4
    TE_SRC="$(mktemp -d)/TransformerEngine"
    git clone --depth 1 --branch "$TE_TAG" --recursive https://github.com/ROCm/TransformerEngine.git "$TE_SRC"
    (cd "$TE_SRC" && NVTE_FRAMEWORK=pytorch NVTE_ROCM_ARCH=gfx942 NVTE_USE_ROCM=1 NVTE_USE_HIPBLASLT=1 \
        NVTE_FUSED_ATTN_CK=1 NVTE_FUSED_ATTN_AOTRITON=0 \
        uv pip install --python "$VENV/bin/python" --no-build-isolation .)
    rm -rf "$(dirname "$TE_SRC")"
    python -c "import transformer_engine as t, transformer_engine.pytorch; print('transformer_engine', t.__version__)"
fi
