#!/bin/bash
# Post-install for the ROCm 10.1.0 venv (run by install/install-all-envs.sh from this folder).
#
# libfabric (hmem/rocr, used by the aws-ofi-rccl plugin over Slingshot) dlopens the
# unversioned 'libhsa-runtime64.so', while the ROCm wheels only ship versioned sonames.
# The image fixes this in /opt/rocm/lib (singularity_uv-runtime.def); for venv runs expose
# them in .venv/rocm-unversioned, which machine/Adastra/Adastra-venv.yaml puts in LD_LIBRARY_PATH.
set -euo pipefail
ROCM_CORE_LIB=".venv/lib/python3.12/site-packages/_rocm_sdk_core/lib"
mkdir -p .venv/rocm-unversioned
ln -sf "$(realpath "$(ls "$ROCM_CORE_LIB"/libhsa-runtime64.so.* | head -1)")" .venv/rocm-unversioned/libhsa-runtime64.so
ln -sf "$(realpath "$(ls "$ROCM_CORE_LIB"/libamdhip64.so.* | head -1)")" .venv/rocm-unversioned/libamdhip64.so
ls -l .venv/rocm-unversioned
