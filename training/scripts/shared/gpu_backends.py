"""
Vendor-agnostic GPU telemetry used by gpu_monitor.py (in-process) and gpu_plots.py (sidecar).

Backend selection (env GPU_MONITOR_BACKEND, default "auto"):
  - nvidia : NVML (pynvml)
  - amd    : amdsmi Python API, falling back to amdgpu sysfs if amdsmi is not importable
  - none   : no telemetry (empty samples)
  - auto   : first backend that initialises, in order nvidia -> amd

Every backend returns, per GPU, a dict with the same keys:
  index (int), name (str), power_w (float), mem_used_mib (float), util_pct (float)
Values that a backend cannot read are float("nan").
"""

import glob
import logging
import math
import os

logger = logging.getLogger(__name__)

BACKEND_ENV = "GPU_MONITOR_BACKEND"
SYSFS_DRM = os.environ.get("GPU_MONITOR_SYSFS_ROOT", "/sys/class/drm")
NAN = float("nan")
# APU (MI300A): the VRAM carve-out is tiny and GPU allocations live in GTT (shared HBM).
# GTT is only counted when VRAM total is below this threshold, so discrete GPUs (MI250X, ...)
# do not count pinned host memory as GPU memory.
APU_VRAM_MAX_BYTES = 4 * 2**30


# --------------------------------------------------------------------------- #
# NVIDIA                                                                      #
# --------------------------------------------------------------------------- #
class NvidiaBackend:
    name = "nvidia"

    def __init__(self):
        import pynvml

        pynvml.nvmlInit()
        self.nvml = pynvml
        n = pynvml.nvmlDeviceGetCount()
        if n == 0:
            raise RuntimeError("NVML: no device")
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]

    def sample(self) -> list[dict]:
        out = []
        for i, h in enumerate(self.handles):
            name = self.nvml.nvmlDeviceGetName(h)
            out.append(
                {
                    "index": i,
                    "name": name.decode() if isinstance(name, bytes) else name,
                    "power_w": self.nvml.nvmlDeviceGetPowerUsage(h) / 1000.0,  # mW -> W
                    "mem_used_mib": self.nvml.nvmlDeviceGetMemoryInfo(h).used / 2**20,
                    "util_pct": float(self.nvml.nvmlDeviceGetUtilizationRates(h).gpu),
                }
            )
        return out


# --------------------------------------------------------------------------- #
# AMD - amdsmi                                                                #
# --------------------------------------------------------------------------- #
def _num(v) -> float:
    """amdsmi returns numbers, 'N/A' strings or {'value': x, 'unit': u} dicts depending on version."""
    if isinstance(v, dict):
        v = v.get("value", NAN)
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


class AmdSmiBackend:
    name = "amd-smi"

    def __init__(self):
        import amdsmi

        amdsmi.amdsmi_init()
        self.smi = amdsmi
        self.handles = amdsmi.amdsmi_get_processor_handles()
        if not self.handles:
            raise RuntimeError("amdsmi: no device")
        self.names = []
        for h in self.handles:
            try:
                self.names.append(amdsmi.amdsmi_get_gpu_asic_info(h).get("market_name", "AMD GPU"))
            except Exception:
                self.names.append("AMD GPU")

    def _power(self, h) -> float:
        info = self.smi.amdsmi_get_power_info(h)
        for key in ("current_socket_power", "average_socket_power", "socket_power"):
            p = _num(info.get(key))
            if not math.isnan(p):
                return p
        return NAN

    def _mem_mib(self, h) -> float:
        mt = self.smi.AmdSmiMemoryType
        try:
            usage = self.smi.amdsmi_get_gpu_memory_usage(h, mt.VRAM)
            # Newer amdsmi returns {'used': bytes, 'total': bytes}; older
            # versions return a plain byte count.
            if isinstance(usage, dict):
                used = _num(usage.get("used", usage.get("value", NAN)))
                vram_total = _num(usage.get("total", NAN))
            else:
                used = _num(usage)
                vram_total = _num(self.smi.amdsmi_get_gpu_memory_total(h, mt.VRAM))
            if isinstance(vram_total, dict):
                vram_total = _num(vram_total.get("value", NAN))
        except Exception:
            return NAN
        if math.isnan(used):
            return NAN
        if vram_total < APU_VRAM_MAX_BYTES:
            try:
                gtt = self.smi.amdsmi_get_gpu_memory_usage(h, mt.GTT)
                gtt_used = _num(gtt.get("used", gtt.get("value", NAN))) if isinstance(gtt, dict) else _num(gtt)
                if not math.isnan(gtt_used):
                    used += gtt_used
            except Exception:
                pass
        return used / 2**20  # bytes -> MiB

    def sample(self) -> list[dict]:
        out = []
        for i, h in enumerate(self.handles):
            try:
                util = _num(self.smi.amdsmi_get_gpu_activity(h).get("gfx_activity"))
            except Exception:
                util = NAN
            try:
                power = self._power(h)
            except Exception:
                power = NAN
            out.append(
                {
                    "index": i,
                    "name": self.names[i],
                    "power_w": power,
                    "mem_used_mib": self._mem_mib(h),
                    "util_pct": util,
                }
            )
        return out


# --------------------------------------------------------------------------- #
# AMD - sysfs fallback (no dependency, works in any container with /sys)      #
# --------------------------------------------------------------------------- #
def _read(path: str) -> float:
    try:
        with open(path) as f:
            return float(f.read().strip())
    except (OSError, ValueError):
        return NAN


class AmdSysfsBackend:
    name = "amd-sysfs"

    def __init__(self):
        cards = []
        for dev in glob.glob(os.path.join(SYSFS_DRM, "card[0-9]*", "device")):
            card = dev.split("/")[-2]
            if not card[4:].isdigit():  # skip connectors such as card0-DP-1
                continue
            try:
                with open(os.path.join(dev, "vendor")) as f:
                    if f.read().strip() != "0x1002":
                        continue
            except OSError:
                continue
            if os.path.exists(os.path.join(dev, "gpu_busy_percent")):
                cards.append((int(card[4:]), dev))
        if not cards:
            raise RuntimeError("sysfs: no amdgpu device")
        self.devs = [d for _, d in sorted(cards)]

    @staticmethod
    def _power(dev: str) -> float:
        for hw in glob.glob(os.path.join(dev, "hwmon", "hwmon*")):
            for fname in ("power1_input", "power1_average"):
                p = _read(os.path.join(hw, fname))
                if not math.isnan(p):
                    return p / 1e6  # uW -> W
        return NAN

    def sample(self) -> list[dict]:
        out = []
        for i, dev in enumerate(self.devs):
            # MI300A (APU) exposes GTT, not mem_info_vram_used; discrete GPUs
            # expose VRAM. Try VRAM first, fall back to GTT when VRAM is
            # unreadable, and add GTT on top only for small-VRAM APUs.
            mem = _read(os.path.join(dev, "mem_info_vram_used"))
            if math.isnan(mem):
                mem = _read(os.path.join(dev, "mem_info_gtt_used"))
            elif _read(os.path.join(dev, "mem_info_vram_total")) < APU_VRAM_MAX_BYTES:
                gtt = _read(os.path.join(dev, "mem_info_gtt_used"))
                if not math.isnan(gtt):
                    mem += gtt
            mem /= 2**20  # bytes -> MiB (nan stays nan)
            out.append(
                {
                    "index": i,
                    "name": "AMD GPU",
                    "power_w": self._power(dev),
                    "mem_used_mib": mem,
                    "util_pct": _read(os.path.join(dev, "gpu_busy_percent")),
                }
            )
        return out


class NoneBackend:
    name = "none"

    def sample(self) -> list[dict]:
        return []


# --------------------------------------------------------------------------- #
# Selection                                                                   #
# --------------------------------------------------------------------------- #
_CANDIDATES = {
    "nvidia": [NvidiaBackend],
    "amd": [AmdSmiBackend, AmdSysfsBackend],
    "none": [NoneBackend],
}
_backend = None


def get_backend():
    """Return the (cached) telemetry backend for this machine."""
    global _backend
    if _backend is not None:
        return _backend

    choice = os.environ.get(BACKEND_ENV, "auto").strip().lower()
    order = _CANDIDATES["nvidia"] + _CANDIDATES["amd"] if choice == "auto" else _CANDIDATES.get(choice)
    if order is None:
        raise ValueError(f"{BACKEND_ENV}={choice!r}: expected auto, nvidia, amd or none")

    errors = []
    for cls in order:
        try:
            _backend = cls()
            logger.info("GPU telemetry backend: %s", _backend.name)
            return _backend
        except Exception as e:  # missing lib, no device, ...
            errors.append(f"{cls.__name__}: {e}")
    logger.warning("No GPU telemetry backend available (%s)", " | ".join(errors))
    _backend = NoneBackend()
    return _backend


def sample_gpus(n_gpus: int | None = None) -> list[dict]:
    """One sample per GPU (first n_gpus devices if given)."""
    samples = get_backend().sample()
    return samples[:n_gpus] if n_gpus else samples