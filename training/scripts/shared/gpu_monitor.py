# finetune_llama8b.py
import threading
import time

from transformers import TrainerCallback


class GPUMonitorCallback(TrainerCallback):
    def __init__(self, n_gpus: int = 1):
        self.n_gpus = n_gpus
        self.mem, self.util, self.power = [], [], []

    def on_step_end(self, args, state, control, **kwargs):
        gpu = get_gpu_stats(n_gpus=self.n_gpus)
        # Handle case where no GPUs are available (CPU runs)
        if len(gpu["mem_used"]) > 0:
            self.mem.append(sum(gpu["mem_used"]) / len(gpu["mem_used"]))
            self.util.append(sum(gpu["util"]) / len(gpu["util"]))
            self.power.append(sum(gpu["power"]) / len(gpu["power"]))
        else:
            # For CPU runs, append 0 values
            self.mem.append(0)
            self.util.append(0)
            self.power.append(0)

    def summarize(self):
        # Handle case where no data was collected (CPU runs)
        if len(self.mem) == 0:
            return {
                "avg_gpu_memory_gb": 0,
                "peak_gpu_memory_gb": 0,
                "avg_gpu_utilization_percent": 0,
                "peak_gpu_utilization_percent": 0,
                "avg_gpu_power_watts": 0,
                "peak_gpu_power_watts": 0,
            }

        return {
            "avg_gpu_memory_gb": sum(self.mem) / len(self.mem)
            if len(self.mem) > 0
            else 0,
            "peak_gpu_memory_gb": max(self.mem) if len(self.mem) > 0 else 0,
            "avg_gpu_utilization_percent": sum(self.util) / len(self.util)
            if len(self.util) > 0
            else 0,
            "peak_gpu_utilization_percent": max(self.util) if len(self.util) > 0 else 0,
            "avg_gpu_power_watts": sum(self.power) / len(self.power)
            if len(self.power) > 0
            else 0,
            "peak_gpu_power_watts": max(self.power) if len(self.power) > 0 else 0,
        }


def start_gpu_monitor(interval_sec=5, n_gpus: int = 1):
    """Start a background thread that periodically samples GPU stats."""
    stats = {"mem": [], "util": [], "power": [], "timestamps": []}
    stop_flag = {"stop": False}

    def monitor():
        while not stop_flag["stop"]:
            gpu = get_gpu_stats(n_gpus=n_gpus)
            # Handle case where no GPUs are available (CPU runs)
            if len(gpu["mem_used"]) > 0:
                stats["mem"].append(sum(gpu["mem_used"]) / len(gpu["mem_used"]))
                stats["util"].append(sum(gpu["util"]) / len(gpu["util"]))
                stats["power"].append(sum(gpu["power"]) / len(gpu["power"]))
            else:
                # For CPU runs, append 0 values
                stats["mem"].append(0)
                stats["util"].append(0)
                stats["power"].append(0)
            stats["timestamps"].append(time.time())
            time.sleep(interval_sec)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    return stats, stop_flag


def _zero_if_nan(x: float) -> float:
    return 0.0 if x != x else x


def get_gpu_stats(n_gpus: int = 1):
    """Return average and peak GPU memory, utilization, and power (GB, %, W)."""
    import os

    # Check environment variable DISABLE_MONITORING - "True" means disable monitoring
    disable_monitoring = os.environ.get("DISABLE_MONITORING", "False").lower() == "true"

    # If monitoring is disabled, return dummy stats immediately
    if disable_monitoring:
        return {
            "mem_used": [0] * n_gpus,
            "util": [0] * n_gpus,
            "power": [0] * n_gpus,
        }

    stats = {"mem_used": [], "util": [], "power": []}
    try:
        # Vendor-agnostic: NVML on NVIDIA, amdsmi/sysfs on AMD (see gpu_backends.py)
        from scripts.shared.gpu_backends import sample_gpus

        samples = sample_gpus(n_gpus)
        if not samples:
            raise RuntimeError("no GPU telemetry backend")
        for g in samples:
            stats["mem_used"].append(_zero_if_nan(g["mem_used_mib"]) / 1024)  # MiB -> GiB
            stats["util"].append(_zero_if_nan(g["util_pct"]))
            stats["power"].append(_zero_if_nan(g["power_w"]))
    except Exception as e:
        print(f"Warning: Could not collect GPU stats: {e}")
        stats["mem_used"] = [0] * n_gpus
        stats["util"] = [0] * n_gpus
        stats["power"] = [0] * n_gpus

    return stats
