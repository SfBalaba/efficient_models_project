"""Снимок железа и версий библиотек -> environment.json (запускать: uv run python collect_env.py)."""

import importlib.metadata as md
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import torch

KEY_LIBS = ["torch", "triton", "numpy", "transformers", "datasets", "accelerate", "pandas", "matplotlib", "pytest"]

SMI_FIELDS = [
    "driver_version", "vbios_version", "memory.total", "clocks.max.sm", "clocks.max.mem",
    "power.limit", "power.max_limit", "pcie.link.gen.max", "pcie.link.width.max",
]


def _sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def _num(s: str):
    try:
        f = float(s)
    except (TypeError, ValueError):
        return s or None
    return int(f) if f.is_integer() else f


def _version(name: str):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def gpu_info() -> dict:
    p = torch.cuda.get_device_properties(0)
    q = _sh(f"nvidia-smi --query-gpu={','.join(SMI_FIELDS)} --format=csv,noheader,nounits -i 0").split(", ")
    smi = dict(zip(SMI_FIELDS, map(_num, q)))
    return {
        "name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "memory_total_mib": smi.get("memory.total"),
        "l2_cache_bytes": p.L2_cache_size,
        "shared_memory_per_block_optin_bytes": getattr(p, "shared_memory_per_block_optin", None),
        "max_sm_clock_mhz": smi.get("clocks.max.sm"),
        "max_mem_clock_mhz": smi.get("clocks.max.mem"),
        "power_limit_w": smi.get("power.limit"),
        "power_max_limit_w": smi.get("power.max_limit"),
        "pcie_gen_max": smi.get("pcie.link.gen.max"),
        "pcie_width_max": smi.get("pcie.link.width.max"),
        "driver_version": smi.get("driver_version"),
        "vbios_version": smi.get("vbios_version"),
        "count": torch.cuda.device_count(),
    }


def cpu_info() -> dict:
    pairs = (line.split(":", 1) for line in _sh("LC_ALL=C lscpu").splitlines() if ":" in line)
    lscpu = {k.strip(): v.strip() for k, v in pairs}
    cores = _num(lscpu.get("Core(s) per socket")) or 0
    sockets = _num(lscpu.get("Socket(s)")) or 1
    return {
        "model": lscpu.get("Model name"),
        "cores": cores * sockets,
        "threads": _num(lscpu.get("CPU(s)")),
        "max_mhz": _num(lscpu.get("CPU max MHz")),
        "l3_cache": lscpu.get("L3 cache"),
    }


def collect() -> dict:
    mem_kb = _num(_sh("grep MemTotal /proc/meminfo | awk '{print $2}'")) or 0
    return {
        "collected_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hardware": {
            "gpu": gpu_info(),
            "cpu": cpu_info(),
            "ram_total_bytes": mem_kb * 1024,
        },
        "os": {
            "name": _sh(". /etc/os-release && echo $PRETTY_NAME") or platform.platform(),
            "kernel": platform.release(),
            "arch": platform.machine(),
        },
        "software": {
            "python": platform.python_version(),
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "key_packages": {name: _version(name) for name in KEY_LIBS},
            "all_packages": dict(sorted({d.metadata["Name"].lower(): d.version for d in md.distributions()}.items())),
        },
    }


def main(out: str = "environment.json"):
    env = collect()
    Path(out).write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: env[k] for k in ("hardware", "os")} | {"key_packages": env["software"]["key_packages"]},
                     indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
