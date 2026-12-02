"""
GPU set-up for the AMD RX 7700S laptop. Import this module BEFORE torch (scripts/train_local.py does):
it finds the GPU with rocminfo and sets the environment variables ROCm needs.

"""
import os
import re
import subprocess

from regimen import config as hp  # plain Python, safe to import before torch


def gpu_index(chip: str):
    """
    Position of `chip` among the GPUs, as torch numbers them. The order of the two GPUs
    in this laptop can change, so a fixed number is not safe. None if the chip is absent.
    """
    hidden = ("HSA_OVERRIDE_GFX_VERSION", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    env = {k: v for k, v in os.environ.items() if k not in hidden}  # the override renames chips
    try:
        report = subprocess.run(["rocminfo"], capture_output=True, text=True, env=env, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    chips = re.findall(r"^\s*Name:\s+(gfx\w+)\s*$", report, re.MULTILINE)
    return chips.index(chip) if chip in chips else None


# Must be set before torch is imported.
index = gpu_index(hp.LOCAL_GPU_CHIP)
if index is None:
    print(f"warning: {hp.LOCAL_GPU_CHIP} not found by rocminfo; running on the CPU")
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"  # the integrated GPU crashes, so do not fall back to it
else:
    os.environ["HIP_VISIBLE_DEVICES"] = str(index)
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", hp.LOCAL_HSA_OVERRIDE)

