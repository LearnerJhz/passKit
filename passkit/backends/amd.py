"""AMD ROCm/HIP backend adapter (~70 lines, supports offline Wave64 compilation)."""

from __future__ import annotations

import re
from typing import Any

import torch
from triton.backends.compiler import GPUTarget
from triton.runtime.driver import driver

from . import BackendAdapter


class AmdAdapter(BackendAdapter):
    name = "amd"
    triton_backend_name = "hip"
    stage_names = {"ttir": "ttir", "ttgir": "ttgir", "llir": "llir", "asm": "amdgcn", "bin": "hsaco"}
    op_roles = {
        "amdg.buffer_load": "load",
        "amdg.buffer_store": "store",
        "amdg.buffer_load_to_local": "async_copy",
        "amdg.buffer_atomic_rmw": "store",
        "amdg.async_wait": "async_wait",
        "amdg.lds_barrier": "barrier",
        "amdgpu.mfma": "mma",
        "amdgpu.wmma": "mma",
        "rocdl.s.barrier": "barrier",
        "rocdl.sched.barrier": "barrier",
    }

    @property
    def torch_device(self) -> str | None:
        return "cuda" if (getattr(torch.version, "hip", None) and torch.cuda.is_available()) else None

    def targets(self) -> list[GPUTarget]:
        return [GPUTarget("hip", "gfx942", 64), GPUTarget("hip", "gfx950", 64)]

    def current_target(self) -> GPUTarget | None:
        if self.torch_device is None:
            return None
        t = driver.active.get_current_target()
        return t if t.backend == "hip" else None

    def resources(self, ck: Any | None, asm_text: str, bin_bytes: bytes, md: dict[str, Any]) -> dict[str, Any]:
        base = super().resources(ck, asm_text, bin_bytes, md)
        if m := re.search(r"\.vgpr_count:\s*(\d+)", asm_text):
            base["regs"] = int(m.group(1))
        if m := re.search(r"\.vgpr_spill_count:\s*(\d+)", asm_text):
            base["spills"] = int(m.group(1))
        return base

    def asm_stats(self, asm_text: str, bin_bytes: bytes) -> dict[str, Any] | None:
        if not asm_text:
            return None
        return {
            "gmem_load": len(re.findall(r"\b(?:global_load|buffer_load)\w*", asm_text)),
            "gmem_store": len(re.findall(r"\b(?:global_store|buffer_store)\w*", asm_text)),
            "smem_load": len(re.findall(r"\bds_read\w*", asm_text)),
            "smem_store": len(re.findall(r"\bds_write\w*", asm_text)),
            "mma": len(re.findall(r"\bv_(?:mfma|wmma)\w*", asm_text)),
            "barrier": len(re.findall(r"\bs_(?:barrier|waitcnt)\b", asm_text)),
        }
