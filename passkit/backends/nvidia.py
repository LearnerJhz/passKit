"""NVIDIA backend adapter (~95 lines, L0-L3 with SASS/PTX stats and compute-sanitizer)."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from typing import Any

import torch
from triton.backends.compiler import GPUTarget
from triton.runtime.driver import driver

from . import BackendAdapter


class NvidiaAdapter(BackendAdapter):
    name = "nvidia"
    triton_backend_name = "cuda"
    stage_names = {"ttir": "ttir", "ttgir": "ttgir", "llir": "llir", "asm": "ptx", "bin": "cubin"}
    op_roles = {
        "ttng.warp_group_dot": "mma",
        "ttng.warp_group_dot_wait": "async_wait",
        "ttng.tc_gen5_mma": "mma",
        "ttng.async_tma_copy_global_to_local": "async_copy",
        "ttng.async_tma_copy_local_to_global": "store",
        "ttng.init_barrier": "barrier",
        "ttng.wait_barrier": "barrier",
        "ttng.arrive_barrier": "barrier",
        "ttng.fence_async_shared": "barrier",
    }

    @property
    def torch_device(self) -> str | None:
        return "cuda" if torch.cuda.is_available() else None

    def targets(self) -> list[GPUTarget]:
        return [GPUTarget("cuda", cc, 32) for cc in (80, 86, 89, 90, 100)]

    def current_target(self) -> GPUTarget | None:
        if not torch.cuda.is_available():
            return None
        t = driver.active.get_current_target()
        return t if t.backend == "cuda" else None

    def _cuobjdump(self, bin_bytes: bytes, flag: str) -> str:
        exe = shutil.which("cuobjdump")
        if not exe or not bin_bytes:
            return ""
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(bin_bytes)
            f.flush()
            res = subprocess.run([exe, flag, f.name], capture_output=True, text=True, check=False)
            return res.stdout if res.returncode == 0 else ""

    def resources(self, ck: Any | None, asm_text: str, bin_bytes: bytes, md: dict[str, Any]) -> dict[str, Any]:
        base = super().resources(ck, asm_text, bin_bytes, md)
        if base["regs"] is None and bin_bytes:
            usage = self._cuobjdump(bin_bytes, "-res-usage")
            if m := re.search(r"REG:(\d+)", usage):
                base["regs"] = int(m.group(1))
            if m := re.search(r"STACK:(\d+)", usage):
                base["spills"] = int(m.group(1))
        return base

    def asm_stats(self, asm_text: str, bin_bytes: bytes) -> dict[str, Any] | None:
        if sass := self._cuobjdump(bin_bytes, "-sass"):
            return {
                "source": "sass",
                "gmem_load": len(re.findall(r"\bLDG(?!STS)\b", sass)),
                "gmem_store": len(re.findall(r"\bSTG\b", sass)),
                "async_copy": len(re.findall(r"\b(?:LDGSTS|UTMALDG)\b", sass)),
                "smem_load": len(re.findall(r"\b(?:LDS|LDSM)\b", sass)),
                "smem_store": len(re.findall(r"\bSTS\b", sass)),
                "mma": len(re.findall(r"\b(?:HMMA|WGMMA|HGMMA|QGMMA|IGMMA|UTCHMMA)\b", sass)),
                "barrier": len(re.findall(r"\b(?:BAR|DEPBAR)\b", sass)),
            }
        if not asm_text:
            return None
        return {
            "source": "ptx",
            "gmem_load": len(re.findall(r"\bld\.global\b", asm_text)),
            "gmem_store": len(re.findall(r"\bst\.global\b", asm_text)),
            "async_copy": len(re.findall(r"\bcp\.async\b", asm_text)),
            "smem_load": len(re.findall(r"\b(?:ld\.shared|ldmatrix)\b", asm_text)),
            "smem_store": len(re.findall(r"\bst\.shared\b", asm_text)),
            "mma": len(re.findall(r"\b(?:mma\.sync|wgmma\.mma_async|tcgen05\.mma)\b", asm_text)),
            "barrier": len(re.findall(r"\b(?:bar\.sync|barrier\.sync|cp\.async\.wait_group)\b", asm_text)),
        }

    def sanitizers(self) -> list[str]:
        return ["compute-sanitizer"] if shutil.which("compute-sanitizer") else []

    def run_sanitizer(self, py_cmd: list[str]) -> dict[str, Any]:
        exe = shutil.which("compute-sanitizer")
        if not exe:
            return {"ran": False, "reason": "compute-sanitizer not found"}
        res = subprocess.run(
            [exe, "--tool", "synccheck", "--error-exitcode=99", *py_cmd],
            capture_output=True, text=True, check=False, timeout=120,
        )
        return {"ran": True, "tool": "synccheck", "passed": res.returncode == 0, "returncode": res.returncode}
