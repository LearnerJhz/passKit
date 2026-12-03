"""Template backend adapter for onboarding a new GPU vendor (<50 lines).

Copy this file to `passkit/backends/<vendor>.py`, fill in `targets()`, `stage_names`,
and `op_roles`, then register via `register_adapter()` or `_all_adapters()`.
Do NOT modify anything in `passkit/core/`.
"""

from __future__ import annotations

from typing import Any
from triton.backends.compiler import GPUTarget

from . import BackendAdapter


class TemplateAdapter(BackendAdapter):
    # L0 (Required): Offline compilation & TTGIR analysis
    name = "template"
    triton_backend_name = ""  # e.g. Triton target backend key
    stage_names = {"ttir": "ttir", "ttgir": "ttgir", "llir": "llir", "asm": "", "bin": ""}
    op_roles: dict[str, str] = {
        # Map vendor dialect ops -> "load" | "store" | "async_copy" | "async_wait" | "mma" | "barrier"
    }

    # L1 (Optional): Live PyTorch execution & benchmarking
    torch_device: str | None = None

    def targets(self) -> list[GPUTarget]:
        # Return supported GPUTarget(backend, arch, warp_size) entries
        raise NotImplementedError("Fill in supported GPUTarget list")

    def current_target(self) -> GPUTarget | None:
        return None

    # L2 (Optional): Assembly instruction breakdown & register/spill extraction
    def asm_stats(self, asm_text: str, bin_bytes: bytes) -> dict[str, Any] | None:
        return None
