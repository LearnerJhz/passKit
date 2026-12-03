"""Thin backend adapter interface and registry."""

from __future__ import annotations

from typing import Any
import triton
from triton.backends.compiler import GPUTarget


class BackendAdapter:
    name: str = ""
    triton_backend_name: str = ""
    stage_names: dict[str, str] = {"ttir": "ttir", "ttgir": "ttgir", "llir": "llir", "asm": "", "bin": ""}
    op_roles: dict[str, str] = {}
    torch_device: str | None = None

    def targets(self) -> list[GPUTarget]:
        raise NotImplementedError

    def current_target(self) -> GPUTarget | None:
        return None

    def format_target(self, t: GPUTarget) -> str:
        return f"{t.backend}:{t.arch}"

    def parse_target(self, spec: str) -> GPUTarget:
        arch_raw = spec.split(":")[1] if ":" in spec else spec
        for t in self.targets():
            if str(t.arch) == arch_raw:
                return t
        arch: int | str = int(arch_raw) if arch_raw.isdigit() else arch_raw
        ws = self.targets()[0].warp_size if self.targets() else 32
        return GPUTarget(self.triton_backend_name, arch, ws)

    def resources(self, ck: Any | None, asm_text: str, bin_bytes: bytes, md: dict[str, Any]) -> dict[str, Any]:
        return {
            "regs": getattr(ck, "n_regs", None) if ck is not None else None,
            "spills": getattr(ck, "n_spills", None) if ck is not None else None,
            "shared_bytes": int(md.get("shared", 0) or 0),
        }

    def asm_stats(self, asm_text: str, bin_bytes: bytes) -> dict[str, Any] | None:
        return None

    def sanitizers(self) -> list[str]:
        return []

    def run_sanitizer(self, py_cmd: list[str]) -> dict[str, Any]:
        return {"ran": False, "reason": "no sanitizer configured"}


_EXTRA_ADAPTERS: dict[str, BackendAdapter] = {}


def register_adapter(adapter: BackendAdapter) -> None:
    _EXTRA_ADAPTERS[adapter.name] = adapter


def unregister_adapter(name: str) -> None:
    _EXTRA_ADAPTERS.pop(name, None)


def _all_adapters() -> dict[str, BackendAdapter]:
    from .amd import AmdAdapter
    from .nvidia import NvidiaAdapter

    return {"nvidia": NvidiaAdapter(), "amd": AmdAdapter(), **_EXTRA_ADAPTERS}


def list_adapters() -> list[BackendAdapter]:
    out = []
    for a in _all_adapters().values():
        t0 = a.targets()[0]
        if any(b.compiler.supports_target(t0) for b in triton.backends.backends.values()):
            out.append(a)
    return out


def get_adapter(name: str | None = None) -> BackendAdapter:
    reg = _all_adapters()
    if name:
        return reg[name]
    for a in list_adapters():
        if a.current_target() is not None:
            return a
    return list_adapters()[0]


def resolve_target(adapter: BackendAdapter, spec: str | None = None) -> GPUTarget:
    if spec:
        return adapter.parse_target(spec)
    return adapter.current_target() or adapter.targets()[0]
