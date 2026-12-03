"""Case/Oracle loader (supporting Python Gluon and TTGIR file Oracles) and experiment tracing."""

from __future__ import annotations

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any

from triton.backends.compiler import GPUTarget

from ..backends import BackendAdapter
from .intercept import CompiledUnit, Plan, compile_isolated


def _load_mod(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TtgirFileOracle:
    """Fallback Oracle backed by a static `.ttgir` file for platforms without Gluon."""

    KIND = "ttgir_file"
    FEATURES: dict[str, Any] = {}
    TRITON_EQUIV: dict[str, Any] = {}

    def __init__(self, path: Path, default_opts: dict[str, Any]) -> None:
        self.path = path
        self.default_opts = default_opts

    def build_source(self, cfg: dict[str, Any], shape: dict[str, int], features: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        opts = {"num_warps": cfg.get("num_warps", self.default_opts.get("num_warps", 4)), "num_stages": cfg.get("num_stages", 1)}
        return str(self.path), opts


class CaseBundle:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.spec = _load_mod(self.root / "case.py", f"pk_{root.name}_spec")
        self.triton = _load_mod(self.root / "triton_impl.py", f"pk_{root.name}_triton")
        self.name: str = getattr(self.spec, "NAME", root.name)
        self.config: dict[str, Any] = dict(self.spec.CONFIG)
        self.config_space: list[dict[str, Any]] = [dict(c) for c in getattr(self.spec, "CONFIG_SPACE", [self.config])]
        self.assumptions: list[str] = list(getattr(self.spec, "ASSUMPTIONS", []))
        self.shapes: dict[str, list[dict[str, int]]] = dict(self.spec.SHAPES)
        self.tol: dict[str, float] = dict(getattr(self.spec, "TOL", {"atol": 1e-2, "rtol": 1e-2}))

    def load_oracle(self, backend_name: str) -> Any | None:
        py_p = self.root / "oracle" / f"{backend_name}.py"
        if py_p.exists():
            return _load_mod(py_p, f"pk_{self.name}_oracle_{backend_name}")
        ir_p = self.root / "oracle" / f"{backend_name}.ttgir"
        if ir_p.exists():
            return TtgirFileOracle(ir_p, self.config)
        return None


def load_case(name_or_path: str | Path, ws: Path | None = None) -> CaseBundle:
    p = Path(name_or_path)
    if not p.exists():
        p = (ws or Path.cwd()) / "cases" / str(name_or_path)
    if not p.exists():
        raise FileNotFoundError(f"Case not found: {name_or_path}")
    return CaseBundle(p)


def check_identity(case: CaseBundle, adapter: BackendAdapter, target: GPUTarget, *, cut_all: bool = False) -> dict[str, Any]:
    sh = case.shapes["dev"][0]
    s0, o0 = case.triton.build_source(case.config, sh)
    native = compile_isolated(s0, adapter, target, o0, use_interceptor=False)
    s1, o1 = case.triton.build_source(case.config, sh)
    hooked = compile_isolated(s1, adapter, target, o1, plan=Plan(), use_interceptor=True)

    ir_ok = native.ttgir_clean == hooked.ttgir_clean
    bin_ok = native.sha256 == hooked.sha256
    md_ok = native.metadata == hooked.metadata
    cuts_ok, cuts_total = 0, 0
    if cut_all:
        cuts_total = max(0, len(hooked.calls) - 1)
        for i in range(cuts_total):
            si, oi = case.triton.build_source(case.config, sh)
            ci = compile_isolated(si, adapter, target, oi, cut_at=i)
            if ci.sha256 == native.sha256 and ci.ttgir_clean == native.ttgir_clean:
                cuts_ok += 1

    return {
        "passed": ir_ok and bin_ok and md_ok and (cuts_ok == cuts_total),
        "ttgir_identical": ir_ok,
        "binary_identical": bin_ok,
        "metadata_identical": md_ok,
        "passes": len(hooked.calls),
        "cuts_ok": f"{cuts_ok}/{cuts_total}" if cut_all else "skipped",
    }


def _save_unit(out_dir: Path, unit: CompiledUnit) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ttgir.mlir").write_text(unit.ttgir_clean)
    if unit.asm:
        (out_dir / "asm.txt").write_text(unit.asm)
    if unit.binary:
        (out_dir / "binary.bin").write_bytes(unit.binary)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {"sha256": unit.sha256, "calls": unit.calls, "resources": unit.resources, "asm_stats": unit.asm_stats},
            indent=2,
        )
    )
    if unit.snapshots:
        pdir = out_dir / "passes"
        pdir.mkdir(exist_ok=True)
        for idx, key, txt in unit.snapshots:
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
            (pdir / f"{idx:03d}-{safe}.mlir").write_text(txt)


def run_trace(
    case: CaseBundle,
    adapter: BackendAdapter,
    target: GPUTarget,
    ws: Path,
    *,
    side: str = "both",
    plan: Plan | None = None,
) -> Path:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_dir = ws / "experiments" / f"{ts}-{case.name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    sh = case.shapes["dev"][0]
    ora = case.load_oracle(adapter.name)

    if side in ("triton", "both"):
        t_cfg = {**(getattr(ora, "TRITON_EQUIV", {}) if ora else {}), **case.config}
        s, o = case.triton.build_source(t_cfg, sh)
        _save_unit(exp_dir / "triton", compile_isolated(s, adapter, target, o, plan=plan, snapshot_each=True))

    if side in ("oracle", "both") and ora is not None:
        s, o = ora.build_source(case.config, sh, dict(ora.FEATURES))
        _save_unit(exp_dir / "oracle", compile_isolated(s, adapter, target, o, snapshot_each=False))

    (exp_dir / "meta.json").write_text(
        json.dumps({"case": case.name, "backend": adapter.name, "target": adapter.format_target(target)}, indent=2)
    )
    return exp_dir
