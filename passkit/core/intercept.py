"""Dynamic Pass Interceptor, cache-isolated compilation, and identity verification."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Iterator

import triton
from triton import knobs
from triton._C import libtriton
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget

from ..backends import BackendAdapter


def strip_locations(ir_text: str) -> str:
    lines = [
        re.sub(r"\s+loc\([^)]*(?:\([^)]*\)[^)]*)*\)", "", ln).rstrip()
        for ln in ir_text.splitlines()
        if not ln.strip().startswith("#loc")
    ]
    return "\n".join(ln for ln in lines if ln) + "\n"


def match_pass(pattern: str, full_key: str) -> bool:
    if pattern == full_key:
        return True
    base, _, idx = full_key.partition("#")
    p_base, p_sep, p_idx = pattern.partition("#")
    if p_sep and p_idx != idx:
        return False
    fn = base.rsplit(".", 1)[-1]
    stem = fn[4:] if fn.startswith("add_") else fn
    return p_base in (base, fn, stem) or base.endswith("." + p_base)


@dataclass
class Plan:
    drop: set[str] = field(default_factory=set)
    replacements: list[tuple[str, str, str]] = field(default_factory=list)  # ("after:pass", old, new)

    def is_empty(self) -> bool:
        return not self.drop and not self.replacements

    def is_dropped(self, key: str) -> bool:
        return any(match_pass(p, key) for p in self.drop)

    def edits_at(self, pos: str, key: str) -> list[tuple[str, str]]:
        out = []
        for at, old, new in self.replacements:
            kind, _, pat = at.partition(":")
            if kind == pos and match_pass(pat, key):
                out.append((old, new))
        return out

    @classmethod
    def parse(cls, spec: str | None) -> "Plan":
        if not spec or spec.strip() in ("", "none"):
            return cls()
        plan = cls()
        for seg in spec.split(";"):
            seg = seg.strip()
            if seg.startswith("drop="):
                plan.drop.update(x.strip() for x in seg[5:].split(",") if x.strip())
            elif seg.startswith("replace="):
                pos, pat, pair = seg[8:].split(":", 2)
                old, new = pair.split("->", 1)
                plan.replacements.append((f"{pos}:{pat}", old, new))
            else:
                raise ValueError(f"Invalid plan segment: {seg}")
        return plan

    def to_dict(self) -> dict[str, Any]:
        return {"drop": sorted(self.drop), "replacements": self.replacements}


class PassInterceptor:
    def __init__(self) -> None:
        self._mods: list[tuple[str, Any]] = []
        seen: set[int] = set()

        def _scan(prefix: str, obj: Any) -> None:
            for attr in sorted(dir(obj)):
                if not attr.startswith("_") and (sub := getattr(obj, attr, None)) and id(sub) not in seen:
                    if any(x.startswith("add_") for x in dir(sub)):
                        seen.add(id(sub))
                        self._mods.append((f"{prefix}.{attr}", sub))

        _scan("passes", libtriton.passes)
        for b_key in sorted(triton.backends.backends):
            if (v := getattr(libtriton, b_key, None)) and hasattr(v, "passes"):
                _scan(f"{b_key}.passes", v.passes)

        self._orig: dict[tuple[int, str], tuple[Any, Any]] = {}
        self._active = False
        self._counter: Counter[str] = Counter()
        self.calls: list[str] = []
        self._allow: Callable[[str], bool] | None = None
        self._plan = Plan()

    @contextmanager
    def installed(self) -> Iterator["PassInterceptor"]:
        for prefix, m in self._mods:
            for attr in dir(m):
                if attr.startswith("add_"):
                    fn = getattr(m, attr)
                    self._orig[(id(m), attr)] = (m, fn)
                    setattr(m, attr, self._wrap(prefix, attr, fn))
        try:
            yield self
        finally:
            for (_, attr), (m, fn) in self._orig.items():
                setattr(m, attr, fn)
            self._orig.clear()

    def _reset(self, plan: Plan, allow: Callable[[str], bool] | None = None) -> None:
        self._counter = Counter()
        self.calls = []
        self._plan = plan
        self._allow = allow

    def _wrap(self, prefix: str, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def _w(pm: Any, *args: Any, **kw: Any) -> Any:
            if not self._active:
                return fn(pm, *args, **kw)
            short = f"{prefix}.{name}"
            key = f"{short}#{self._counter[short]}"
            self._counter[short] += 1
            if self._allow is not None and not self._allow(key):
                return None
            self.calls.append(key)
            return None if self._plan.is_dropped(key) else fn(pm, *args, **kw)

        return _w

    @staticmethod
    def _reparse(text: str, ctx: Any) -> Any:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.mlir"
            p.write_text(text)
            mod = ir.parse_mlir_module(str(p), ctx)
            mod.context = ctx
            return mod

    def make_hook(self, plan: Plan, *, snapshot_each: bool = False, cut_at: int | None = None) -> tuple[Any, dict[str, Any]]:
        state: dict[str, Any] = {"calls": [], "snapshots": []}
        tag = "" if (plan.is_empty() and not snapshot_each and cut_at is None) else repr((plan.to_dict(), snapshot_each, cut_at))

        def _run_once(orig: Any, mod: Any, md: dict[str, Any], p: Plan, allow: Any = None) -> Any:
            self._active = True
            self._reset(p, allow)
            try:
                return orig(mod, md)
            finally:
                self._active = False

        def _hook(backend: Any = None, stages: Any = None, *_: Any) -> Any:
            if stages is None:
                return (tag, tag)
            if "ttgir" not in stages:
                return None
            orig = stages["ttgir"]

            def _stage(mod: Any, md: dict[str, Any]) -> Any:
                if not snapshot_each and cut_at is None and not plan.replacements:
                    out = _run_once(orig, mod, md, plan)
                    state["calls"] = list(self.calls)
                    return out

                _run_once(orig, self._reparse(mod.str(), mod.context), dict(md), Plan())
                all_keys = list(self.calls)

                if cut_at is not None:
                    pre, suf = set(all_keys[: cut_at + 1]), set(all_keys[cut_at + 1 :])
                    mid = _run_once(orig, mod, dict(md), plan, lambda k: k in pre)
                    out = _run_once(orig, self._reparse(mid.str(), mid.context), md, plan, lambda k: k in suf)
                    state["calls"] = all_keys
                    return out

                active = [k for k in all_keys if not plan.is_dropped(k)]
                cur = mod
                snaps: list[tuple[int, str, str]] = []
                for idx, key in enumerate(all_keys):
                    if plan.is_dropped(key):
                        continue
                    for old, new in plan.edits_at("before", key):
                        cur = self._reparse(cur.str().replace(old, new), cur.context)
                    cur = _run_once(orig, cur, md if key == active[-1] else dict(md), plan, lambda k, tk=key: k == tk)
                    for old, new in plan.edits_at("after", key):
                        cur = self._reparse(cur.str().replace(old, new), cur.context)
                    if snapshot_each:
                        snaps.append((idx, key, cur.str_nodebug()))
                state["calls"] = active
                state["snapshots"] = snaps
                return cur

            stages["ttgir"] = _stage
            return None

        return _hook, state


@dataclass
class CompiledUnit:
    ttgir: str
    ttgir_clean: str
    asm: str
    binary: bytes
    sha256: str
    metadata: dict[str, Any]
    calls: list[str]
    snapshots: list[tuple[int, str, str]]
    resources: dict[str, Any]
    asm_stats: dict[str, Any] | None
    kernel: Any


def compile_isolated(
    src: Any,
    adapter: BackendAdapter,
    target: GPUTarget,
    options: dict[str, Any],
    *,
    plan: Plan | None = None,
    use_interceptor: bool = True,
    snapshot_each: bool = False,
    cut_at: int | None = None,
) -> CompiledUnit:
    prev_cache = os.environ.get("TRITON_CACHE_DIR")
    prev_hook = knobs.runtime.add_stages_inspection_hook
    prev_always = knobs.compilation.always_compile
    calls: list[str] = []
    snaps: list[tuple[int, str, str]] = []

    with tempfile.TemporaryDirectory(prefix="pk_") as tmp:
        os.environ["TRITON_CACHE_DIR"] = tmp
        knobs.compilation.always_compile = True
        try:
            if not use_interceptor:
                knobs.runtime.add_stages_inspection_hook = None
                ck = triton.compile(src, target=target, options=dict(options))
            else:
                ic = PassInterceptor()
                with ic.installed():
                    hook, st = ic.make_hook(plan or Plan(), snapshot_each=snapshot_each, cut_at=cut_at)
                    knobs.runtime.add_stages_inspection_hook = hook
                    ck = triton.compile(src, target=target, options=dict(options))
                    calls, snaps = st["calls"], st["snapshots"]
        finally:
            knobs.runtime.add_stages_inspection_hook = prev_hook
            knobs.compilation.always_compile = prev_always
            if prev_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = prev_cache

    if adapter.current_target() == target:
        try:
            ck._init_handles()
        except Exception:
            pass

    sn = adapter.stage_names
    ttgir = ck.asm.get(sn["ttgir"], "")
    asm = ck.asm.get(sn["asm"], "")
    raw_bin = ck.asm.get(sn["bin"], b"")
    bin_bytes = raw_bin.encode() if isinstance(raw_bin, str) else raw_bin
    md = {k: (str(v) if isinstance(v, GPUTarget) else v) for k, v in ck.metadata._asdict().items() if k != "hash"}
    return CompiledUnit(
        ttgir=ttgir,
        ttgir_clean=strip_locations(ttgir),
        asm=asm,
        binary=bin_bytes,
        sha256=hashlib.sha256(bin_bytes).hexdigest(),
        metadata=md,
        calls=calls,
        snapshots=snaps,
        resources=adapter.resources(ck, asm, bin_bytes, md),
        asm_stats=adapter.asm_stats(asm, bin_bytes),
        kernel=ck,
    )
