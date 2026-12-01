"""TTGIR text parser, op role taxonomy, SSA anchor tracing, and F2 LinearLayout normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
import functools
from pathlib import Path
import re
import tempfile
from typing import Any

import triton
from triton._C import libtriton
from triton._C.libtriton import gluon_ir, ir

CORE_ROLES: dict[str, str] = {
    "tt.load": "load",
    "tt.descriptor_load": "load",
    "tt.store": "store",
    "tt.descriptor_store": "store",
    "tt.atomic_rmw": "store",
    "ttg.async_copy_global_to_local": "async_copy",
    "ttg.async_commit_group": "async_commit",
    "ttg.async_wait": "async_wait",
    "tt.dot": "mma",
    "tt.dot_scaled": "mma",
    "tt.reduce": "reduce",
    "ttg.convert_layout": "convert_layout",
    "ttg.local_alloc": "smem_alloc",
    "ttg.local_dealloc": "smem_dealloc",
    "ttg.local_load": "smem_load",
    "ttg.local_store": "smem_store",
    "ttg.memdesc_subslice": "smem_subslice",
    "ttg.memdesc_index": "smem_subslice",
    "ttg.local_barrier": "barrier",
    "gpu.barrier": "barrier",
    "ttg.warp_specialize": "warp_specialize",
    "tt.addptr": "ptr",
    "tt.splat": "ptr",
    "tt.broadcast": "ptr",
    "tt.expand_dims": "ptr",
    "tt.reshape": "ptr",
    "tt.trans": "ptr",
    "tt.make_tensor_ptr": "ptr",
    "tt.advance": "ptr",
}

BENIGN_OPS = {
    "module", "tt.func", "tt.return", "tt.reduce.return", "tt.scan.return", "tt.call",
    "tt.get_program_id", "tt.get_num_programs", "tt.make_range", "tt.fp_to_fp", "tt.bitcast",
    "tt.extern_elementwise", "tt.assert", "tt.print", "ttg.warp_yield", "ttg.warp_return",
}


def classify_op(op_name: str, extra: dict[str, str] | None = None) -> str:
    if op_name in CORE_ROLES:
        return CORE_ROLES[op_name]
    if extra and op_name in extra:
        return extra[op_name]
    if op_name in BENIGN_OPS or op_name.startswith(("arith.", "math.", "scf.", "cf.", "ub.", "builtin.")):
        return "benign"
    return "opaque"


@dataclass
class OpNode:
    results: list[str]
    op_name: str
    operands: list[str]
    line: str
    tensors: list[tuple[list[int], str, str]] = field(default_factory=list)
    memdescs: list[tuple[list[int], str, str]] = field(default_factory=list)
    in_loop: bool = False


def _extract_types(line: str, prefix: str) -> list[tuple[list[int], str, str]]:
    out: list[tuple[list[int], str, str]] = []
    pos = 0
    while (idx := line.find(prefix, pos)) != -1:
        lt = idx + len(prefix) - 1
        depth, end = 0, lt
        while end < len(line):
            depth += (line[end] == "<") - (line[end] == ">")
            if depth == 0:
                payload = line[lt + 1 : end]
                parts, cur, d2 = [], [], 0
                for ch in payload:
                    d2 += (ch in "<[{") - (ch in ">]}")
                    if ch == "," and d2 == 0:
                        parts.append("".join(cur).strip())
                        cur = []
                    else:
                        cur.append(ch)
                if cur:
                    parts.append("".join(cur).strip())
                dims = parts[0].split("x") if parts else []
                if len(dims) >= 2 and all(x.isdigit() for x in dims[:-1]):
                    out.append(([int(x) for x in dims[:-1]], dims[-1], parts[1] if len(parts) > 1 else ""))
                break
            end += 1
        pos = end + 1
    return out


def parse_ttgir(ir_text: str) -> dict[str, Any]:
    aliases: dict[str, str] = {}
    for ln in ir_text.splitlines():
        s = ln.strip()
        if s.startswith("#") and "=" in s and not s.startswith("#loc"):
            k, v = s.split("=", 1)
            aliases[k.strip()] = v.strip()

    ordered = sorted(aliases.items(), key=lambda kv: -len(kv[0]))

    def _expand(txt: str) -> str:
        for _ in range(4):
            prev = txt
            for k, v in ordered:
                txt = re.sub(rf"{re.escape(k)}(?![A-Za-z0-9_])", lambda _, val=v: val, txt)
            if txt == prev:
                break
        return txt

    for k in list(aliases):
        aliases[k] = _expand(aliases[k])

    mod_attrs: dict[str, Any] = {}
    mod_hdr = ""
    func_args: list[tuple[str, str]] = []
    ops: list[OpNode] = []
    ssa_defs: dict[str, OpNode] = {}
    iter_origins: dict[str, str] = {}
    loop_iter_counts: list[int] = []
    brace, loop_brace = 0, None

    for raw in ir_text.splitlines():
        s = re.sub(r"\s+loc\([^)]*(?:\([^)]*\)[^)]*)*\)", "", raw).strip()
        if not s or s.startswith(("//", "#")):
            continue
        if s.startswith("module attributes"):
            mod_hdr = s.rstrip("{").strip()
            for m in re.finditer(r'"([^"]+)"\s*=\s*(-?\d+)', s):
                mod_attrs[m.group(1)] = int(m.group(2))
            brace += s.count("{") - s.count("}")
            continue
        if s.startswith("tt.func"):
            if m_fn := re.search(r"@\w+\((.*)\)", s):
                for ma in re.finditer(r"(%\w+)\s*:\s*([^,{]+)", m_fn.group(1)):
                    func_args.append((ma.group(1), ma.group(2).strip()))
            brace += s.count("{") - s.count("}")
            continue

        next_brace = brace + s.count("{") - s.count("}")
        if loop_brace is not None and next_brace < loop_brace:
            loop_brace = None
            brace = next_brace
            continue

        lhs, rhs = ("", s)
        if "=" in s and s.lstrip().startswith("%"):
            lhs, rhs = [x.strip() for x in s.split("=", 1)]
        results = [r.split(":")[0].strip() for r in lhs.split(",") if r.strip()] if lhs else []
        m_op = re.match(r'^"?([A-Za-z0-9_.]+)"?\b(.*)$', rhs)
        if not m_op:
            brace = next_brace
            continue

        op_name, rest = m_op.group(1), m_op.group(2)
        exp = _expand(s)
        if op_name == "scf.for":
            origins = []
            if mi := re.search(r"iter_args\(([^)]*)\)", s):
                pairs = [p.split("=") for p in mi.group(1).split(",") if "=" in p]
                for ia, iv in pairs:
                    iter_origins[ia.strip()] = iv.strip()
                    origins.append(iv.strip())
                loop_iter_counts.append(len(pairs))
            loop_brace = next_brace
            brace = next_brace
            node = OpNode(results, op_name, origins, exp, in_loop=False)
        else:
            brace = next_brace
            opnds = re.findall(r"%[A-Za-z0-9_#]+", rest.split(":", 1)[0].split("{", 1)[0])
            node = OpNode(results, op_name, opnds, exp, _extract_types(exp, "tensor<"), _extract_types(exp, "!ttg.memdesc<"), loop_brace is not None)

        ops.append(node)
        for r in results:
            ssa_defs[r] = node

    return {
        "header": mod_hdr,
        "attrs": mod_attrs,
        "args": func_args,
        "ops": ops,
        "defs": ssa_defs,
        "origins": iter_origins,
        "loop_iter_counts": loop_iter_counts,
    }


def trace_ptr_arg(ssa: str, parsed: dict[str, Any], extra: dict[str, str] | None = None) -> int | None:
    arg_map = {n: i for i, (n, ty) in enumerate(parsed["args"]) if "ptr" in ty or "tensordesc" in ty}
    seen, q = set(), [ssa]
    while q:
        cur = q.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        if cur in arg_map:
            return arg_map[cur]
        if cur in parsed["origins"]:
            q.append(parsed["origins"][cur])
        if (d := parsed["defs"].get(cur)) and (classify_op(d.op_name, extra) == "ptr" or d.op_name == "scf.for"):
            q.extend(d.operands)
    return None


_CTX: tuple[Any, Any] | None = None


@functools.lru_cache(maxsize=1024)
def normalize_layout(header: str, shape: tuple[int, ...], encoding: str, is_shared: bool) -> str:
    global _CTX
    if not encoding.startswith("#"):
        return "none"
    eff = list(shape)
    if is_shared and len(eff) >= 3:
        m_ord = re.search(r"order\s*=\s*\[([^\]]*)\]", encoding)
        ord_len = len([x for x in m_ord.group(1).split(",") if x.strip()]) if m_ord else 0
        if ord_len and len(eff) == ord_len + 1 or (eff[0] & (eff[0] - 1)) != 0:
            eff = eff[1:]
    if not eff or any(d <= 0 or (d & (d - 1)) != 0 for d in eff):
        return f"RAW({encoding})"

    if _CTX is None:
        ctx = ir.context()
        ir.load_dialects(ctx)
        for bk in triton.backends.backends:
            if (vm := getattr(libtriton, bk, None)) and hasattr(vm, "load_dialects"):
                vm.load_dialects(ctx)
        _CTX = (ctx, gluon_ir.GluonOpBuilder(ctx))
    ctx, bld = _CTX

    hdr = header or 'module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32}'
    dims = "x".join(map(str, eff))
    body = (
        f"%0 = ttg.local_alloc : () -> !ttg.memdesc<{dims}xf16, {encoding}, #ttg.shared_memory, mutable>"
        if is_shared
        else ""
    )
    sig = "" if is_shared else f"%a: tensor<{dims}xf16, {encoding}>"
    snippet = f"{hdr} {{\n  tt.func @p({sig}) {{\n    {body}\n    tt.return\n  }}\n}}\n"

    try:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p.ttgir"
            p.write_text(snippet)
            mod = ir.parse_mlir_module(str(p), ctx)
            if is_shared:
                walked: list[Any] = []
                mod.walk(lambda op: walked.append(op))
                op0 = next(o for o in walked if o.get_name() == "ttg.local_alloc")
                py_l = bld.get_gluon_layout_from_memdesc(op0.get_result(0))
                if type(py_l).__name__ == "PaddedSharedLayout":
                    return f"PADDED({py_l.interval_padding_pairs},{py_l.offset_bases})"
                ll = bld.to_linear_layout(py_l._to_ir(bld), eff[-getattr(py_l, "rank", len(eff)) :])
                return f"SLL(off={ll.offset_bases},blk={ll.block_bases},align={ll.alignment})"
            py_l = bld.get_gluon_layout_from_tensor(mod.get_function("p").args(0))
            ll = bld.to_linear_layout(py_l._to_ir(bld), eff)
            return f"DLL(reg={ll.reg_bases},lane={ll.lane_bases},warp={ll.warp_bases})"
    except Exception:
        return f"RAW({encoding})"
