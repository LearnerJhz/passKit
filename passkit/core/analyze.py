"""Decision Fingerprint extraction, structured Diff, Anchor Slice, Blame, and Pass-Sweep."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import yaml

from ..backends import BackendAdapter
from .case import CaseBundle
from .intercept import Plan, compile_isolated
from .ir import classify_op, normalize_layout, parse_ttgir, trace_ptr_arg


def extract_fingerprint(
    ir_text: str,
    extra_roles: dict[str, str] | None = None,
    resources: dict[str, Any] | None = None,
    asm_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parsed = parse_ttgir(ir_text)
    hdr = parsed["header"]
    d1_mem: dict[str, Any] = {}
    d1_mma: dict[str, Any] = {}
    d2_bufs: dict[str, Any] = {}
    opaque: set[str] = set()

    conv_total, conv_loop, subslice_loop, mma_loop, async_cnt, ws_cnt = 0, 0, 0, 0, 0, 0
    waits: list[int] = []
    max_bufs = 1

    for op in parsed["ops"]:
        role = classify_op(op.op_name, extra_roles)
        if role == "opaque":
            opaque.add(op.op_name)
        elif role == "convert_layout":
            conv_total += 1
            conv_loop += int(op.in_loop)
        elif role == "warp_specialize":
            ws_cnt += 1
        elif role == "smem_subslice" and op.in_loop:
            subslice_loop += 1
        elif role == "async_wait":
            if m := re.search(r"num\s*=\s*(\d+)", op.line):
                waits.append(int(m.group(1)))

        if role in ("load", "store", "async_copy"):
            if role == "async_copy":
                async_cnt += 1
            idx = next((i for opnd in op.operands if (i := trace_ptr_arg(opnd, parsed, extra_roles)) is not None), None)
            kind = "load" if role != "store" else "store"
            key = f"ptr{idx}.{kind}" if idx is not None else f"mem.{kind}"
            ent = d1_mem.setdefault(key, {"async": False, "layout": "none", "shape": []})
            if role == "async_copy":
                ent["async"] = True
            if op.tensors:
                sh, _, enc = next((t for t in reversed(op.tensors) if not t[1].startswith("!tt.ptr")), op.tensors[-1])
                ent["layout"] = normalize_layout(hdr, tuple(sh), enc, False)
                ent["shape"] = sh

        elif role in ("mma", "reduce"):
            idx_m = len(d1_mma)
            if role == "mma" and op.in_loop:
                mma_loop += 1
            if op.tensors:
                sh_o, _, enc_o = op.tensors[-1]
                sh_a, _, enc_a = op.tensors[0]
                d1_mma[f"{role}{idx_m}"] = {
                    "out_layout": normalize_layout(hdr, tuple(sh_o), enc_o, False),
                    "in_layout": normalize_layout(hdr, tuple(sh_a), enc_a, False),
                    "in_shape": sh_a,
                }

        elif role == "smem_alloc" and op.memdescs:
            sh, _, enc = op.memdescs[-1]
            nb = sh[0] if len(sh) >= 3 and sh[0] <= 8 else 1
            max_bufs = max(max_bufs, nb)
            d2_bufs[f"buf{len(d2_bufs)}"] = {
                "shape": sh,
                "buffers": nb,
                "layout": normalize_layout(hdr, tuple(sh), enc, True),
            }

    return {
        "module": {
            "num_warps": parsed["attrs"].get("ttg.num-warps"),
            "warp_size": parsed["attrs"].get("ttg.threads-per-warp"),
            "shared_bytes": (resources or {}).get("shared_bytes", parsed["attrs"].get("ttg.shared", 0)),
        },
        "D1": {"memory": d1_mem, "compute": d1_mma, "convert_total": conv_total, "convert_in_loop": conv_loop},
        "D2": {"buffers": d2_bufs, "max_ring_buffers": max_bufs},
        "D3": {"has_async_copy": async_cnt > 0, "wait_counts": sorted(set(waits)), "loop_iter_args": parsed["loop_iter_counts"]},
        "D4": {"warp_specialize": ws_cnt > 0, "pingpong": "pingpong" in ir_text.lower()},
        "D5": {"mma_ops_in_loop": mma_loop, "subslice_in_loop": subslice_loop, "subslice_prefetch": subslice_loop > 0 and mma_loop >= 2},
        "L2": {"resources": resources or {}, "asm": asm_stats or {}},
        "opaque_ops": sorted(opaque),
    }


def slice_anchor(ir_text: str, anchor: str, extra_roles: dict[str, str] | None = None) -> str:
    parsed = parse_ttgir(ir_text)
    matched = []
    comp_idx, buf_idx = 0, 0
    for op in parsed["ops"]:
        role = classify_op(op.op_name, extra_roles)
        tag = ""
        if role in ("load", "store", "async_copy"):
            idx = next((i for opnd in op.operands if (i := trace_ptr_arg(opnd, parsed, extra_roles)) is not None), None)
            kind = "load" if role != "store" else "store"
            tag = f"ptr{idx}.{kind}" if idx is not None else f"mem.{kind}"
        elif role in ("mma", "reduce"):
            tag = f"{role}{comp_idx}"
            comp_idx += 1
        elif role == "smem_alloc":
            tag = f"buf{buf_idx}"
            buf_idx += 1
        if tag == anchor or anchor in op.line:
            for opnd in op.operands:
                if d := parsed["defs"].get(opnd):
                    matched.append(f"  [def] {d.line}")
            matched.append(f"  [op]  {op.line}")
    hdr = parsed["header"] + "\n" if parsed["header"] else ""
    return hdr + ("\n".join(dict.fromkeys(matched)) if matched else f"No ops matched anchor: {anchor}") + "\n"


def _flatten(prefix: str, obj: Any, out: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else k, v, out)
    else:
        out[prefix] = obj


def diff_fingerprints(fp_t: dict[str, Any], fp_o: dict[str, Any], *, only_diffs: bool = True) -> list[dict[str, Any]]:
    ft: dict[str, Any] = {}
    fo: dict[str, Any] = {}
    for sec in ("module", "D1", "D2", "D3", "D4", "D5", "L2"):
        _flatten(sec, fp_t.get(sec, {}), ft)
        _flatten(sec, fp_o.get(sec, {}), fo)
    rows = []
    for k in sorted(set(ft) | set(fo)):
        vt, vo = ft.get(k, "<absent>"), fo.get(k, "<absent>")
        if not only_diffs or vt != vo:
            rows.append({"field": k, "triton": vt, "oracle": vo, "equal": vt == vo})
    return rows


def format_diff_md(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No fingerprint differences found.\n"
    short = lambda v: (str(v)[:65] + "...") if len(str(v)) > 68 else str(v)
    lines = ["| Field | Triton | Oracle |", "| :--- | :--- | :--- |"]
    for r in rows:
        lines.append(f"| `{r['field']}` | `{short(r['triton'])}` | `{short(r['oracle'])}` |")
    return "\n".join(lines) + "\n"


def _get_field(fp: dict[str, Any], path: str) -> Any:
    cur: Any = fp
    for p in path.split("."):
        cur = cur.get(p) if isinstance(cur, dict) else None
    if cur is not None:
        return cur
    flat: dict[str, Any] = {}
    _flatten("", fp, flat)
    return flat.get(path)


def run_blame(exp_dir: Path, fields: list[str], adapter: BackendAdapter) -> list[dict[str, Any]]:
    pdir = exp_dir / "triton" / "passes"
    snaps = [(f.stem, extract_fingerprint(f.read_text(), adapter.op_roles)) for f in sorted(pdir.glob("*.mlir"))]
    ora_p = exp_dir / "oracle" / "ttgir.mlir"
    ora_fp = extract_fingerprint(ora_p.read_text(), adapter.op_roles) if ora_p.exists() else None

    out = []
    for fld in fields:
        ora_v = _get_field(ora_fp, fld) if ora_fp else None
        changes = []
        prev = "<init>"
        matched, overwritten = None, None
        for name, fp in snaps:
            val = _get_field(fp, fld)
            if val != prev:
                changes.append({"step": name, "value": val})
                if ora_v is not None and val == ora_v:
                    matched = name
                elif matched and ora_v is not None and val != ora_v:
                    overwritten = name
                prev = val
        final_v = changes[-1]["value"] if changes else None
        cause = (
            "equal_to_oracle" if ora_v is not None and final_v == ora_v
            else "② overwritten_by_later_pass" if overwritten
            else "① pass_choice_or_untriggered" if len(changes) > 1
            else "③_or_④ never_transformed"
        )
        out.append(
            {
                "field": fld,
                "oracle": ora_v,
                "final_triton": final_v,
                "root_cause_hint": cause,
                "overwritten_at": overwritten,
                "trajectory": changes,
            }
        )
    return out


DEFAULT_OPTIONAL_STEMS = {
    "prefetch", "optimize_thread_locality", "fuse_nested_loops", "combine_tensor_select_and_if",
    "coalesce_async_copy", "reduce_data_duplication", "reorder_instructions",
    "hoist_layout_conversions", "sink_layout_conversions", "in_thread_transpose",
}


def load_optional_stems(ws: Path | None, backend_name: str) -> set[str]:
    if ws is None:
        return set(DEFAULT_OPTIONAL_STEMS)
    stems: set[str] = set()
    for sub in ("common", backend_name):
        p = ws / "knowledge" / sub / "pass_catalog.yaml"
        if p.exists():
            for item in yaml.safe_load(p.read_text()) or []:
                if item.get("optional"):
                    fn = str(item["key"]).rsplit(".", 1)[-1]
                    stems.add(fn[4:] if fn.startswith("add_") else fn)
    return stems or set(DEFAULT_OPTIONAL_STEMS)


def run_pass_sweep(
    case: CaseBundle,
    adapter: BackendAdapter,
    target: Any,
    bench_cb: Any = None,
    ws: Path | None = None,
) -> list[dict[str, Any]]:
    opt_stems = load_optional_stems(ws or case.root.parent.parent, adapter.name)
    sh = case.shapes["dev"][0]
    s0, o0 = case.triton.build_source(case.config, sh)
    base = compile_isolated(s0, adapter, target, o0)
    rows = []
    for key in base.calls:
        fn = key.partition("#")[0].rsplit(".", 1)[-1]
        stem = fn[4:] if fn.startswith("add_") else fn
        if stem not in opt_stems:
            continue
        si, oi = case.triton.build_source(case.config, sh)
        cand = compile_isolated(si, adapter, target, oi, plan=Plan(drop={key}))
        changed = cand.sha256 != base.sha256
        item: dict[str, Any] = {
            "pass": key,
            "binary_changed": changed,
            "regs": f"{base.resources.get('regs')} -> {cand.resources.get('regs')}",
        }
        if changed and bench_cb is not None:
            item["timing"] = bench_cb(base, cand, sh)
        rows.append(item)
    return rows
