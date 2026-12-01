"""Minimal, ergonomic `pk` CLI (~160 lines)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

from .backends import get_adapter, list_adapters, resolve_target
from .core.analyze import diff_fingerprints, extract_fingerprint, format_diff_md, run_blame, run_pass_sweep
from .core.bench import bench_pair
from .core.case import check_identity, load_case, run_trace
from .core.intercept import Plan, compile_isolated


def _kv(raw: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in (raw or "").split(","):
        if "=" in item:
            k, v = [x.strip() for x in item.split("=", 1)]
            out[k] = v.lower() == "true" if v.lower() in ("true", "false") else (int(v) if v.lstrip("-").isdigit() else v)
    return out


def _resolve_exp(ws: Path, exp_or_case: str) -> Path | None:
    p = Path(exp_or_case)
    if p.is_dir():
        return p
    exp_root = ws / "experiments"
    if (exp_root / exp_or_case).is_dir():
        return exp_root / exp_or_case
    hits = sorted(d for d in exp_root.iterdir() if d.is_dir() and exp_or_case in d.name) if exp_root.exists() else []
    return hits[-1] if len(hits) == 1 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pk", description="passKit CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor")

    p_chk = sub.add_parser("check")
    p_chk.add_argument("case")
    p_chk.add_argument("--backend", default=None)
    p_chk.add_argument("--identity", action="store_true")
    p_chk.add_argument("--cut-all", action="store_true")

    p_tr = sub.add_parser("trace")
    p_tr.add_argument("case")
    p_tr.add_argument("--backend", default=None)
    p_tr.add_argument("--side", choices=["both", "triton", "oracle"], default="both")
    p_tr.add_argument("--plan", default=None)

    p_df = sub.add_parser("diff")
    p_df.add_argument("target")
    p_df.add_argument("--backend", default=None)

    p_bl = sub.add_parser("blame")
    p_bl.add_argument("exp")
    p_bl.add_argument("--field", nargs="+", required=True)
    p_bl.add_argument("--backend", default=None)

    p_ps = sub.add_parser("pass-sweep")
    p_ps.add_argument("case")
    p_ps.add_argument("--backend", default=None)
    p_ps.add_argument("--no-bench", action="store_true")

    p_bn = sub.add_parser("bench")
    p_bn.add_argument("case")
    p_bn.add_argument("--mode", choices=["vs-oracle", "graft", "knockout"], default="vs-oracle")
    p_bn.add_argument("--backend", default=None)
    p_bn.add_argument("--plan", default=None)
    p_bn.add_argument("--features", default=None)
    p_bn.add_argument("--rounds", type=int, default=7)

    args = ap.parse_args(argv)
    ws = Path.cwd().resolve()

    if args.cmd == "doctor":
        info = [
            {
                "backend": a.name,
                "offline_targets": [a.format_target(t) for t in a.targets()],
                "live_target": a.format_target(lt) if (lt := a.current_target()) else None,
            }
            for a in list_adapters()
        ]
        print(json.dumps(info, indent=2))
        return 0

    adapter = get_adapter(getattr(args, "backend", None))
    target = resolve_target(adapter)

    if args.cmd == "check":
        case = load_case(args.case, ws)
        sh = case.shapes["dev"][0]
        s, o = case.triton.build_source(case.config, sh)
        u_t = compile_isolated(s, adapter, target, o)
        res: dict[str, Any] = {"case": case.name, "target": adapter.format_target(target), "triton_regs": u_t.resources.get("regs")}
        live = adapter.current_target() == target and adapter.torch_device is not None
        if live:
            inp = case.spec.make_inputs(sh, adapter.torch_device)
            ref = case.spec.reference(inp)
            out_t = case.triton.launch_compiled(u_t.kernel, inp, case.config)
            res["triton_ok"] = bool(torch.allclose(out_t.float(), ref.float(), **case.tol))
        if ora := case.load_oracle(adapter.name):
            so, oo = ora.build_source(case.config, sh, dict(ora.FEATURES))
            u_o = compile_isolated(so, adapter, target, oo)
            res["oracle_regs"] = u_o.resources.get("regs")
            if live:
                inp_o = case.spec.make_inputs(sh, adapter.torch_device)
                out_o = ora.run(inp_o, case.config, dict(ora.FEATURES))
                res["oracle_ok"] = bool(torch.allclose(out_o.float(), case.spec.reference(inp_o).float(), **case.tol))
        if args.identity or args.cut_all:
            res["identity"] = check_identity(case, adapter, target, cut_all=args.cut_all)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "trace":
        exp_dir = run_trace(load_case(args.case, ws), adapter, target, ws, side=args.side, plan=Plan.parse(args.plan))
        print(json.dumps({"exp": exp_dir.name, "dir": str(exp_dir)}, indent=2))
        return 0

    if args.cmd == "diff":
        exp_dir = _resolve_exp(ws, args.target) or run_trace(load_case(args.target, ws), adapter, target, ws)
        ts = json.loads((exp_dir / "triton" / "summary.json").read_text())
        os_ = json.loads((exp_dir / "oracle" / "summary.json").read_text())
        fp_t = extract_fingerprint((exp_dir / "triton" / "ttgir.mlir").read_text(), adapter.op_roles, ts["resources"], ts["asm_stats"])
        fp_o = extract_fingerprint((exp_dir / "oracle" / "ttgir.mlir").read_text(), adapter.op_roles, os_["resources"], os_["asm_stats"])
        print(format_diff_md(diff_fingerprints(fp_t, fp_o)), end="")
        return 0

    if args.cmd == "blame":
        exp_dir = _resolve_exp(ws, args.exp)
        assert exp_dir is not None, f"Experiment not found: {args.exp}"
        meta = json.loads((exp_dir / "meta.json").read_text())
        ad = get_adapter(args.backend or meta["backend"])
        print(json.dumps(run_blame(exp_dir, args.field, ad), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "pass-sweep":
        case = load_case(args.case, ws)
        live = adapter.current_target() == target and adapter.torch_device is not None and not args.no_bench

        def _cb(base: Any, cand: Any, sh: dict[str, int]) -> dict[str, Any]:
            inp = case.spec.make_inputs(sh, adapter.torch_device or "")
            return bench_pair(
                "base", lambda: case.triton.launch_compiled(base.kernel, inp, case.config),
                "drop", lambda: case.triton.launch_compiled(cand.kernel, inp, case.config),
                sha_a=base.sha256, sha_b=cand.sha256, rounds=5,
            )

        print(json.dumps(run_pass_sweep(case, adapter, target, _cb if live else None), indent=2))
        return 0

    if args.cmd == "bench":
        case = load_case(args.case, ws)
        assert adapter.current_target() == target and adapter.torch_device, "Live device required for pk bench"
        sh = case.shapes["dev"][0]
        ora = case.load_oracle(adapter.name)
        cfg = {**(getattr(ora, "TRITON_EQUIV", {}) if ora else {}), **case.config}
        ia, ib = case.spec.make_inputs(sh, adapter.torch_device), case.spec.make_inputs(sh, adapter.torch_device)

        if args.mode == "graft":
            s0, o0 = case.triton.build_source(cfg, sh)
            u0 = compile_isolated(s0, adapter, target, o0)
            s1, o1 = case.triton.build_source(cfg, sh)
            u1 = compile_isolated(s1, adapter, target, o1, plan=Plan.parse(args.plan))
            out = bench_pair("triton", lambda: case.triton.launch_compiled(u0.kernel, ia, cfg),
                             "graft", lambda: case.triton.launch_compiled(u1.kernel, ib, cfg),
                             sha_a=u0.sha256, sha_b=u1.sha256, rounds=args.rounds)
        elif args.mode == "knockout":
            assert ora is not None
            f_full = dict(ora.FEATURES)
            f_ko = {**f_full, **_kv(args.features)}
            sa, oa = ora.build_source(cfg, sh, f_full)
            sb, ob = ora.build_source(cfg, sh, f_ko)
            ua, ub = compile_isolated(sa, adapter, target, oa), compile_isolated(sb, adapter, target, ob)
            out = bench_pair("oracle", lambda: ora.run(ia, cfg, f_full),
                             "knockout", lambda: ora.run(ib, cfg, f_ko),
                             sha_a=ua.sha256, sha_b=ub.sha256, rounds=args.rounds)
        else:
            assert ora is not None
            sa, oa = case.triton.build_source(cfg, sh)
            sb, ob = ora.build_source(cfg, sh, dict(ora.FEATURES))
            ua, ub = compile_isolated(sa, adapter, target, oa), compile_isolated(sb, adapter, target, ob)
            out = bench_pair("triton", lambda: case.triton.launch_compiled(ua.kernel, ia, cfg),
                             "oracle", lambda: ora.run(ib, cfg, dict(ora.FEATURES)),
                             sha_a=ua.sha256, sha_b=ub.sha256, rounds=args.rounds)
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
