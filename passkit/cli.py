"""Minimal, ergonomic `pk` CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

from .backends import get_adapter, list_adapters, resolve_target
from .core.analyze import diff_fingerprints, extract_fingerprint, format_diff_md, run_blame, run_pass_sweep, slice_anchor
from .core.bench import bench_pair
from .core.case import check_identity, load_case, run_trace
from .core.intercept import Plan, compile_isolated
from .core.verify import check_guard_diff, run_config_sweep, run_corpus, run_verify, save_record


def _kv(raw: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in (raw or "").split(","):
        if "=" in item:
            k, v = [x.strip() for x in item.split("=", 1)]
            out[k] = v.lower() == "true" if v.lower() in ("true", "false") else (int(v) if v.lstrip("-").isdigit() else v)
    return out


def _resolve_exp(ws: Path, exp_or_case: str, *, need: str | None = None) -> Path | None:
    p = Path(exp_or_case)
    if p.is_dir() and (need is None or (p / need).exists()):
        return p
    exp_root = ws / "experiments"
    if (exp_root / exp_or_case).is_dir() and (need is None or (exp_root / exp_or_case / need).exists()):
        return exp_root / exp_or_case
    hits = (
        sorted(d for d in exp_root.iterdir() if d.is_dir() and exp_or_case in d.name and (need is None or (d / need).exists()))
        if exp_root.exists() else []
    )
    return hits[-1] if hits else None


def _run_bench_mode(
    ws: Path, case_name: str, backend_name: str | None, mode: str,
    plan_str: str | None, features_str: str | None, rounds: int,
) -> tuple[dict[str, Any], str, str, str, str]:
    adapter = get_adapter(backend_name)
    target = resolve_target(adapter)
    assert adapter.current_target() == target and adapter.torch_device, "Live device required for pk bench"
    case = load_case(case_name, ws)
    sh = case.shapes["dev"][0]
    ora = case.load_oracle(adapter.name)
    cfg = {**(getattr(ora, "TRITON_EQUIV", {}) if ora else {}), **case.config}
    ia, ib = case.spec.make_inputs(sh, adapter.torch_device), case.spec.make_inputs(sh, adapter.torch_device)

    if mode == "graft":
        s0, o0 = case.triton.build_source(cfg, sh)
        u0 = compile_isolated(s0, adapter, target, o0)
        s1, o1 = case.triton.build_source(cfg, sh)
        u1 = compile_isolated(s1, adapter, target, o1, plan=Plan.parse(plan_str))
        out = bench_pair("triton", lambda: case.triton.launch_compiled(u0.kernel, ia, cfg),
                         "graft", lambda: case.triton.launch_compiled(u1.kernel, ib, cfg),
                         sha_a=u0.sha256, sha_b=u1.sha256, rounds=rounds)
        return out, case.name, adapter.name, adapter.format_target(target), f"{u0.sha256}:{u1.sha256}"
    if mode == "knockout":
        assert ora is not None
        f_full = dict(ora.FEATURES)
        f_ko = {**f_full, **_kv(features_str)}
        sa, oa = ora.build_source(cfg, sh, f_full)
        sb, ob = ora.build_source(cfg, sh, f_ko)
        ua, ub = compile_isolated(sa, adapter, target, oa), compile_isolated(sb, adapter, target, ob)
        fn_a = (lambda: ora.launch_compiled(ua.kernel, ia, cfg)) if hasattr(ora, "launch_compiled") else (lambda: ora.run(ia, cfg, f_full))
        fn_b = (lambda: ora.launch_compiled(ub.kernel, ib, cfg)) if hasattr(ora, "launch_compiled") else (lambda: ora.run(ib, cfg, f_ko))
        out = bench_pair("oracle", fn_a, "knockout", fn_b, sha_a=ua.sha256, sha_b=ub.sha256, rounds=rounds)
        return out, case.name, adapter.name, adapter.format_target(target), f"{ua.sha256}:{ub.sha256}"
    assert ora is not None
    sa, oa = case.triton.build_source(cfg, sh)
    sb, ob = ora.build_source(cfg, sh, dict(ora.FEATURES))
    ua, ub = compile_isolated(sa, adapter, target, oa), compile_isolated(sb, adapter, target, ob)
    fn_o = (lambda: ora.launch_compiled(ub.kernel, ib, cfg)) if hasattr(ora, "launch_compiled") else (lambda: ora.run(ib, cfg, dict(ora.FEATURES)))
    out = bench_pair("triton", lambda: case.triton.launch_compiled(ua.kernel, ia, cfg),
                     "oracle", fn_o, sha_a=ua.sha256, sha_b=ub.sha256, rounds=rounds)
    return out, case.name, adapter.name, adapter.format_target(target), f"{ua.sha256}:{ub.sha256}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pk", description="passKit CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor")

    p_chk = sub.add_parser("check")
    p_chk.add_argument("case")
    p_chk.add_argument("--backend", default=None)
    p_chk.add_argument("--plan", default=None)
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

    p_sl = sub.add_parser("slice")
    p_sl.add_argument("exp")
    p_sl.add_argument("--anchor", required=True)
    p_sl.add_argument("--side", choices=["triton", "oracle"], default="triton")

    p_bl = sub.add_parser("blame")
    p_bl.add_argument("exp")
    p_bl.add_argument("--field", nargs="+", required=True)
    p_bl.add_argument("--backend", default=None)

    p_ps = sub.add_parser("pass-sweep")
    p_ps.add_argument("case")
    p_ps.add_argument("--backend", default=None)
    p_ps.add_argument("--no-bench", action="store_true")

    p_sw = sub.add_parser("sweep")
    p_sw.add_argument("case")
    p_sw.add_argument("--backend", default=None)
    p_sw.add_argument("--rounds", type=int, default=5)

    p_bn = sub.add_parser("bench")
    p_bn.add_argument("case")
    p_bn.add_argument("--mode", choices=["vs-oracle", "graft", "knockout"], default="vs-oracle")
    p_bn.add_argument("--backend", default=None)
    p_bn.add_argument("--plan", default=None)
    p_bn.add_argument("--features", default=None)
    p_bn.add_argument("--rounds", type=int, default=7)
    p_bn.add_argument("--save", action="store_true")
    p_bn.add_argument("--exp", default=None)

    p_rp = sub.add_parser("replay")
    p_rp.add_argument("exp")

    p_vf = sub.add_parser("verify")
    p_vf.add_argument("case")
    p_vf.add_argument("--backend", default=None)
    p_vf.add_argument("--plan", default=None)
    p_vf.add_argument("--sanitizer", action="store_true")

    p_cp = sub.add_parser("corpus")
    p_cp.add_argument("cases", nargs="*")
    p_cp.add_argument("--plan", required=True)
    p_cp.add_argument("--backend", default=None)

    p_gd = sub.add_parser("guard-diff")
    p_gd.add_argument("--rule", required=True)
    p_gd.add_argument("--repo", default=".")

    args = ap.parse_args(argv)
    ws = Path.cwd().resolve()

    if args.cmd == "doctor":
        info = [
            {
                "backend": a.name,
                "offline_targets": [a.format_target(t) for t in a.targets()],
                "live_target": a.format_target(lt) if (lt := a.current_target()) else None,
                "sanitizers": a.sanitizers(),
            }
            for a in list_adapters()
        ]
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "replay":
        exp_dir = _resolve_exp(ws, args.exp, need="record.json")
        assert exp_dir is not None, f"Record not found for: {args.exp}"
        rec = json.loads((exp_dir / "record.json").read_text())
        results = [
            _run_bench_mode(ws, r["case"], r["backend"], r["mode"], r["plan"] or None, r["features"] or None, r["rounds"])[0]
            for r in rec["runs"]
        ]
        print(json.dumps({"exp": exp_dir.name, "replayed": results}, indent=2))
        return 0

    if args.cmd == "corpus":
        ads = [get_adapter(args.backend)] if args.backend else list_adapters()
        print(json.dumps(run_corpus(ws, ads, Plan.parse(args.plan), args.cases or None), indent=2))
        return 0

    if args.cmd == "guard-diff":
        res_gd = check_guard_diff(Path(args.repo).resolve(), args.rule)
        print(json.dumps(res_gd, indent=2))
        return 0 if res_gd["passed"] else 1

    adapter = get_adapter(getattr(args, "backend", None))
    target = resolve_target(adapter)

    if args.cmd == "check":
        case = load_case(args.case, ws)
        sh = case.shapes["dev"][0]
        s, o = case.triton.build_source(case.config, sh)
        u_t = compile_isolated(s, adapter, target, o, plan=Plan.parse(args.plan))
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
            if live and hasattr(ora, "run"):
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
        exp_dir = _resolve_exp(ws, args.target, need="triton/summary.json") or run_trace(load_case(args.target, ws), adapter, target, ws)
        meta = json.loads((exp_dir / "meta.json").read_text()) if (exp_dir / "meta.json").exists() else {}
        ad = get_adapter(args.backend or meta.get("backend"))
        ts = json.loads((exp_dir / "triton" / "summary.json").read_text())
        os_ = json.loads((exp_dir / "oracle" / "summary.json").read_text())
        fp_t = extract_fingerprint((exp_dir / "triton" / "ttgir.mlir").read_text(), ad.op_roles, ts["resources"], ts["asm_stats"])
        fp_o = extract_fingerprint((exp_dir / "oracle" / "ttgir.mlir").read_text(), ad.op_roles, os_["resources"], os_["asm_stats"])
        print(format_diff_md(diff_fingerprints(fp_t, fp_o)), end="")
        return 0

    if args.cmd == "slice":
        exp_dir = _resolve_exp(ws, args.exp, need="meta.json")
        assert exp_dir is not None, f"Experiment not found: {args.exp}"
        meta = json.loads((exp_dir / "meta.json").read_text())
        ad = get_adapter(meta["backend"])
        ir_txt = (exp_dir / args.side / "ttgir.mlir").read_text()
        print(slice_anchor(ir_txt, args.anchor, ad.op_roles), end="")
        return 0

    if args.cmd == "blame":
        exp_dir = _resolve_exp(ws, args.exp, need="triton/passes")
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

        print(json.dumps(run_pass_sweep(case, adapter, target, _cb if live else None, ws=ws), indent=2))
        return 0

    if args.cmd == "sweep":
        print(json.dumps(run_config_sweep(load_case(args.case, ws), adapter, target, rounds=args.rounds), indent=2))
        return 0

    if args.cmd == "bench":
        out, cname, bname, tstr, shas = _run_bench_mode(ws, args.case, args.backend, args.mode, args.plan, args.features, args.rounds)
        if args.save or args.exp:
            sha_a, sha_b = shas.split(":", 1)
            exp_d = _resolve_exp(ws, args.exp) if args.exp else None
            rec_p = save_record(
                ws, case_name=cname, backend_name=bname, target_str=tstr, mode=args.mode,
                plan_spec=args.plan, features_spec=args.features, rounds=args.rounds,
                sha_a=sha_a, sha_b=sha_b, timing=out, exp_dir=exp_d,
            )
            out["record"] = str(rec_p.relative_to(ws))
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "verify":
        res_vf = run_verify(load_case(args.case, ws), adapter, target, ws, plan=Plan.parse(args.plan), use_sanitizer=args.sanitizer)
        print(json.dumps(res_vf, indent=2))
        return 0 if res_vf["passed"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
