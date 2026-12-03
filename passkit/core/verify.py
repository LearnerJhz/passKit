"""Verification, cross-backend corpus blast-radius, config sweep, experiment records, and diff guard."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import yaml

import torch
import triton
from triton.backends.compiler import GPUTarget

from .. import __version__
from ..backends import BackendAdapter, get_adapter, resolve_target
from .analyze import diff_fingerprints, extract_fingerprint
from .bench import bench_pair
from .case import CaseBundle, load_case
from .intercept import Plan, compile_isolated


def load_target_spec(ws: Path, backend_name: str, target_str: str) -> dict[str, Any]:
    p = ws / "knowledge" / backend_name / "target_spec.yaml"
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text()) or {}
    return {**(raw.get("default") or {}), **((raw.get("targets") or {}).get(target_str) or {})}


def run_verify(
    case: CaseBundle,
    adapter: BackendAdapter,
    target: GPUTarget,
    ws: Path,
    *,
    plan: Plan | None = None,
    use_sanitizer: bool = False,
) -> dict[str, Any]:
    plan = plan or Plan()
    t_str = adapter.format_target(target)
    spec = load_target_spec(ws, adapter.name, t_str)
    ora = case.load_oracle(adapter.name)
    cfg = {**(getattr(ora, "TRITON_EQUIV", {}) if ora else {}), **case.config}
    sh0 = case.shapes["dev"][0]

    s_b, o_b = case.triton.build_source(cfg, sh0)
    u_base = compile_isolated(s_b, adapter, target, o_b)
    s_c, o_c = case.triton.build_source(cfg, sh0)
    u_cand = compile_isolated(s_c, adapter, target, o_c, plan=plan)
    fp = extract_fingerprint(u_cand.ttgir, adapter.op_roles, u_cand.resources, u_cand.asm_stats)

    max_smem = spec.get("smem_bytes_per_block")
    cand_smem = int(u_cand.resources.get("shared_bytes") or 0)
    smem_ok = True if max_smem is None else cand_smem <= int(max_smem)
    b_spills = int(u_base.resources.get("spills") or 0)
    c_spills = int(u_cand.resources.get("spills") or 0)
    spills_ok = c_spills <= b_spills

    live = adapter.current_target() == target and adapter.torch_device is not None
    suites_out: dict[str, Any] = {}
    all_num_ok = True
    if live:
        for suite_name, shapes in case.shapes.items():
            if not isinstance(shapes, list):
                continue
            suite_ok, max_err = True, 0.0
            for sh in shapes:
                sc, oc = case.triton.build_source(cfg, sh)
                uc = compile_isolated(sc, adapter, target, oc, plan=plan)
                inp = case.spec.make_inputs(sh, adapter.torch_device)
                ref = case.spec.reference(inp).float()
                out = case.triton.launch_compiled(uc.kernel, inp, cfg).float()
                ok = bool(torch.allclose(out, ref, **case.tol))
                err = float((out - ref).abs().max().item()) if out.numel() else 0.0
                suite_ok = suite_ok and ok
                max_err = max(max_err, err)
            suites_out[suite_name] = {"passed": suite_ok, "count": len(shapes), "max_abs_err": round(max_err, 6)}
            all_num_ok = all_num_ok and suite_ok

    sans = adapter.sanitizers()
    if use_sanitizer and live and sans:
        cmd = [sys.executable, "-m", "passkit.cli", "check", case.name, "--backend", adapter.name]
        if not plan.is_empty():
            cmd += ["--plan", ";".join([*(["drop=" + ",".join(sorted(plan.drop))] if plan.drop else [])])]
        san_res = adapter.run_sanitizer(cmd)
    else:
        san_res = {"ran": False, "available": sans, "note": "missing concurrency check" if not sans else "skipped (pass --sanitizer to run)"}

    passed = smem_ok and spills_ok and (fp["opaque_ops"] == []) and (all_num_ok if live else True) and (san_res.get("passed", True) if san_res.get("ran") else True)
    return {
        "case": case.name,
        "target": t_str,
        "passed": passed,
        "resources": {
            "shared_bytes": cand_smem,
            "max_smem_bytes": max_smem,
            "smem_within_limit": smem_ok,
            "regs": f"{u_base.resources.get('regs')} -> {u_cand.resources.get('regs')}",
            "spills": f"{b_spills} -> {c_spills}",
            "spills_ok": spills_ok,
        },
        "opaque_ops": fp["opaque_ops"],
        "numerical_suites": suites_out if live else "offline (skipped)",
        "sanitizer": san_res,
    }


def run_corpus(
    ws: Path,
    adapters: list[BackendAdapter],
    plan: Plan,
    case_names: list[str] | None = None,
) -> dict[str, Any]:
    cases_dir = ws / "cases"
    names = case_names or sorted(d.name for d in cases_dir.iterdir() if d.is_dir() and (d / "case.py").exists())
    report: dict[str, Any] = {"plan": plan.to_dict(), "backends": {}}
    for ad in adapters:
        tgt = resolve_target(ad)
        changed_cases: dict[str, list[str]] = {}
        for name in names:
            case = load_case(name, ws)
            sh = case.shapes["dev"][0]
            s0, o0 = case.triton.build_source(case.config, sh)
            u0 = compile_isolated(s0, ad, tgt, o0)
            s1, o1 = case.triton.build_source(case.config, sh)
            u1 = compile_isolated(s1, ad, tgt, o1, plan=plan)
            if u0.ttgir_clean != u1.ttgir_clean:
                fp0 = extract_fingerprint(u0.ttgir, ad.op_roles, u0.resources, u0.asm_stats)
                fp1 = extract_fingerprint(u1.ttgir, ad.op_roles, u1.resources, u1.asm_stats)
                changed_cases[name] = [r["field"] for r in diff_fingerprints(fp0, fp1)]
        report["backends"][ad.name] = {
            "target": ad.format_target(tgt),
            "summary": f"{len(changed_cases)}/{len(names)}",
            "changed_cases": changed_cases,
        }
    return report


def run_config_sweep(case: CaseBundle, adapter: BackendAdapter, target: GPUTarget, *, rounds: int = 5) -> dict[str, Any]:
    live = adapter.current_target() == target and adapter.torch_device is not None
    sh = case.shapes["dev"][0]
    ora = case.load_oracle(adapter.name)
    rows: list[dict[str, Any]] = []
    ora_unit = None
    if ora is not None:
        so, oo = ora.build_source(case.config, sh, dict(ora.FEATURES))
        ora_unit = compile_isolated(so, adapter, target, oo)

    for cfg in case.config_space:
        s, o = case.triton.build_source(cfg, sh)
        u = compile_isolated(s, adapter, target, o)
        entry: dict[str, Any] = {"config": cfg, "regs": u.resources.get("regs"), "shared_bytes": u.resources.get("shared_bytes")}
        if live and ora is not None and ora_unit is not None and (hasattr(ora, "launch_compiled") or hasattr(ora, "run")):
            ia = case.spec.make_inputs(sh, adapter.torch_device)
            ib = case.spec.make_inputs(sh, adapter.torch_device)
            ora_fn = (
                (lambda: ora.launch_compiled(ora_unit.kernel, ib, case.config))
                if hasattr(ora, "launch_compiled")
                else (lambda: ora.run(ib, case.config, dict(ora.FEATURES)))
            )
            bm = bench_pair(
                "triton", lambda u_=u, c_=cfg: case.triton.launch_compiled(u_.kernel, ia, c_),
                "oracle", ora_fn,
                sha_a=u.sha256, sha_b=ora_unit.sha256, rounds=rounds,
            )
            entry["triton_ms"] = bm["median_a_ms"]
            entry["oracle_ms"] = bm["median_b_ms"]
            entry["delta_vs_oracle"] = bm["delta_rel"]
            entry["oracle_faster"] = bool(bm["significant"] and bm["delta_rel"] < 0)
        rows.append(entry)

    best = min(rows, key=lambda r: r.get("triton_ms", float("inf"))) if rows else {}
    return {
        "case": case.name,
        "target": adapter.format_target(target),
        "candidates": len(rows),
        "best": best,
        "covered_by_config": (not best.get("oracle_faster", False)) if (live and best and "oracle_faster" in best) else None,
        "results": rows,
    }


def save_record(
    ws: Path,
    *,
    case_name: str,
    backend_name: str,
    target_str: str,
    mode: str,
    plan_spec: str | None,
    features_spec: str | None,
    rounds: int,
    sha_a: str,
    sha_b: str,
    timing: dict[str, Any],
    exp_dir: Path | None = None,
) -> Path:
    if exp_dir is None:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        exp_dir = ws / "experiments" / f"{ts}-{case_name}-{mode}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    rec_path = exp_dir / "record.json"
    existing = json.loads(rec_path.read_text()) if rec_path.exists() else {"id": exp_dir.name, "runs": []}
    run_entry = {
        "case": case_name,
        "mode": mode,
        "backend": backend_name,
        "target": target_str,
        "versions": {"triton": triton.__version__, "torch": torch.__version__, "passkit": __version__},
        "plan": plan_spec or "",
        "features": features_spec or "",
        "rounds": rounds,
        "artifacts": {"sha256_a": sha_a, "sha256_b": sha_b},
        "timing": timing,
        "replay": f"pk replay {exp_dir.name}",
    }
    existing["runs"].append(run_entry)
    rec_path.write_text(json.dumps(existing, indent=2))
    return rec_path


def check_guard_diff(repo: Path, rule_id: str, diff_text: str | None = None) -> dict[str, Any]:
    if diff_text is None:
        res = subprocess.run(["git", "-C", str(repo), "diff", "-U3"], capture_output=True, text=True, check=False)
        diff_text = res.stdout
    violations: list[str] = []
    cur_file = ""
    in_region = False
    begin_tag = f"PK-DECISION-BEGIN({rule_id})"
    for ln in diff_text.splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            in_region = False
            continue
        if begin_tag in ln:
            in_region = True
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
            is_test = any(p in cur_file for p in ("test/", "tests/", "unittest/")) or cur_file.endswith((".mlir", ".py"))
            is_opt = cur_file.endswith(".td") or any(k in ln for k in ("Option<", "PASS_OPTION", "PK-DECISION-"))
            if not (in_region or is_test or is_opt):
                violations.append(f"{cur_file}: {ln[:80]}")
        if "PK-DECISION-END" in ln:
            in_region = False
    return {"rule": rule_id, "passed": len(violations) == 0, "violations": violations}
