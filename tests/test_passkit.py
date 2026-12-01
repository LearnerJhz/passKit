"""Focused test suite: core vendor-isolation, dual-backend identity, and F2 fingerprint/blame."""

from __future__ import annotations

from pathlib import Path
import re
import pytest

from passkit.backends import get_adapter, resolve_target
from passkit.core.analyze import diff_fingerprints, extract_fingerprint, run_blame
from passkit.core.case import check_identity, load_case, run_trace
from passkit.core.intercept import compile_isolated
from passkit.core.ir import normalize_layout

ROOT = Path(__file__).resolve().parent.parent


def test_core_and_skills_are_vendor_agnostic() -> None:
    forbidden = re.compile(r"\b(nvidia|amd|cuda|hip|rocm|sm_\d*|gfx\d*|ptx|cubin|amdgcn|hsaco|cuobjdump)\b", re.I)
    for py in (ROOT / "passkit" / "core").rglob("*.py"):
        for ln, txt in enumerate(py.read_text().splitlines(), 1):
            assert not forbidden.search(txt), f"Vendor keyword in {py.relative_to(ROOT)}:{ln}"

    cmd_re = re.compile(r"\b(cuobjdump|nvdisasm|nvidia-smi|roc-obj|rocprof|compute-sanitizer)\b", re.I)
    for sk in (ROOT / ".agents" / "skills").glob("pk-*/SKILL.md"):
        assert not cmd_re.search(sk.read_text()), f"Platform command hardcoded in {sk.relative_to(ROOT)}"


@pytest.mark.parametrize("backend_name", ["nvidia", "amd"])
def test_identity_and_cut_resume(backend_name: str) -> None:
    ad = get_adapter(backend_name)
    res = check_identity(load_case("transpose2d", ROOT), ad, resolve_target(ad), cut_all=True)
    assert res["passed"], f"Identity failed on {backend_name}: {res}"


@pytest.mark.parametrize("backend_name", ["nvidia", "amd"])
@pytest.mark.parametrize("case_name", ["transpose2d", "gemm_fp16"])
def test_fingerprint_zero_opaque_ops(backend_name: str, case_name: str) -> None:
    ad = get_adapter(backend_name)
    tgt = resolve_target(ad)
    case = load_case(case_name, ROOT)
    sh = case.shapes["dev"][0]

    s_t, o_t = case.triton.build_source(case.config, sh)
    fp_t = extract_fingerprint(compile_isolated(s_t, ad, tgt, o_t).ttgir, ad.op_roles)
    assert fp_t["opaque_ops"] == []

    ora = case.load_oracle(backend_name)
    assert ora is not None
    s_o, o_o = ora.build_source(case.config, sh, dict(ora.FEATURES))
    fp_o = extract_fingerprint(compile_isolated(s_o, ad, tgt, o_o).ttgir, ad.op_roles)
    assert fp_o["opaque_ops"] == []
    assert len(diff_fingerprints(fp_t, fp_o, only_diffs=False)) > 5


def test_f2_linear_layout_and_blame(tmp_path: Path) -> None:
    hdr = 'module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32}'
    b_id = normalize_layout(hdr, (16, 64), "#ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>", False)
    assert b_id.startswith("DLL(")

    ad = get_adapter("nvidia")
    exp = run_trace(load_case("gemm_fp16", ROOT), ad, resolve_target(ad), tmp_path)
    blame = run_blame(exp, ["D5.subslice_prefetch"], ad)
    assert blame[0]["final_triton"] is True
    assert "prefetch" in (blame[0]["overwritten_at"] or "")
