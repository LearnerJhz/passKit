"""Test suite covering G1-G6 acceptance criteria: vendor isolation, dual-backend identity,
F2 LinearLayout fingerprint/blame/slice, template onboarding, corpus blast-radius, verify, and guard-diff.
"""

from __future__ import annotations

from pathlib import Path
import re
import pytest

from passkit.backends import get_adapter, list_adapters, register_adapter, resolve_target, unregister_adapter
from passkit.backends._template import TemplateAdapter
from passkit.core.analyze import diff_fingerprints, extract_fingerprint, run_blame, slice_anchor
from passkit.core.case import TtgirFileOracle, check_identity, load_case, run_trace
from passkit.core.intercept import Plan, compile_isolated
from passkit.core.ir import normalize_layout
from passkit.core.verify import check_guard_diff, run_corpus, run_verify

ROOT = Path(__file__).resolve().parent.parent


def test_g1_g5_core_and_skills_are_vendor_agnostic() -> None:
    forbidden = re.compile(r"\b(nvidia|amd|cuda|hip|rocm|sm_\d*|gfx\d*|ptx|cubin|amdgcn|hsaco|cuobjdump)\b", re.I)
    for py in (ROOT / "passkit" / "core").rglob("*.py"):
        for ln, txt in enumerate(py.read_text().splitlines(), 1):
            assert not forbidden.search(txt), f"Vendor keyword in {py.relative_to(ROOT)}:{ln}"

    cmd_re = re.compile(r"\b(cuobjdump|nvdisasm|nvidia-smi|roc-obj|rocprof|compute-sanitizer)\b", re.I)
    skills = list((ROOT / ".agents" / "skills").glob("pk-*/SKILL.md"))
    assert len(skills) >= 5
    for sk in skills:
        assert not cmd_re.search(sk.read_text()), f"Platform command hardcoded in {sk.relative_to(ROOT)}"


@pytest.mark.parametrize("backend_name", ["nvidia", "amd"])
def test_g2_identity_and_cut_resume(backend_name: str) -> None:
    ad = get_adapter(backend_name)
    res = check_identity(load_case("transpose2d", ROOT), ad, resolve_target(ad), cut_all=True)
    assert res["passed"], f"Identity failed on {backend_name}: {res}"


@pytest.mark.parametrize("backend_name", ["nvidia", "amd"])
@pytest.mark.parametrize("case_name", ["transpose2d", "gemm_fp16", "softmax"])
def test_g3_fingerprint_zero_opaque_ops(backend_name: str, case_name: str) -> None:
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


def test_g4_template_backend_onboarding() -> None:
    base_amd = get_adapter("amd")

    class MockWave64Adapter(TemplateAdapter):
        name = "mock_wave64"
        triton_backend_name = base_amd.triton_backend_name
        stage_names = dict(base_amd.stage_names)
        op_roles = dict(base_amd.op_roles)

        def targets(self):
            return base_amd.targets()[:1]

    register_adapter(MockWave64Adapter())
    try:
        ad = get_adapter("mock_wave64")
        res = check_identity(load_case("transpose2d", ROOT), ad, resolve_target(ad), cut_all=False)
        assert res["passed"]
    finally:
        unregister_adapter("mock_wave64")


def test_g6_corpus_verify_slice_and_guard_diff(tmp_path: Path) -> None:
    corpus_rep = run_corpus(ROOT, list_adapters(), Plan.parse("drop=prefetch"))
    assert "nvidia" in corpus_rep["backends"] and "amd" in corpus_rep["backends"]
    assert "gemm_fp16" in corpus_rep["backends"]["nvidia"]["changed_cases"]
    assert corpus_rep["backends"]["amd"]["changed_cases"] == {}

    ad_nv = get_adapter("nvidia")
    vf = run_verify(load_case("softmax", ROOT), ad_nv, resolve_target(ad_nv), ROOT)
    assert vf["passed"] and vf["resources"]["smem_within_limit"]

    # TtgirFileOracle fallback check
    case = load_case("transpose2d", ROOT)
    s0, o0 = case.triton.build_source(case.config, case.shapes["dev"][0])
    u0 = compile_isolated(s0, ad_nv, resolve_target(ad_nv), o0)
    ttgir_file = tmp_path / "sample.ttgir"
    ttgir_file.write_text(u0.ttgir)
    f_ora = TtgirFileOracle(ttgir_file, case.config)
    sf, of = f_ora.build_source(case.config, case.shapes["dev"][0], {})
    assert compile_isolated(sf, ad_nv, resolve_target(ad_nv), of).sha256 == u0.sha256
    assert "[op]" in slice_anchor(u0.ttgir, "ptr0.load", ad_nv.op_roles)

    ok_diff = (
        "--- a/lib/Prefetch.cpp\n+++ b/lib/Prefetch.cpp\n"
        " // PK-DECISION-BEGIN(R001)\n+if (tileK <= 32) return;\n // PK-DECISION-END\n"
    )
    bad_diff = "--- a/lib/Prefetch.cpp\n+++ b/lib/Prefetch.cpp\n+int hack = 1;\n"
    assert check_guard_diff(ROOT, "R001", ok_diff)["passed"]
    assert not check_guard_diff(ROOT, "R001", bad_diff)["passed"]


def test_f2_linear_layout_and_blame(tmp_path: Path) -> None:
    hdr = 'module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32}'
    b_id = normalize_layout(
        hdr, (16, 64),
        "#ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>",
        False,
    )
    assert b_id.startswith("DLL(")

    ad = get_adapter("nvidia")
    exp = run_trace(load_case("gemm_fp16", ROOT), ad, resolve_target(ad), tmp_path)
    blame = run_blame(exp, ["D5.subslice_prefetch"], ad)
    assert blame[0]["final_triton"] is True
    assert "prefetch" in (blame[0]["overwritten_at"] or "")

    exp_sm = run_trace(load_case("softmax", ROOT), ad, resolve_target(ad), tmp_path)
    blame_sm = run_blame(exp_sm, ["D1.memory.ptr0.load.layout"], ad)
    assert str(blame_sm[0]["final_triton"]).startswith("DLL(")
