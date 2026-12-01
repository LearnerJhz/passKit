"""AMD CDNA3 Wave64 Gluon Oracle for FP16 GEMM (offline L0+L2 verification)."""

from typing import Any
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.amd import AMDMFMALayout, cdna3

FEATURES = {"SWIZZLE": True}
TRITON_EQUIV = {"num_warps": 4, "num_stages": 2}


@gluon.jit
def gemm_amd_k(a_ptr, b_ptr, c_ptr, M, N, K, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, SWIZZLE: gl.constexpr):
    pm, pn = gl.program_id(0), gl.program_id(1)
    mfma: gl.constexpr = AMDMFMALayout(3, [16, 16, 16], True, [2, 2])
    a_dot: gl.constexpr = gl.DotOperandLayout(0, mfma, 4)
    b_dot: gl.constexpr = gl.DotOperandLayout(1, mfma, 4)
    a_ld: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [4, 1], [1, 0])
    b_ld: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
    sm_l: gl.constexpr = gl.SwizzledSharedLayout(8, 2 if SWIZZLE else 1, 4 if SWIZZLE else 1, [1, 0])

    a_sm = gl.allocate_shared_memory(gl.float16, [BM, BK], sm_l)
    b_sm = gl.allocate_shared_memory(gl.float16, [BK, BN], sm_l)
    om = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, a_ld))
    oak = gl.arange(0, BK, layout=gl.SliceLayout(0, a_ld))
    obk = gl.arange(0, BK, layout=gl.SliceLayout(1, b_ld))
    on = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, b_ld))

    acc = gl.zeros((BM, BN), dtype=gl.float32, layout=mfma)
    for t in range(0, gl.cdiv(K, BK)):
        kc = t * BK
        a_sm.store(gl.load(a_ptr + om[:, None] * K + kc + oak[None, :], mask=(om[:, None] < M) & ((kc + oak[None, :]) < K), other=0.0))
        b_sm.store(gl.load(b_ptr + (kc + obk[:, None]) * N + on[None, :], mask=((kc + obk[:, None]) < K) & (on[None, :] < N), other=0.0))
        acc = cdna3.mfma(a_sm.load(a_dot), b_sm.load(b_dot), acc)

    cm = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, mfma))
    cn = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, mfma))
    gl.store(c_ptr + cm[:, None] * N + cn[None, :], gl.cast(acc, gl.float16), mask=(cm[:, None] < M) & (cn[None, :] < N))


def build_source(cfg: dict[str, Any], shape: dict[str, int], features: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    sig = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32"}
    consts = {"BM": cfg["BM"], "BN": cfg["BN"], "BK": cfg["BK"], "SWIZZLE": bool(features["SWIZZLE"])}
    return GluonASTSource(gemm_amd_k, sig, consts), {"num_warps": 4, "num_stages": 2}
