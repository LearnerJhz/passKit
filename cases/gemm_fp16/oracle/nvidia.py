"""NVIDIA Ampere Gluon Oracle for FP16 GEMM (`NUM_BUFFERS`, `SWIZZLE`, `EPILOGUE_DIRECT`)."""

from typing import Any
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia import ampere

FEATURES = {"NUM_BUFFERS": 3, "SWIZZLE": True, "EPILOGUE_DIRECT": False}
TRITON_EQUIV = {"num_warps": 4, "num_stages": 3}


@gluon.jit
def gemm_nv_k(
    a_ptr, b_ptr, c_ptr, M, N, K,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    NUM_BUFFERS: gl.constexpr, SWIZZLE: gl.constexpr, EPILOGUE_DIRECT: gl.constexpr,
):
    K = gl.multiple_of(K, 8)
    N = gl.multiple_of(N, 8)
    pm, pn = gl.program_id(0), gl.program_id(1)

    mma: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [2, 2], [16, 8])
    a_dot: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_dot: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    a_ld: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    b_ld: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    a_sm_l: gl.constexpr = gl.SwizzledSharedLayout(8, 2 if SWIZZLE else 1, 4 if SWIZZLE else 1, [1, 0])
    b_sm_l: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8 if SWIZZLE else 1, [1, 0])

    a_sm = gl.allocate_shared_memory(gl.float16, [NUM_BUFFERS, BM, BK], a_sm_l)
    b_sm = gl.allocate_shared_memory(gl.float16, [NUM_BUFFERS, BK, BN], b_sm_l)

    om = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, a_ld))
    oak = gl.max_contiguous(gl.arange(0, BK, layout=gl.SliceLayout(0, a_ld)), 8)
    obk = gl.arange(0, BK, layout=gl.SliceLayout(1, b_ld))
    on = gl.max_contiguous(pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, b_ld)), 8)
    pa = a_ptr + om[:, None] * K + oak[None, :]
    pb = b_ptr + obk[:, None] * N + on[None, :]

    acc = gl.zeros((BM, BN), dtype=gl.float32, layout=mma)
    nt = gl.cdiv(K, BK)

    for s in gl.static_range(NUM_BUFFERS - 1):
        ko = s * BK
        ampere.async_copy.async_load(a_sm.index(s), pa + ko, mask=(om[:, None] < M) & ((ko + oak[None, :]) < K))
        ampere.async_copy.async_load(b_sm.index(s), pb + ko * N, mask=((ko + obk[:, None]) < K) & (on[None, :] < N))
        ampere.async_copy.commit_group()

    for t in range(0, nt):
        pf = t + (NUM_BUFFERS - 1)
        kp = pf * BK
        ws, rs = pf % NUM_BUFFERS, t % NUM_BUFFERS
        ampere.async_copy.async_load(a_sm.index(ws), pa + kp, mask=(om[:, None] < M) & ((kp + oak[None, :]) < K))
        ampere.async_copy.async_load(b_sm.index(ws), pb + kp * N, mask=((kp + obk[:, None]) < K) & (on[None, :] < N))
        ampere.async_copy.commit_group()
        ampere.async_copy.wait_group(NUM_BUFFERS - 1)
        acc = ampere.mma_v2(a_sm.index(rs).load(a_dot), b_sm.index(rs).load(b_dot), acc)

    ampere.async_copy.wait_group(0)
    out = gl.cast(acc, gl.float16)
    st_lay: gl.constexpr = mma if EPILOGUE_DIRECT else gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    if not EPILOGUE_DIRECT:
        out = gl.convert_layout(out, st_lay)
    cm = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, st_lay))
    cn = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, st_lay))
    gl.store(c_ptr + cm[:, None] * N + cn[None, :], out, mask=(cm[:, None] < M) & (cn[None, :] < N))


def build_source(cfg: dict[str, Any], shape: dict[str, int], features: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    sig = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32"}
    div = [["tt.divisibility", 16]]
    consts = {
        "BM": cfg["BM"], "BN": cfg["BN"], "BK": cfg["BK"],
        "NUM_BUFFERS": int(features["NUM_BUFFERS"]),
        "SWIZZLE": bool(features["SWIZZLE"]),
        "EPILOGUE_DIRECT": bool(features["EPILOGUE_DIRECT"]),
    }
    return GluonASTSource(gemm_nv_k, sig, consts, attrs={(i,): div for i in range(6)}), {"num_warps": 4, "num_stages": 3}


def launch_compiled(ck: Any, inp: dict[str, Any], cfg: dict[str, Any]) -> Any:
    m, n, k = int(inp["M"]), int(inp["N"]), int(inp["K"])
    ck[(triton.cdiv(m, cfg["BM"]), triton.cdiv(n, cfg["BN"]), 1)](inp["a"], inp["b"], inp["c"], m, n, k)
    return inp["c"]


def run(inp: dict[str, Any], cfg: dict[str, Any], features: dict[str, Any]) -> Any:
    m, n, k = int(inp["M"]), int(inp["N"]), int(inp["K"])
    gemm_nv_k[(triton.cdiv(m, cfg["BM"]), triton.cdiv(n, cfg["BN"]))](
        inp["a"], inp["b"], inp["c"], m, n, k,
        BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"],
        NUM_BUFFERS=int(features["NUM_BUFFERS"]),
        SWIZZLE=bool(features["SWIZZLE"]),
        EPILOGUE_DIRECT=bool(features["EPILOGUE_DIRECT"]),
        num_warps=4,
    )
    return inp["c"]
