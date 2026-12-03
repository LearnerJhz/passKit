"""Standard Triton FP16 GEMM (`tl.dot`)."""

from typing import Any
import triton
import triton.language as tl


@triton.jit
def gemm_k(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    pa = a_ptr + om[:, None] * K + ok[None, :]
    pb = b_ptr + ok[:, None] * N + on[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_idx in range(0, tl.cdiv(K, BK)):
        kb = k_idx * BK
        a = tl.load(pa, mask=(om[:, None] < M) & ((kb + ok[None, :]) < K), other=0.0)
        b = tl.load(pb, mask=((kb + ok[:, None]) < K) & (on[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        pa += BK
        pb += BK * N
    tl.store(c_ptr + om[:, None] * N + on[None, :], acc.to(tl.float16), mask=(om[:, None] < M) & (on[None, :] < N))


def build_source(cfg: dict[str, Any], shape: dict[str, int]) -> tuple[Any, dict[str, Any]]:
    sig = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32"}
    div = [["tt.divisibility", 16]]
    attrs: dict[tuple[int, ...], list[list[Any]]] = {(0,): div, (1,): div, (2,): div}
    for idx, dim in ((3, "M"), (4, "N"), (5, "K")):
        if shape.get(dim, 16) % 16 == 0:
            attrs[(idx,)] = div
    consts = {"BM": cfg["BM"], "BN": cfg["BN"], "BK": cfg["BK"]}
    opts = {"num_warps": cfg["num_warps"], "num_stages": cfg["num_stages"]}
    return triton.compiler.ASTSource(gemm_k, sig, consts, attrs=attrs), opts


def launch_compiled(ck: Any, inp: dict[str, Any], cfg: dict[str, Any]) -> Any:
    m, n, k = int(inp["M"]), int(inp["N"]), int(inp["K"])
    ck[(triton.cdiv(m, cfg["BM"]), triton.cdiv(n, cfg["BN"]), 1)](inp["a"], inp["b"], inp["c"], m, n, k)
    return inp["c"]
