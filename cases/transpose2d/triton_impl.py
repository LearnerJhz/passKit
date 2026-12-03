"""Standard Triton 2D transpose."""

from typing import Any
import triton
import triton.language as tl


@triton.jit
def transpose_k(x_ptr, y_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    tile = tl.load(x_ptr + om[:, None] * N + on[None, :], mask=(om[:, None] < M) & (on[None, :] < N), other=0.0)
    tl.store(y_ptr + on[:, None] * M + om[None, :], tl.trans(tile), mask=(on[:, None] < N) & (om[None, :] < M))


def build_source(cfg: dict[str, Any], shape: dict[str, int]) -> tuple[Any, dict[str, Any]]:
    sig = {"x_ptr": "*fp16", "y_ptr": "*fp16", "M": "i32", "N": "i32"}
    div = [["tt.divisibility", 16]]
    attrs: dict[tuple[int, ...], list[list[Any]]] = {(0,): div, (1,): div}
    for idx, dim in ((2, "M"), (3, "N")):
        if shape.get(dim, 16) % 16 == 0:
            attrs[(idx,)] = div
    consts = {"BM": cfg["BM"], "BN": cfg["BN"]}
    return triton.compiler.ASTSource(transpose_k, sig, consts, attrs=attrs), {"num_warps": cfg["num_warps"], "num_stages": 1}


def launch_compiled(ck: Any, inp: dict[str, Any], cfg: dict[str, Any]) -> Any:
    m, n = int(inp["M"]), int(inp["N"])
    ck[(triton.cdiv(m, cfg["BM"]), triton.cdiv(n, cfg["BN"]), 1)](inp["x"], inp["y"], m, n)
    return inp["y"]
