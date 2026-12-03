"""Standard Triton 2D tiled row-wise Softmax."""

from typing import Any
import triton
import triton.language as tl


@triton.jit
def softmax_k(x_ptr, y_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    om = pid * BM + tl.arange(0, BM)
    on = tl.arange(0, BN)
    mask = (om[:, None] < M) & (on[None, :] < N)
    x = tl.load(x_ptr + om[:, None] * N + on[None, :], mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(x, axis=1)[:, None]
    num = tl.exp(x - row_max)
    den = tl.sum(num, axis=1)[:, None]
    out = (num / den).to(tl.float16)
    tl.store(y_ptr + om[:, None] * N + on[None, :], out, mask=mask)


def build_source(cfg: dict[str, Any], shape: dict[str, int]) -> tuple[Any, dict[str, Any]]:
    sig = {"x_ptr": "*fp16", "y_ptr": "*fp16", "M": "i32", "N": "i32"}
    div = [["tt.divisibility", 16]]
    attrs: dict[tuple[int, ...], list[list[Any]]] = {(0,): div, (1,): div}
    for idx, dim in ((2, "M"), (3, "N")):
        if shape.get(dim, 16) % 16 == 0:
            attrs[(idx,)] = div
    consts = {"BM": cfg["BM"], "BN": cfg["BN"]}
    return triton.compiler.ASTSource(softmax_k, sig, consts, attrs=attrs), {"num_warps": cfg["num_warps"], "num_stages": 1}


def launch_compiled(ck: Any, inp: dict[str, Any], cfg: dict[str, Any]) -> Any:
    m, n = int(inp["M"]), int(inp["N"])
    ck[(triton.cdiv(m, cfg["BM"]), 1, 1)](inp["x"], inp["y"], m, n)
    return inp["y"]
