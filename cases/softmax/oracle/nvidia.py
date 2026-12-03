"""NVIDIA Warp32 Gluon Oracle for row-wise Softmax (`INTRA_WARP` feature ladder)."""

from typing import Any
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

FEATURES = {"INTRA_WARP": True}
TRITON_EQUIV = {"num_warps": 4, "num_stages": 1}


@gluon.jit
def softmax_nv_k(x_ptr, y_ptr, M, N, BM: gl.constexpr, BN: gl.constexpr, INTRA_WARP: gl.constexpr):
    pid = gl.program_id(0)
    lay: gl.constexpr = (
        gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
        if INTRA_WARP
        else gl.BlockedLayout([1, 8], [4, 8], [1, 4], [1, 0])
    )
    om = pid * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, lay))
    on = gl.arange(0, BN, layout=gl.SliceLayout(0, lay))
    mask = (om[:, None] < M) & (on[None, :] < N)
    x = gl.load(x_ptr + om[:, None] * N + on[None, :], mask=mask, other=-float("inf")).to(gl.float32)
    row_max = gl.max(x, axis=1)[:, None]
    num = gl.exp(x - row_max)
    den = gl.sum(num, axis=1)[:, None]
    gl.store(y_ptr + om[:, None] * N + on[None, :], (num / den).to(gl.float16), mask=mask)


def build_source(cfg: dict[str, Any], shape: dict[str, int], features: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    sig = {"x_ptr": "*fp16", "y_ptr": "*fp16", "M": "i32", "N": "i32"}
    div = [["tt.divisibility", 16]]
    attrs: dict[tuple[int, ...], list[list[Any]]] = {(0,): div, (1,): div}
    for idx, dim in ((2, "M"), (3, "N")):
        if shape.get(dim, 16) % 16 == 0:
            attrs[(idx,)] = div
    consts = {"BM": cfg["BM"], "BN": cfg["BN"], "INTRA_WARP": bool(features["INTRA_WARP"])}
    return GluonASTSource(softmax_nv_k, sig, consts, attrs=attrs), {"num_warps": 4, "num_stages": 1}


def launch_compiled(ck: Any, inp: dict[str, Any], cfg: dict[str, Any]) -> Any:
    m, n = int(inp["M"]), int(inp["N"])
    ck[(triton.cdiv(m, cfg["BM"]), 1, 1)](inp["x"], inp["y"], m, n)
    return inp["y"]


def run(inp: dict[str, Any], cfg: dict[str, Any], features: dict[str, Any]) -> Any:
    m, n = int(inp["M"]), int(inp["N"])
    softmax_nv_k[(triton.cdiv(m, cfg["BM"]),)](
        inp["x"], inp["y"], m, n, BM=cfg["BM"], BN=cfg["BN"], INTRA_WARP=bool(features["INTRA_WARP"]), num_warps=4
    )
    return inp["y"]
