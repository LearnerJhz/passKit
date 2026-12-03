"""NVIDIA Gluon Oracle for 2D transpose."""

from typing import Any
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

FEATURES = {"COALESCED": True}
TRITON_EQUIV = {"num_warps": 4, "num_stages": 1}


@gluon.jit
def transpose_nv_k(x_ptr, y_ptr, M, N, BM: gl.constexpr, BN: gl.constexpr, COALESCED: gl.constexpr):
    pm, pn = gl.program_id(0), gl.program_id(1)
    lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0]) if COALESCED else gl.BlockedLayout([1, 1], [32, 1], [1, 4], [0, 1])
    om = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, lay))
    on = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, lay))
    tile = gl.load(x_ptr + om[:, None] * N + on[None, :], mask=(om[:, None] < M) & (on[None, :] < N), other=0.0)
    out = gl.convert_layout(gl.permute(tile, 1, 0), lay)
    on_s = pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, lay))
    om_s = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(0, lay))
    gl.store(y_ptr + on_s[:, None] * M + om_s[None, :], out, mask=(on_s[:, None] < N) & (om_s[None, :] < M))


def build_source(cfg: dict[str, Any], shape: dict[str, int], features: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    sig = {"x_ptr": "*fp16", "y_ptr": "*fp16", "M": "i32", "N": "i32"}
    div = [["tt.divisibility", 16]]
    attrs: dict[tuple[int, ...], list[list[Any]]] = {(0,): div, (1,): div}
    for idx, dim in ((2, "M"), (3, "N")):
        if shape.get(dim, 16) % 16 == 0:
            attrs[(idx,)] = div
    consts = {"BM": cfg["BM"], "BN": cfg["BN"], "COALESCED": bool(features["COALESCED"])}
    return GluonASTSource(transpose_nv_k, sig, consts, attrs=attrs), {"num_warps": 4, "num_stages": 1}


def launch_compiled(ck: Any, inp: dict[str, Any], cfg: dict[str, Any]) -> Any:
    m, n = int(inp["M"]), int(inp["N"])
    ck[(triton.cdiv(m, cfg["BM"]), triton.cdiv(n, cfg["BN"]), 1)](inp["x"], inp["y"], m, n)
    return inp["y"]


def run(inp: dict[str, Any], cfg: dict[str, Any], features: dict[str, Any]) -> Any:
    m, n = int(inp["M"]), int(inp["N"])
    transpose_nv_k[(triton.cdiv(m, cfg["BM"]), triton.cdiv(n, cfg["BN"]))](
        inp["x"], inp["y"], m, n, BM=cfg["BM"], BN=cfg["BN"], COALESCED=bool(features["COALESCED"]), num_warps=4
    )
    return inp["y"]
