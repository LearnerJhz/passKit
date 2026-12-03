"""AMD Wave64 Gluon Oracle for row-wise Softmax (`threadsPerWarp=[1, 64]`)."""

from typing import Any
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

FEATURES = {"INTRA_WARP": True}
TRITON_EQUIV = {"num_warps": 4, "num_stages": 1}


@gluon.jit
def softmax_amd_k(x_ptr, y_ptr, M, N, BM: gl.constexpr, BN: gl.constexpr, INTRA_WARP: gl.constexpr):
    pid = gl.program_id(0)
    lay: gl.constexpr = (
        gl.BlockedLayout([1, 8], [1, 64], [4, 1], [1, 0])
        if INTRA_WARP
        else gl.BlockedLayout([1, 8], [4, 16], [1, 4], [1, 0])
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
    consts = {"BM": cfg["BM"], "BN": cfg["BN"], "INTRA_WARP": bool(features["INTRA_WARP"])}
    return GluonASTSource(softmax_amd_k, sig, consts), {"num_warps": 4, "num_stages": 1}
