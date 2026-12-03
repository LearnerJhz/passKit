"""FP16 GEMM Case (`C = A @ B`, FP32 accumulate, FP16 output)."""

import torch

NAME = "gemm_fp16"
CONFIG = {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4, "num_stages": 3}
CONFIG_SPACE = [
    {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4, "num_stages": 3},
    {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4, "num_stages": 4},
    {"BM": 128, "BN": 64, "BK": 32, "num_warps": 4, "num_stages": 3},
    {"BM": 64, "BN": 128, "BK": 32, "num_warps": 4, "num_stages": 3},
]
ASSUMPTIONS = ["base pointers a_ptr/b_ptr/c_ptr are 16B aligned"]
SHAPES = {
    "dev": [{"M": 1024, "N": 1024, "K": 1024}],
    "sweep": [
        {"M": 512, "N": 512, "K": 512},
        {"M": 1024, "N": 1024, "K": 256},
        {"M": 2048, "N": 2048, "K": 512},
    ],
    "edge": [
        {"M": 256, "N": 256, "K": 32},   # K = 1 * BK (short loop)
        {"M": 256, "N": 256, "K": 64},   # K = (S - 1) * BK
        {"M": 256, "N": 256, "K": 96},   # K = S * BK
        {"M": 256, "N": 256, "K": 128},  # K = (S + 1) * BK
        {"M": 256, "N": 256, "K": 320},  # K = (3S + 1) * BK (multi-wrap)
        {"M": 301, "N": 389, "K": 133},  # non-power-of-2 masked tail
    ],
    "holdout": [{"M": 1536, "N": 1536, "K": 768}],
}
TOL = {"atol": 3e-2, "rtol": 2e-2}


def make_inputs(shape: dict[str, int], device: str) -> dict[str, torch.Tensor | int]:
    g = torch.Generator(device=device).manual_seed(42)
    m, n, k = shape["M"], shape["N"], shape["K"]
    return {
        "a": (torch.randn((m, k), dtype=torch.float16, device=device, generator=g) * 0.25).contiguous(),
        "b": (torch.randn((k, n), dtype=torch.float16, device=device, generator=g) * 0.25).contiguous(),
        "c": torch.empty((m, n), dtype=torch.float16, device=device),
        "M": m,
        "N": n,
        "K": k,
    }


def reference(inp: dict[str, torch.Tensor | int]) -> torch.Tensor:
    a, b = inp["a"], inp["b"]
    assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    return torch.matmul(a.float(), b.float()).to(torch.float16)
