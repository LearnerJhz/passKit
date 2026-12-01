"""FP16 GEMM Case (`C = A @ B`, FP32 accumulate, FP16 output)."""

import torch

NAME = "gemm_fp16"
CONFIG = {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4, "num_stages": 3}
SHAPES = {"dev": [{"M": 1024, "N": 1024, "K": 1024}]}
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
