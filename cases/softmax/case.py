"""Row-wise Softmax Case (FP16 IO, FP32 stable max/sum reduction; tests `tt.reduce` & Wave32/Wave64 layouts)."""

import torch

NAME = "softmax"
CONFIG = {"BM": 4, "BN": 1024, "num_warps": 4, "num_stages": 1}
CONFIG_SPACE = [
    {"BM": 4, "BN": 1024, "num_warps": 4, "num_stages": 1},
    {"BM": 8, "BN": 1024, "num_warps": 8, "num_stages": 1},
    {"BM": 2, "BN": 1024, "num_warps": 4, "num_stages": 1},
]
ASSUMPTIONS = ["N <= BN (1024)"]
SHAPES = {
    "dev": [{"M": 4096, "N": 1024}],
    "sweep": [{"M": 2048, "N": 1024}, {"M": 4096, "N": 512}],
    "edge": [{"M": 3, "N": 128}, {"M": 517, "N": 777}],
    "holdout": [{"M": 3072, "N": 1024}],
}
TOL = {"atol": 2e-3, "rtol": 2e-3}


def make_inputs(shape: dict[str, int], device: str) -> dict[str, torch.Tensor | int]:
    g = torch.Generator(device=device).manual_seed(7)
    m, n = shape["M"], shape["N"]
    return {
        "x": torch.randn((m, n), dtype=torch.float16, device=device, generator=g),
        "y": torch.empty((m, n), dtype=torch.float16, device=device),
        "M": m,
        "N": n,
    }


def reference(inp: dict[str, torch.Tensor | int]) -> torch.Tensor:
    assert isinstance(inp["x"], torch.Tensor)
    return torch.softmax(inp["x"].float(), dim=-1).to(torch.float16)
