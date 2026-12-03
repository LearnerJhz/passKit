"""2D Transpose Case (Negative control: verifies S0 concludes `covered`)."""

import torch

NAME = "transpose2d"
CONFIG = {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1}
CONFIG_SPACE = [
    {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 1},
    {"BM": 32, "BN": 64, "num_warps": 4, "num_stages": 1},
    {"BM": 64, "BN": 64, "num_warps": 8, "num_stages": 1},
]
ASSUMPTIONS: list[str] = []
SHAPES = {
    "dev": [{"M": 2048, "N": 2048}],
    "sweep": [{"M": 1024, "N": 2048}, {"M": 4096, "N": 1024}],
    "edge": [{"M": 64, "N": 64}, {"M": 513, "N": 777}],
    "holdout": [{"M": 1536, "N": 2560}],
}
TOL = {"atol": 1e-3, "rtol": 1e-3}


def make_inputs(shape: dict[str, int], device: str) -> dict[str, torch.Tensor | int]:
    g = torch.Generator(device=device).manual_seed(0)
    m, n = shape["M"], shape["N"]
    return {
        "x": torch.randn((m, n), dtype=torch.float16, device=device, generator=g),
        "y": torch.empty((n, m), dtype=torch.float16, device=device),
        "M": m,
        "N": n,
    }


def reference(inp: dict[str, torch.Tensor | int]) -> torch.Tensor:
    assert isinstance(inp["x"], torch.Tensor)
    return inp["x"].transpose(0, 1).contiguous()
