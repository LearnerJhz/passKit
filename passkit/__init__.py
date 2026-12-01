"""passKit: Lightweight vendor-agnostic Triton Pass attribution & ablation toolkit."""

import os
from pathlib import Path

__version__ = "0.1.0"

_cache = Path(__file__).resolve().parent.parent / ".passkit_cache" / "triton_driver"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", str(_cache))
