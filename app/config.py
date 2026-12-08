"""Runtime configuration.

Every value can be overridden through environment variables, which is how
``docker-compose.yml`` configures the service.  The two projection matrices
always start from *fixed* deterministic float64 values (a CPU generator
seeded with ``FIXED_INIT_SEED``), so a fresh process or ``POST /v1/reset``
reproduces the exact same weights used by the full-batch alignment check.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = _int("PORT", 8000)
    # Width of one incoming image feature vector.
    image_feature_dim: int = _int("IMAGE_FEATURE_DIM", 6)
    # Width of one incoming text feature vector.
    text_feature_dim: int = _int("TEXT_FEATURE_DIM", 5)
    # Shared dot-product embedding width produced by both projections.
    embed_dim: int = _int("EMBED_DIM", 4)
    # Default SGD learning rate for steps that do not supply ``learning_rate``.
    learning_rate: float = _float("LEARNING_RATE", 0.05)
    # Fixed initialisation seed (deterministic across runs / machines / torch).
    fixed_init_seed: int = _int("FIXED_INIT_SEED", 20241208)
    # Scale of the fixed Gaussian initial matrices.
    init_scale: float = _float("INIT_SCALE", 0.1)
    # Cap used when a request omits ``score_cap``.
    default_score_cap: int = _int("DEFAULT_SCORE_CAP", 4096)


settings = Settings()
