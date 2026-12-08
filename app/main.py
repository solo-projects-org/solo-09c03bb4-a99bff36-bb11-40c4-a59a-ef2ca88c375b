"""FastAPI application: single-step dual-tower training endpoint.

Run locally:
    python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

Or via Docker Compose (see docker-compose.yml).  Interactive docs live at
``/docs``.
"""

from __future__ import annotations

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from . import __version__
from .config import settings
from .schemas import TrainStepRequest
from .tower import (
    FeatureDimError,
    MissingPositiveError,
    NonFiniteFeatureError,
    TrainingState,
    TrainingStepError,
)

# One process-wide state: fixed initial weights, live SGD weights.
state = TrainingState(settings)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Artifact dual-tower single-step training API",
        version=__version__,
        description=(
            "FastAPI endpoint for one CPU float64 training step of an "
            "image/text retrieval dual tower. Same artifact number means a "
            "positive pair (all photos x all descriptions). Bidirectional "
            "full-batch softmax with multi-positive sum-of-probabilities NLL, "
            "equal-weight mean merge, chunked score-cap bounded forward/"
            "backward, and one joint SGD update."
        ),
    )

    @app.get("/", tags=["meta"])
    def root() -> dict:
        return {
            "service": "artifact-dual-tower-train",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "GET /health",
                "GET /v1/config",
                "GET /v1/state",
                "GET /v1/initial-weights",
                "POST /v1/reset",
                "POST /v1/train/step",
            ],
        }

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        return {"status": "ok", "torch": torch.__version__, "dtype": "float64", "device": "cpu"}

    @app.get("/v1/config", tags=["state"])
    def get_config() -> dict:
        return state.config_dict()

    @app.get("/v1/state", tags=["state"])
    def get_state() -> dict:
        return {
            "ok": True,
            "step_count": state.step_count,
            "config": state.config_dict(),
            "weights": state.current_weights(),
        }

    @app.get("/v1/initial-weights", tags=["state"])
    def get_initial_weights() -> dict:
        """The exact fixed initial projection matrices used at process start."""
        return {
            "ok": True,
            "seed": settings.fixed_init_seed,
            "init_scale": settings.init_scale,
            "weight_orientation": "nn.Linear.weight, shape (embed_dim, in_features)",
            "weights": state.initial_weights(),
        }

    @app.post("/v1/reset", tags=["state"])
    def reset_state() -> dict:
        """Restore both towers to the fixed initial values and step count 0."""
        return state.reset()

    @app.post("/v1/train/step", tags=["training"])
    def train_step(req: TrainStepRequest):
        """Run one training step.

        Returns the merged loss, both directional means, and both projection
        parameter gradients (``nn.Linear.weight`` orientation,
        ``(embed_dim, in_features)``).  The returned gradient pair is used for
        one joint SGD update before the response is sent.

        If any sample lacks a same-number positive, the whole step is rejected
        with HTTP 422 ``MISSING_POSITIVE`` and the weights remain exactly as
        they were; the next valid call trains from those same weights.
        """
        try:
            outcome = state.train_step(
                image_features=req.image_features,
                image_ids=req.image_ids,
                text_features=req.text_features,
                text_ids=req.text_ids,
                score_cap=req.score_cap,
                learning_rate=req.learning_rate,
            )
        except MissingPositiveError as exc:
            # Whole-step rollback: nothing was mutated before this check.
            return JSONResponse(status_code=422, content=exc.to_dict())
        except (FeatureDimError, NonFiniteFeatureError, TrainingStepError) as exc:
            return JSONResponse(status_code=422, content=exc.to_dict())

        return outcome.to_response()

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=False)
