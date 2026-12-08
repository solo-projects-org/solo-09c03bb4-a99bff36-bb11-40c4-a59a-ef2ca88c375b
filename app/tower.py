"""Fixed-initialisation float64 CPU dual towers and the stateful trainer.

The service keeps exactly two linear projections
``image_proj: F_img -> D`` and ``text_proj: F_txt -> D`` (no bias), both in
float64 on CPU.  Their initial matrices are *fixed constants* produced by a
deterministic seeded generator, so the full-batch reference and every run of
the API agree on the starting weights.

Each successful ``train_step`` computes loss + both parameter gradients with
the bounded chunked kernel and then applies one joint SGD update using that
exact gradient pair.  A rejected step (e.g. a sample without any positive)
never touches the weights.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .chunked_loss import (
    ChunkedBidirLoss,
    NonFiniteComputationError as KernelNonFiniteError,
    build_positive_index_lists,
    tile_count,
)
from .config import Settings, settings as default_settings


class TrainingStepError(Exception):
    """Base class for step rejections that leave weights untouched."""

    code = "TRAIN_STEP_ERROR"

    def __init__(self, message: str, details: list[dict] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or []

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {"code": self.code, "message": self.message, "details": self.details},
        }


class MissingPositiveError(TrainingStepError):
    code = "MISSING_POSITIVE"


class FeatureDimError(TrainingStepError):
    code = "FEATURE_DIM_MISMATCH"


class NonFiniteFeatureError(TrainingStepError):
    code = "NON_FINITE_FEATURES"


class NonFiniteComputationError(TrainingStepError):
    """A score/loss/gradient/updated weight left the finite float64 range.

    The whole step is rejected with HTTP 422 and neither tower weight nor the
    step counter is modified, so the next valid batch is indistinguishable
    from a run in which this request was never sent.
    """

    code = "NON_FINITE_COMPUTATION"


class DualTower(nn.Module):
    """Two bias-free linear projections with deterministic fixed init."""

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        embed_dim: int,
        seed: int,
        init_scale: float,
    ) -> None:
        super().__init__()
        self.image_dim = image_dim
        self.text_dim = text_dim
        self.embed_dim = embed_dim
        self.init_seed = seed
        self.init_scale = init_scale

        self.image_proj = nn.Linear(
            image_dim, embed_dim, bias=False, dtype=torch.float64
        )
        self.text_proj = nn.Linear(
            text_dim, embed_dim, bias=False, dtype=torch.float64
        )
        self.reset_initial_weights()

    def _fixed_matrix(
        self, out_dim: int, in_dim: int, generator: torch.Generator
    ) -> torch.Tensor:
        return (
            torch.randn(
                out_dim, in_dim, generator=generator, dtype=torch.float64
            )
            * self.init_scale
        )

    def initial_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Regenerate the exact fixed initial matrices (independent of state)."""
        gen = torch.Generator(device="cpu").manual_seed(self.init_seed)
        w_img = self._fixed_matrix(self.embed_dim, self.image_dim, gen)
        w_txt = self._fixed_matrix(self.embed_dim, self.text_dim, gen)
        return w_img, w_txt

    def reset_initial_weights(self) -> None:
        """Restore both projections to the fixed initial values."""
        w_img, w_txt = self.initial_weights()
        with torch.no_grad():
            self.image_proj.weight.copy_(w_img)
            self.text_proj.weight.copy_(w_txt)
        self.image_proj.weight.grad = None
        self.text_proj.weight.grad = None


@dataclass
class StepOutcome:
    loss: float
    loss_image_to_text: float
    loss_text_to_image: float
    image_weight_grad: list[list[float]]
    text_weight_grad: list[list[float]]
    image_weight_after: list[list[float]]
    text_weight_after: list[list[float]]
    learning_rate: float
    sgd_applied: bool
    score_cap: int
    tile_count: int
    pair_count: int
    image_count: int
    text_count: int
    positive_pair_count: int
    step_index: int

    def to_response(self) -> dict[str, Any]:
        return {
            "ok": True,
            "step": self.step_index,
            "loss": self.loss,
            "loss_image_to_text": self.loss_image_to_text,
            "loss_text_to_image": self.loss_text_to_image,
            "score_cap": self.score_cap,
            "tile_count": self.tile_count,
            "pair_count": self.pair_count,
            "batch": {
                "image_count": self.image_count,
                "text_count": self.text_count,
                "positive_pair_count": self.positive_pair_count,
            },
            "learning_rate": self.learning_rate,
            "sgd_applied": self.sgd_applied,
            "image_tower": {
                "projection": "Linear(bias=False)",
                "weight_shape": list(self.image_weight_grad_shape),
                "weight_grad": self.image_weight_grad,
            },
            "text_tower": {
                "projection": "Linear(bias=False)",
                "weight_shape": list(self.text_weight_grad_shape),
                "weight_grad": self.text_weight_grad,
            },
            "weights_after_update": {
                "image_weight": self.image_weight_after,
                "text_weight": self.text_weight_after,
            },
        }

    # Filled by TrainingState before serialisation; shapes are parameter shape
    # (out_features x in_features), matching nn.Linear.weight.
    image_weight_grad_shape: tuple[int, int] = field(default=(0, 0), repr=False)
    text_weight_grad_shape: tuple[int, int] = field(default=(0, 0), repr=False)


class TrainingState:
    """Holds the live tower weights and serialises all training steps."""

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings
        self._lock = threading.RLock()
        self.tower = DualTower(
            image_dim=self.config.image_feature_dim,
            text_dim=self.config.text_feature_dim,
            embed_dim=self.config.embed_dim,
            seed=self.config.fixed_init_seed,
            init_scale=self.config.init_scale,
        )
        self.step_count = 0

    # -- introspection ----------------------------------------------------- #
    def config_dict(self) -> dict[str, Any]:
        return {
            "device": "cpu",
            "dtype": "float64",
            "image_feature_dim": self.config.image_feature_dim,
            "text_feature_dim": self.config.text_feature_dim,
            "embed_dim": self.config.embed_dim,
            "fixed_init_seed": self.config.fixed_init_seed,
            "init_scale": self.config.init_scale,
            "default_learning_rate": self.config.learning_rate,
            "default_score_cap": self.config.default_score_cap,
            "torch_version": torch.__version__,
        }

    def current_weights(self) -> dict[str, list[list[float]]]:
        with self._lock:
            return {
                "image_weight": self.tower.image_proj.weight.detach().tolist(),
                "text_weight": self.tower.text_proj.weight.detach().tolist(),
            }

    def initial_weights(self) -> dict[str, list[list[float]]]:
        w_img, w_txt = self.tower.initial_weights()
        return {"image_weight": w_img.tolist(), "text_weight": w_txt.tolist()}

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.tower.reset_initial_weights()
            self.step_count = 0
            return {"ok": True, "step_count": 0, "weights": self.current_weights_locked()}

    def current_weights_locked(self) -> dict[str, list[list[float]]]:
        return {
            "image_weight": self.tower.image_proj.weight.detach().tolist(),
            "text_weight": self.tower.text_proj.weight.detach().tolist(),
        }

    # -- the single training step ----------------------------------------- #
    def train_step(
        self,
        image_features: Sequence[Sequence[float]],
        image_ids: Sequence[str],
        text_features: Sequence[Sequence[float]],
        text_ids: Sequence[str],
        score_cap: int,
        learning_rate: float | None,
    ) -> StepOutcome:
        # Serialise steps so the returned gradients always correspond to the
        # weights that were actually updated.
        with self._lock:
            m = len(image_features)
            n = len(text_features)

            # 1) Positivity / rollback check — happens BEFORE any weight or
            #    gradient state is touched.  Any sample without a same-number
            #    counterpart rejects the entire step.
            pos_txt, pos_img, missing = build_positive_index_lists(
                image_ids, text_ids
            )
            if missing:
                raise MissingPositiveError(
                    f"{len(missing)} sample(s) have no positive counterpart; "
                    "the whole step is rolled back and weights are unchanged",
                    details=missing,
                )
            positive_pair_count = sum(len(v) for v in pos_txt)
            assert sum(len(v) for v in pos_img) == positive_pair_count

            # 2) Feature tensors + dimension checks (float64, CPU).
            X = torch.tensor(image_features, dtype=torch.float64, device="cpu")
            Y = torch.tensor(text_features, dtype=torch.float64, device="cpu")
            if X.shape[1] != self.tower.image_dim:
                raise FeatureDimError(
                    f"image feature width is {X.shape[1]}, but this service's "
                    f"image projection expects {self.tower.image_dim} "
                    "(set IMAGE_FEATURE_DIM or restart with matching config)"
                )
            if Y.shape[1] != self.tower.text_dim:
                raise FeatureDimError(
                    f"text feature width is {Y.shape[1]}, but this service's "
                    f"text projection expects {self.tower.text_dim} "
                    "(set TEXT_FEATURE_DIM or restart with matching config)"
                )
            if not bool(torch.isfinite(X).all()) or not bool(torch.isfinite(Y).all()):
                raise NonFiniteFeatureError("feature vectors must contain only finite numbers")
            if score_cap < 1:
                raise TrainingStepError("score_cap must be >= 1")

            lr = float(
                self.config.learning_rate if learning_rate is None else learning_rate
            )
            if not math.isfinite(lr):
                raise TrainingStepError(
                    "learning_rate must be a finite float64 number"
                )

            # 3) Forward + backward through the bounded chunked kernel.
            #    Only the projection parameters carry grads; features are
            #    plain inputs.  Everything below happens BEFORE any weight
            #    mutation, so any rejection is a whole-step rollback.
            self.tower.zero_grad(set_to_none=True)
            try:
                P = F.linear(X, self.tower.image_proj.weight)
                Q = F.linear(Y, self.tower.text_proj.weight)
                if not (torch.isfinite(P).all() and torch.isfinite(Q).all()):
                    raise NonFiniteComputationError(
                        "projection",
                        "a projected image/text embedding is outside the finite "
                        "float64 range (the pairwise dot-product scores cannot be "
                        "computed safely); step rejected, weights unchanged",
                    )
                loss_out, loss_i2t_out, loss_t2i_out = ChunkedBidirLoss.apply(
                    P, Q, pos_txt, pos_img, m, n, int(score_cap)
                )
                loss_out.backward()
            except KernelNonFiniteError as exc:
                self.tower.zero_grad(set_to_none=True)
                raise NonFiniteComputationError(exc.stage, exc.reason) from exc

            grad_img = self.tower.image_proj.weight.grad
            grad_txt = self.tower.text_proj.weight.grad
            if grad_img is None or grad_txt is None:
                self.tower.zero_grad(set_to_none=True)
                raise NonFiniteComputationError(
                    "backward", "projection gradients were not produced"
                )
            if not (torch.isfinite(grad_img).all() and torch.isfinite(grad_txt).all()):
                self.tower.zero_grad(set_to_none=True)
                raise NonFiniteComputationError(
                    "backward",
                    "a tower weight gradient is outside the finite float64 range; "
                    "step rejected, weights unchanged",
                )

            loss_val = float(loss_out.detach().item())
            li2t = float(loss_i2t_out.detach().item())
            lt2i = float(loss_t2i_out.detach().item())
            if not (math.isfinite(loss_val) and math.isfinite(li2t) and math.isfinite(lt2i)):
                self.tower.zero_grad(set_to_none=True)
                raise NonFiniteComputationError(
                    "forward", "the computed loss is outside the finite float64 range"
                )
            gi_list = grad_img.detach().tolist()
            gt_list = grad_txt.detach().tolist()

            # 4) One joint SGD update with THIS gradient pair, both towers
            #    together.  The candidates are validated BEFORE they touch the
            #    live weights: an overflowing update rejects the whole step and
            #    leaves both towers (and the step counter) at their old values.
            sgd_applied = lr > 0.0
            if sgd_applied:
                new_img = self.tower.image_proj.weight.detach() - lr * grad_img.detach()
                new_txt = self.tower.text_proj.weight.detach() - lr * grad_txt.detach()
                if not (torch.isfinite(new_img).all() and torch.isfinite(new_txt).all()):
                    self.tower.zero_grad(set_to_none=True)
                    raise NonFiniteComputationError(
                        "sgd_update",
                        "applying W <- W - learning_rate * grad would push a tower "
                        "weight outside the finite float64 range; step rejected, "
                        "weights and step counter unchanged",
                    )
                with torch.no_grad():
                    self.tower.image_proj.weight.copy_(new_img)
                    self.tower.text_proj.weight.copy_(new_txt)
            image_after = self.tower.image_proj.weight.detach().tolist()
            text_after = self.tower.text_proj.weight.detach().tolist()

            # Gradients are consumed; clear them so the next step starts clean.
            self.tower.zero_grad(set_to_none=True)
            self.step_count += 1

            return StepOutcome(
                loss=loss_val,
                loss_image_to_text=li2t,
                loss_text_to_image=lt2i,
                image_weight_grad=gi_list,
                text_weight_grad=gt_list,
                image_weight_after=image_after,
                text_weight_after=text_after,
                learning_rate=lr,
                sgd_applied=sgd_applied,
                score_cap=int(score_cap),
                tile_count=tile_count(m, n, int(score_cap)),
                pair_count=m * n,
                image_count=m,
                text_count=n,
                positive_pair_count=positive_pair_count,
                step_index=self.step_count,
                image_weight_grad_shape=tuple(grad_img.shape),
                text_weight_grad_shape=tuple(grad_txt.shape),
            )
