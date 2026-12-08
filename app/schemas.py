"""Pydantic schemas for the single-step training API."""

from __future__ import annotations

from typing import Optional, Union

from pydantic import BaseModel, Field, model_validator

from .config import settings

# Artifact numbers may be strings ("ART-A") or numeric (1001); the kernel
# normalises them with str() so "1001" and 1001 refer to the same artifact.
ArtifactId = Union[str, int]


class TrainStepRequest(BaseModel):
    """One training step batch.

    ``image_features[k]`` is the feature vector of the k-th photo (or image
    item) and ``image_ids[k]`` its artifact number; several rows may share the
    same artifact number (multiple photos).  Text side is analogous and may
    contain several descriptions per artifact.  Every same-number
    image/text pair is a positive.
    """

    image_features: list[list[float]] = Field(
        ..., min_length=1, description="M image feature vectors"
    )
    image_ids: list[ArtifactId] = Field(..., min_length=1, description="Artifact number per image row")
    text_features: list[list[float]] = Field(
        ..., min_length=1, description="N text feature vectors"
    )
    text_ids: list[ArtifactId] = Field(..., min_length=1, description="Artifact number per text row")

    score_cap: int = Field(
        default=settings.default_score_cap,
        ge=1,
        description="Max number of pairwise scores kept live at once; >= 1. "
        "Smaller than a row width is allowed.",
    )
    learning_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="SGD learning rate for this step; defaults to LEARNING_RATE. "
        "0 computes and returns gradients without changing weights.",
    )

    @model_validator(mode="after")
    def _check_row_counts_and_widths(self) -> "TrainStepRequest":
        if len(self.image_features) != len(self.image_ids):
            raise ValueError(
                f"image_features has {len(self.image_features)} rows but "
                f"image_ids has {len(self.image_ids)} entries"
            )
        if len(self.text_features) != len(self.text_ids):
            raise ValueError(
                f"text_features has {len(self.text_features)} rows but "
                f"text_ids has {len(self.text_ids)} entries"
            )

        img_width = len(self.image_features[0])
        if img_width == 0:
            raise ValueError("image feature vectors must be non-empty")
        for k, row in enumerate(self.image_features):
            if len(row) != img_width:
                raise ValueError(
                    f"image_features row {k} has width {len(row)}, expected {img_width}"
                )

        txt_width = len(self.text_features[0])
        if txt_width == 0:
            raise ValueError("text feature vectors must be non-empty")
        for k, row in enumerate(self.text_features):
            if len(row) != txt_width:
                raise ValueError(
                    f"text_features row {k} has width {len(row)}, expected {txt_width}"
                )
        return self
