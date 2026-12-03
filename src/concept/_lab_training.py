"""Adapter for the lab training command."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

if TYPE_CHECKING:
    from lab_training.cli import RunContext, Task


class ContrastiveFitRecipe(BaseModel):
    """Local assets and batch settings for joint scConcept fine-tuning."""

    model_config = ConfigDict(extra="forbid")
    inputs: str = "cells"
    config_path: Path
    checkpoint: Path
    gene_mappings: Path
    panels: Path
    pretrained_vocabulary: Path | None = None
    steps: PositiveInt
    batch_size: int = Field(default=128, ge=5)
    workers: NonNegativeInt = 4
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    species: str = "hsapiens"
    gene_id_column: str = "ensembl_id"
    accelerator: Literal["auto", "cpu", "gpu", "mps"] = "auto"
    precision: Literal["32-true", "bf16-mixed"] = "bf16-mixed"


def _fit(recipe: ContrastiveFitRecipe, ctx: RunContext) -> None:
    from concept import scConcept
    from concept._annbatch_fit import fit_annbatch
    from concept.binder import save

    output = ctx.output / "model"
    if (output / "config.json").exists():
        raise FileExistsError(f"{output} already contains a trained model")
    concept = scConcept()
    concept.load_config_and_model(
        config=ctx.recipe_root / recipe.config_path,
        model_path=ctx.recipe_root / recipe.checkpoint,
        gene_mappings_path=ctx.recipe_root / recipe.gene_mappings,
        panels_dir=ctx.recipe_root / recipe.panels,
        pretrained_vocabulary_path=(
            ctx.recipe_root / recipe.pretrained_vocabulary if recipe.pretrained_vocabulary is not None else None
        ),
    )
    logs = ctx.output / "training"
    fit_annbatch(
        concept,
        [str(source.base) for source in ctx.inputs[recipe.inputs]],
        logs,
        steps=recipe.steps,
        batch_size=recipe.batch_size,
        gene_id_column=recipe.gene_id_column,
        species=recipe.species,
        workers=recipe.workers,
        accelerator=recipe.accelerator,
        precision=recipe.precision,
        seed=recipe.seed,
    )
    save(concept, output)


def load_task(recipe: dict, ctx: RunContext) -> Task:
    """Bind the fit task to one named group of local training stores."""
    from lab_training.cli import Task

    config = ContrastiveFitRecipe.model_validate(recipe)
    if config.inputs not in ctx.inputs:
        raise ValueError(f"unknown scConcept input binding {config.inputs!r}")
    if any(source.overlays or source.obs for source in ctx.inputs[config.inputs]):
        raise ValueError("the scConcept annbatch loader requires prepared Zarr bases")
    return Task(fit=partial(_fit, config, ctx))
