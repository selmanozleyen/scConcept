"""Fit a loaded scConcept model using annbatch input stores."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from concept.data.annbatch import AnnbatchBatches
from concept.data.collate import Collate

KEYS = [
    "max_tokens",
    "min_tokens",
    "panel_selection",
    "panel_selection_mixed_prob",
    "panel_filter_regex",
    "panel_size_min",
    "panel_size_max",
    "panel_overlap",
    "panel_max_drop_rate",
    "feature_max_drop_rate",
    "qc_threshold",
    "max_total_seq_length",
]


class Throughput(L.Callback):
    """Logs training steps per second, from step 10 on."""

    def __init__(self):
        self.t0, self.steps = None, 0

    def on_train_batch_end(self, trainer, *args):
        """Every 100 steps, the rate since step 10."""
        if trainer.global_step == 10:
            self.t0, self.steps = time.perf_counter(), trainer.global_step
        if self.t0 and trainer.global_step % 100 == 0:
            rate = (trainer.global_step - self.steps) / (time.perf_counter() - self.t0)
            trainer.logger.log_metrics({"steps_per_s": rate}, step=trainer.global_step)


def fit_annbatch(
    concept,
    stores: Sequence[str],
    logs: str | Path,
    *,
    steps: int,
    batch_size: int = 128,
    gene_id_column: str = "ensembl_id",
    species: str = "hsapiens",
    workers: int = 4,
    accelerator: str = "auto",
    precision: str = "bf16-mixed",
    seed: int | None = None,
) -> None:
    """Train the model in place using the existing scConcept collate and optimizer."""
    if seed is not None:
        L.seed_everything(seed)
    cfg = concept.cfg
    kwargs = OmegaConf.to_container(cfg.datamodule.dataset, resolve=True)["train"]
    collate = Collate(
        tokenizer=concept.tokenizer,
        panels_path=concept.panels_dir,
        split_input=True,
        gene_sampling_strategy=cfg.datamodule.gene_sampling_strategy,
        model_speed_sanity_check=False,
        stage="train",
        **{k: kwargs[k] for k in KEYS if k in kwargs},
    )
    batches = AnnbatchBatches(
        stores,
        concept.tokenizer,
        collate,
        species=species,
        gene_id_column=gene_id_column,
        batch_size=batch_size,
        normalization=cfg.datamodule.normalization,
        seed=0 if seed is None else seed,
    )
    print(
        json.dumps({"stores": stores, "cells": batches.n_obs, "tokens_per_store": [len(t) for t in batches.tokens]}),
        flush=True,
    )

    model = concept.model
    model.world_size, model.val_loader_names = 1, []
    model.train()
    trainer = L.Trainer(
        max_steps=steps,
        logger=CSVLogger(logs, name="", version=""),
        accelerator=accelerator,
        devices=1,
        precision=precision,
        log_every_n_steps=25,
        callbacks=[Throughput()],
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
    )
    trainer.fit(model, torch.utils.data.DataLoader(batches, batch_size=None, num_workers=workers))
