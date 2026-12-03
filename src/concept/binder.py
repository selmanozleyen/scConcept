"""scConcept's spec in modelbinder's Hub layout.

``config.json`` holds the model config, the inference settings from ``cfg.datamodule`` and the gene
vocabulary; ``module/model.safetensors`` holds the weights. Nothing is pickled, and the folder uploads to
the Hub as it is. Use :meth:`concept.scConcept.save_pretrained` and :meth:`concept.scConcept.from_pretrained`.
"""

from __future__ import annotations

from typing import Any

from modelbinder.registry import Component, component
from omegaconf import OmegaConf

from concept.dataset import MultiSpeciesTokenizer
from concept.model import ContrastiveModel
from concept.utils import create_placeholder_vocabulary


@component("scconcept.contrastive")
class ContrastiveModelConfig(Component):
    """What a saved :class:`~concept.model.ContrastiveModel` is: its config and the genes its tokens stand for."""

    model: dict[str, Any]
    """The model's config (``cfg.model``)."""
    datamodule: dict[str, Any]
    """The ``cfg.datamodule`` settings embedding reads: species, normalization, gene sampling, max tokens."""
    gene_mappings: dict[str, dict[str, int]]
    """Per species, gene ID to token, special tokens included."""
    gene_names: dict[str, dict[str, str]]
    """Per species, gene name to gene ID."""
    pretrained_vocabulary: bool = False
    """Whether the model was built with pretrained gene embeddings; their tensors are in the weights."""

    def build(self) -> tuple[ContrastiveModel, MultiSpeciesTokenizer]:
        """The model, with fresh weights, and the tokenizer for its genes."""
        tokenizer = MultiSpeciesTokenizer(self.gene_mappings)
        config = OmegaConf.create(self.model)
        vocabularies = (
            create_placeholder_vocabulary(tokenizer, config.dim_pretrained_vocab)
            if self.pretrained_vocabulary
            else None
        )
        model = ContrastiveModel(
            config=config,
            pad_token_id=tokenizer.PAD_TOKEN,
            cls_token_id=tokenizer.CLS_TOKEN,
            vocab_sizes=tokenizer.vocab_sizes,
            pretrained_vocabularies=vocabularies,
        )
        return model, tokenizer
