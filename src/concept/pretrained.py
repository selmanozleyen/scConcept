"""scConcept models as :mod:`modelbinder` folders, in the Hugging Face Hub layout.

A folder holds ``config.json`` (:class:`ContrastiveModelConfig`), ``model/model.safetensors`` (the
:class:`~concept.model.ContrastiveModel` weights, pretrained gene embeddings included) and, for a model with a decoder,
``decoder/model.safetensors``. The config holds what the model is: its architecture, how cells are tokenized, each
species' vocabulary and gene names, and its decoder. How it was trained stays out. Nothing is pickled.

Several models can share one Hub repo, one per subfolder: save each with :meth:`concept.scConcept.save_pretrained`,
upload it with ``HfApi().upload_folder(repo_id=..., folder_path=..., path_in_repo=<name>)`` and load it with
``scConcept.from_pretrained(repo_id, subfolder=<name>)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal

from modelbinder.pretrained import PretrainedConfig
from modelbinder.registry import ComponentConfig, component
from omegaconf import DictConfig, OmegaConf

from .dataset import MultiSpeciesTokenizer
from .decoder import MLPDecoderModel, TransformerDecoderModel
from .model import ContrastiveModel
from .utils import create_placeholder_vocabulary

__all__ = ["ContrastiveModelConfig", "DecoderConfig", "MLPDecoderConfig", "TransformerDecoderConfig"]

# ContrastiveModel attribute -> config key, for the fields that shape its weights or its embeddings
_ARCH = {
    "dim_model": "dim_model",
    "dim_gene_embs": "dim_gene_embs",
    "dim_hid": "dim_hid",
    "num_head": "num_head",
    "nlayers": "nlayers",
    "dropout": "dropout",
    "projection_dim": "projection_dim",
    "decoder_head": "decoder_head",
    "norm_scheme": "norm_scheme",
    "activation": "activation",
    "input_encoding": "input_encoding",
    "pe_max_len": "pe_max_len",
    "MASK_VALUE": "mask_value",
    "CLS_VALUE": "cls_value",
}


class DecoderConfig(ComponentConfig):
    """Family base: a decoder from this model's cell embeddings to gene expression."""

    model_cls: ClassVar[type]
    output_gene_ids: tuple[str, ...]
    cell_emb_dim: int
    dropout: float = 0.1
    reconstruction_loss: str = "mse"

    @classmethod
    def from_trained(cls, decoder: MLPDecoderModel | TransformerDecoderModel) -> DecoderConfig:
        """The config of a built decoder, read from its saved hyperparameters."""
        target = {MLPDecoderModel: MLPDecoderConfig, TransformerDecoderModel: TransformerDecoderConfig}[type(decoder)]
        return target(**{key: decoder.hparams[key] for key in target.model_fields if key in decoder.hparams})

    def build(self) -> MLPDecoderModel | TransformerDecoderModel:
        """The decoder, its weights not yet loaded."""
        return self.model_cls(**dict(self))


@component("concept.decoder.mlp")
class MLPDecoderConfig(DecoderConfig):
    """:class:`~concept.decoder.MLPDecoderModel`."""

    model_cls = MLPDecoderModel
    hidden_dims: tuple[int, ...] | None = None


@component("concept.decoder.transformer")
class TransformerDecoderConfig(DecoderConfig):
    """:class:`~concept.decoder.TransformerDecoderModel`."""

    model_cls = TransformerDecoderModel
    dim_model: int = 128
    num_head: int = 8
    dim_hid: int = 256
    nlayers: int = 6


@component("concept.contrastive_model")
class ContrastiveModelConfig(PretrainedConfig):
    """What ``config.json`` holds: everything needed to rebuild a model, nothing about how it was trained."""

    dim_model: int
    dim_gene_embs: int
    dim_hid: int
    num_head: int
    nlayers: int
    dropout: float
    projection_dim: int | None
    decoder_head: bool
    norm_scheme: Literal["pre", "post"]
    activation: Literal["relu", "gelu"]
    input_encoding: Literal["rank_encoding", "value_encoding"]
    pe_max_len: int
    mask_value: int
    cls_value: int
    dim_pretrained_vocab: int | None
    """Width of the pretrained gene embedding table, or None for a model without one. Its values are in the weights."""
    precomp_embs_key: str | None = None
    """Set for a model trained against precomputed embeddings; its cell embeddings are not L2-normalized."""
    normalization: str
    gene_sampling_strategy: str
    max_tokens: int
    vocabularies: dict[str, tuple[str, ...]]
    """Each species' gene IDs in token order, special tokens included."""
    gene_names: dict[str, tuple[str | None, ...]]
    """Each vocabulary entry's gene name, or None where it has none."""
    decoder: DecoderConfig | None = None

    @classmethod
    def from_trained(
        cls,
        cfg: DictConfig,
        tokenizer: MultiSpeciesTokenizer,
        model: ContrastiveModel,
        gene_name_to_id: dict[str, dict[str, str]],
        decoder: MLPDecoderModel | TransformerDecoderModel | None = None,
    ) -> ContrastiveModelConfig:
        """The config of a built model, its tokenizer, its ``{species: {gene_name: gene_id}}`` and its decoder."""
        vocabularies, gene_names = {}, {}
        for species in tokenizer.species:
            mapping = tokenizer.get_tokenizer(species).gene_mapping
            genes = sorted(mapping, key=mapping.get)
            if [mapping[gene] for gene in genes] != list(range(len(genes))):
                raise ValueError(f"{species}'s tokens are not 0..{len(genes) - 1}, so its vocabulary is not a list.")
            vocabularies[species] = tuple(map(str, genes))
            id_to_name = {gene_id: name for name, gene_id in gene_name_to_id.get(species, {}).items()}
            gene_names[species] = tuple(id_to_name.get(gene) for gene in vocabularies[species])
        encoder = model.gene_token_encoder
        return cls(
            **{key: getattr(model, attr) for attr, key in _ARCH.items()},
            dim_pretrained_vocab=encoder.adapter1.in_features if encoder.pretrained_vocabulary_available else None,
            precomp_embs_key=model.precomp_embs_key,
            normalization=cfg.datamodule.normalization,
            gene_sampling_strategy=cfg.datamodule.gene_sampling_strategy,
            max_tokens=cfg.datamodule.dataset.train.max_tokens,
            vocabularies=vocabularies,
            gene_names=gene_names,
            decoder=DecoderConfig.from_trained(decoder) if decoder is not None else None,
        )

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: an scConcept model and how to load it."""
        return (
            "---\nlibrary_name: sc-concept\n---\n\n"
            "Load with `concept.scConcept.from_pretrained(repo_id)`, adding `subfolder=` for a model in a subfolder.\n"
        )

    def gene_name_to_id(self) -> dict[str, dict[str, str]]:
        """``{species: {gene_name: gene_id}}``, as :meth:`concept.scConcept.get_gene_name_to_id_mapping` returns."""
        return {
            species: {name: gene for gene, name in zip(self.vocabularies[species], names, strict=True) if name}
            for species, names in self.gene_names.items()
        }

    def build(self, *, flash_attention: bool = True) -> tuple[ContrastiveModel, MultiSpeciesTokenizer, DictConfig]:
        """The model with its weights not yet loaded, its tokenizer, and the ``cfg`` :class:`~concept.scConcept` reads."""
        tokenizer = MultiSpeciesTokenizer(
            {species: {gene: token for token, gene in enumerate(genes)} for species, genes in self.vocabularies.items()}
        )
        # ContrastiveModel also reads training settings; the packaged defaults fill them
        model_cfg = OmegaConf.merge(
            OmegaConf.load(Path(__file__).parent / "conf/model/ContrastiveModel.yaml"),
            {key: getattr(self, key) for key in _ARCH.values()},
            {"flash_attention": flash_attention, "dim_pretrained_vocab": self.dim_pretrained_vocab},
        )
        pretrained = (
            create_placeholder_vocabulary(tokenizer, self.dim_pretrained_vocab) if self.dim_pretrained_vocab else None
        )
        model = ContrastiveModel(
            model_cfg,
            tokenizer.PAD_TOKEN,
            tokenizer.CLS_TOKEN,
            tokenizer.vocab_sizes,
            pretrained_vocabularies=pretrained,
            precomp_embs_key=self.precomp_embs_key,
        )
        cfg = OmegaConf.create(
            {
                "model": model_cfg,
                "datamodule": {
                    "species": list(self.vocabularies),
                    "normalization": self.normalization,
                    "gene_sampling_strategy": self.gene_sampling_strategy,
                    "precomp_embs_key": self.precomp_embs_key,
                    "dataset": {"train": {"max_tokens": self.max_tokens}},
                },
            }
        )
        return model, tokenizer, cfg
