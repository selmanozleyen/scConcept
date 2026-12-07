"""scConcept models as :mod:`modelbinder` folders, in the Hugging Face Hub layout.

A folder holds ``config.json`` (:class:`ContrastiveModelConfig`), ``model/model.safetensors`` (the
:class:`~concept.model.ContrastiveModel` weights, pretrained gene embeddings included) and, for a model with a decoder,
``decoder/model.safetensors``. The config holds what the model is: its architecture, how cells are tokenized, each
species' vocabulary and gene names, and its decoder. How it was trained stays out. Nothing is pickled.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal

from modelbinder.pretrained import PretrainedConfig
from modelbinder.registry import ComponentConfig, component
from omegaconf import DictConfig, OmegaConf

from .dataset import MultiSpeciesTokenizer
from .decoder import MLPDecoderModel, TransformerDecoderModel
from .model import FLASH_ATTN_AVAILABLE, ContrastiveModel
from .utils import create_placeholder_vocabulary

__all__ = ["ContrastiveModelConfig", "DecoderConfig", "MLPDecoderConfig", "TransformerDecoderConfig"]

_CONF = Path(__file__).parent / "conf"
# the ContrastiveModel attributes that shape its weights or its embeddings, named as in its config
_ARCH = (
    "dim_model",
    "dim_gene_embs",
    "dim_hid",
    "num_head",
    "nlayers",
    "dropout",
    "projection_dim",
    "decoder_head",
    "norm_scheme",
    "activation",
    "input_encoding",
    "pe_max_len",
    "mask_value",
    "cls_value",
)
_MODEL_ATTR_NAMES = {"mask_value": "MASK_VALUE", "cls_value": "CLS_VALUE"}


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
        target = {"mlp": MLPDecoderConfig, "transformer": TransformerDecoderConfig}[decoder.model_type]
        return target(**{key: decoder.hparams[key] for key in target.model_fields if key in decoder.hparams})

    def build(self, *, flash_attention: bool = True) -> MLPDecoderModel | TransformerDecoderModel:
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

    def build(self, *, flash_attention: bool = True) -> TransformerDecoderModel:
        """The decoder, its weights not yet loaded; flash attention only where ``flash_attn`` is installed."""
        return TransformerDecoderModel(**dict(self), use_flash_attn=flash_attention and FLASH_ATTN_AVAILABLE)


@component("concept.contrastive_model")
class ContrastiveModelConfig(PretrainedConfig):
    """What ``config.json`` holds: everything needed to rebuild a model.

    Training settings stay out, except how fine-tuning treats the pretrained gene embedding table; fine-tuning uses
    the packaged defaults for the rest.
    """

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
    freeze_pretrained_vocabulary: bool | None = None
    """Whether fine-tuning keeps the pretrained gene embedding table frozen; None for a model without one."""
    use_learnable_embs_freq: float | None = None
    """How often fine-tuning adds the learnable gene embeddings to the pretrained ones; None for a model without one."""
    precomp_embs_key: str | None = None
    """Set for a model trained against precomputed embeddings; its cell embeddings are not L2-normalized."""
    normalization: str
    gene_sampling_strategy: str
    max_tokens: int
    vocabularies: dict[str, tuple[str, ...]]
    """Each species' gene IDs in token order, special tokens included."""
    gene_ids_by_name: dict[str, dict[str, str]]
    """Each species' ``{gene_name: gene_id}``, as :meth:`concept.scConcept.get_gene_name_to_id_mapping` returns it."""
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
        vocabularies = {}
        for species in tokenizer.species:
            mapping = tokenizer.get_tokenizer(species).gene_mapping
            genes = sorted(mapping, key=mapping.get)
            if [mapping[gene] for gene in genes] != list(range(len(genes))):
                raise ValueError(f"{species}'s tokens are not 0..{len(genes) - 1}, so its vocabulary is not a list.")
            vocabularies[species] = tuple(map(str, genes))
        encoder = model.gene_token_encoder
        pretrained = encoder.pretrained_vocabulary_available
        return cls(
            **{key: getattr(model, _MODEL_ATTR_NAMES.get(key, key)) for key in _ARCH},
            dim_pretrained_vocab=encoder.adapter1.in_features if pretrained else None,
            freeze_pretrained_vocabulary=cfg.model.training.freeze_pretrained_vocabulary if pretrained else None,
            use_learnable_embs_freq=cfg.model.training.get("use_learnable_embs_freq") if pretrained else None,
            precomp_embs_key=model.precomp_embs_key,
            normalization=cfg.datamodule.normalization,
            gene_sampling_strategy=cfg.datamodule.gene_sampling_strategy,
            max_tokens=cfg.datamodule.dataset.train.max_tokens,
            vocabularies=vocabularies,
            gene_ids_by_name={species: gene_name_to_id[species] for species in vocabularies},
            decoder=DecoderConfig.from_trained(decoder) if decoder is not None else None,
        )

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: an scConcept model and how to load it."""
        return (
            "---\nlibrary_name: sc-concept\n---\n\n"
            "Load with `concept.scConcept.from_pretrained(repo_id)`, adding `subfolder=` for a model in a subfolder.\n"
        )

    def build(self, *, flash_attention: bool = True) -> tuple[ContrastiveModel, MultiSpeciesTokenizer, DictConfig]:
        """The model with its weights not yet loaded, its tokenizer, and the ``cfg`` :class:`~concept.scConcept` reads."""
        tokenizer = MultiSpeciesTokenizer(
            {species: {gene: token for token, gene in enumerate(genes)} for species, genes in self.vocabularies.items()}
        )
        # ContrastiveModel and scConcept.train also read training settings; the packaged defaults fill them
        model_cfg = OmegaConf.merge(
            OmegaConf.load(_CONF / "model/ContrastiveModel.yaml"),
            {key: getattr(self, key) for key in _ARCH},
            {"flash_attention": flash_attention, "dim_pretrained_vocab": self.dim_pretrained_vocab},
        )
        pretrained = None
        if self.dim_pretrained_vocab is not None:
            pretrained = create_placeholder_vocabulary(tokenizer, self.dim_pretrained_vocab)
            model_cfg.training.freeze_pretrained_vocabulary = self.freeze_pretrained_vocabulary
            model_cfg.training.use_learnable_embs_freq = self.use_learnable_embs_freq
        model = ContrastiveModel(
            model_cfg,
            tokenizer.PAD_TOKEN,
            tokenizer.CLS_TOKEN,
            tokenizer.vocab_sizes,
            pretrained_vocabularies=pretrained,
            precomp_embs_key=self.precomp_embs_key,
        )
        datamodule = OmegaConf.load(_CONF / "datamodule/DataModuleBasic.yaml")
        del datamodule["defaults"]  # the pretraining corpus; train() sets its own data
        datamodule.dataset.val = datamodule.dataloader.val = None
        datamodule.dataset.train.split = None
        datamodule.dataset.train.panel_selection = "random"  # panels are not saved; set "mixed" and pass panels_dir
        datamodule.dataset.train.max_tokens = self.max_tokens
        datamodule.species = list(self.vocabularies)
        datamodule.normalization = self.normalization
        datamodule.gene_sampling_strategy = self.gene_sampling_strategy
        datamodule.precomp_embs_key = self.precomp_embs_key
        return model, tokenizer, OmegaConf.create({"model": model_cfg, "datamodule": datamodule})
