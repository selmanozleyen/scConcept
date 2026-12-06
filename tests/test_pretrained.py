import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import concept
from concept import ContrastiveModel, scConcept
from concept.dataset import MultiSpeciesTokenizer
from concept.decoder import MLPDecoderModel, TransformerDecoderModel
from concept.pretrained import ContrastiveModelConfig, TransformerDecoderConfig

DECODERS = {
    "mlp": lambda genes: MLPDecoderModel(genes, cell_emb_dim=12, hidden_dims=[10], reconstruction_loss="nb"),
    "transformer": lambda genes: TransformerDecoderModel(
        genes, cell_emb_dim=12, dim_model=8, num_head=2, dim_hid=16, nlayers=1, use_flash_attn=False
    ),
}


def _legacy_api(adata, tmp_path, *, decoder="mlp", precomp_embs_key=None, pretrained=True):
    """An scConcept as load_config_and_model leaves it: a hydra cfg, gene-mapping CSVs, a decoder checkpoint."""
    genes = adata.var_names.tolist()
    names = [f"GENE{i}" if i % 5 else None for i in range(len(genes))]  # some genes have no name
    mappings = tmp_path / "gene_mappings"
    mappings.mkdir(exist_ok=True)
    rows = pd.DataFrame({"gene_id": genes, "gene_name": names, "token": range(2, len(genes) + 2)})
    alias = pd.DataFrame({"gene_id": [genes[1]], "gene_name": ["ALIAS1"], "token": [3]})  # a second name for one gene
    pd.concat([rows, alias]).to_csv(mappings / "hsapiens.csv", index=False)
    tokenizer = MultiSpeciesTokenizer({"hsapiens": {"<cls>": 0, "<pad>": 1, **{g: i + 2 for i, g in enumerate(genes)}}})
    model_cfg = OmegaConf.merge(
        OmegaConf.load(Path(concept.__file__).parent / "conf/model/ContrastiveModel.yaml"),
        {"flash_attention": False, "dim_gene_embs": 8, "dim_model": 16, "num_head": 4, "dim_hid": 32},
        {"nlayers": 2, "projection_dim": 12, "pe_max_len": 64, "dim_pretrained_vocab": 6},
        {"training": {"freeze_pretrained_vocabulary": True, "use_learnable_embs_freq": 0.5}},
    )
    torch.manual_seed(0)
    # stands in for the ESM table, saved with the weights; the Hub's corpus40M-model30M has none
    table = {"hsapiens": torch.randn(len(genes) + 2, 6)} if pretrained else None
    model = ContrastiveModel(
        model_cfg,
        tokenizer.PAD_TOKEN,
        tokenizer.CLS_TOKEN,
        tokenizer.vocab_sizes,
        pretrained_vocabularies=table,
        precomp_embs_key=precomp_embs_key,
    )
    datamodule = {
        "species": ["hsapiens"],
        "normalization": "log1p",  # not the packaged defaults, so a value build() drops shows
        "gene_sampling_strategy": "top",
        "precomp_embs_key": precomp_embs_key,
        "dataset": {"train": {"max_tokens": 10}},  # fewer than the 20 genes, so it changes the embeddings
    }
    api = scConcept(cfg=OmegaConf.create({"model": model_cfg, "datamodule": datamodule}))
    api.model, api.tokenizer, api.gene_mappings_path = model.eval(), tokenizer, mappings
    api.device = torch.device("cpu")
    if decoder is not None:
        api.decoder_model = DECODERS[decoder](genes[:7]).eval()
    return api


def _embed(api, adata):
    torch.manual_seed(0)
    return api.extract_embeddings(adata, species="hsapiens", batch_size=8, num_workers=0)["cls_cell_emb"]


@pytest.mark.parametrize(
    ("decoder", "precomp_embs_key", "pretrained"),
    [("mlp", None, True), ("transformer", "precomp", True), (None, None, True), (None, None, False)],
)
def test_save_and_load_pretrained_round_trip(adata, tmp_path, decoder, precomp_embs_key, pretrained):
    api = _legacy_api(adata, tmp_path, decoder=decoder, precomp_embs_key=precomp_embs_key, pretrained=pretrained)
    api.save_pretrained(tmp_path / "out")

    saved = sorted(str(p.relative_to(tmp_path / "out")) for p in (tmp_path / "out").rglob("*") if p.is_file())
    weights = ["decoder/model.safetensors"] if decoder is not None else []
    assert saved == ["README.md", "config.json", *weights, "model/model.safetensors"]
    config = json.loads((tmp_path / "out/config.json").read_text())
    assert config["type"] == "concept.contrastive_model"
    if decoder is None:
        assert config["decoder"] is None
    else:
        assert config["decoder"]["type"] == f"concept.decoder.{decoder}"
    assert config["vocabularies"]["hsapiens"][:3] == ["<cls>", "<pad>", adata.var_names[0]]
    assert config["gene_ids_by_name"]["hsapiens"]["ALIAS1"] == config["gene_ids_by_name"]["hsapiens"]["GENE1"]
    esm = {"dim_pretrained_vocab": 6, "freeze_pretrained_vocabulary": True, "use_learnable_embs_freq": 0.5}
    assert {key: config[key] for key in esm} == (esm if pretrained else dict.fromkeys(esm))
    assert (config["max_tokens"], config["normalization"], config["gene_sampling_strategy"]) == (10, "log1p", "top")
    assert config["precomp_embs_key"] == precomp_embs_key
    assert "lr" not in config and "training" not in config

    loaded = scConcept.from_pretrained(tmp_path / "out", flash_attention=False)
    api.device = loaded.device  # compare on one device

    np.testing.assert_array_equal(_embed(loaded, adata), _embed(api, adata))
    if decoder is None:
        assert loaded.decoder_model is None
    else:
        embs = torch.randn(3, 12)
        api.decoder_model.to(loaded.device)
        torch.testing.assert_close(loaded.decode(embs)["predictions"], api.decode(embs)["predictions"])
        assert loaded.decode(embs)["output_gene_ids"] == adata.var_names[:7].tolist()
    assert loaded.species == ["hsapiens"]
    if pretrained:
        assert loaded.cfg.model.training.freeze_pretrained_vocabulary is True
        assert loaded.cfg.model.training.use_learnable_embs_freq == 0.5
    assert loaded.get_gene_name_to_id_mapping("hsapiens") == api.get_gene_name_to_id_mapping("hsapiens")
    assert loaded.map_gene_names_to_ids("hsapiens", ["alias1", "gene1", "nope"]) == [adata.var_names[1]] * 2 + ["nope"]
    with pytest.raises(ValueError, match="No gene names for species 'mmusculus'"):
        loaded.get_gene_name_to_id_mapping("mmusculus")
    loaded.get_gene_name_to_id_mapping("hsapiens").clear()  # a copy: the model keeps its names
    assert loaded.get_gene_name_to_id_mapping("hsapiens") == api.get_gene_name_to_id_mapping("hsapiens")

    # a reloaded model saves the same config, without the gene-mapping CSVs
    loaded.save_pretrained(tmp_path / "again")
    assert (tmp_path / "again/config.json").read_text() == (tmp_path / "out/config.json").read_text()


@pytest.mark.parametrize("precomp_embs_key", [None, "precomp"])
def test_fine_tune_a_loaded_model(adata, tmp_path, precomp_embs_key):
    _legacy_api(adata, tmp_path, precomp_embs_key=precomp_embs_key).save_pretrained(tmp_path / "out")
    loaded = scConcept.from_pretrained(tmp_path / "out", flash_attention=False)
    before = loaded.model.transformer_encoder.state_dict()["layers.0.linear1.weight"].clone().cpu()
    adata.obs["dataset"] = "one"
    adata.obsm["precomp"] = np.random.default_rng(0).normal(size=(adata.n_obs, 12)).astype(np.float32)
    loaded.train(adata, species="hsapiens", max_steps=2, batch_size=8, num_workers=0, save_dir=tmp_path / "logs")
    assert not torch.equal(loaded.model.transformer_encoder.state_dict()["layers.0.linear1.weight"].cpu(), before)
    assert all(not emb.weight.requires_grad for emb in loaded.model.gene_token_encoder.pretrained_embs.values())
    assert loaded.model.precomp_embs_key == precomp_embs_key  # train() resets it from cfg.datamodule


def test_load_pretrained_from_a_subfolder(adata, tmp_path):
    _legacy_api(adata, tmp_path).save_pretrained(tmp_path / "repo/small")
    loaded = scConcept.from_pretrained(tmp_path / "repo", subfolder="small", flash_attention=False)
    assert loaded.decoder_model is not None


def test_save_pretrained_refuses_a_vocabulary_with_gaps(adata, tmp_path):
    api = _legacy_api(adata, tmp_path)
    api.tokenizer.get_tokenizer("hsapiens").gene_mapping[adata.var_names[0]] = 1000
    with pytest.raises(ValueError, match="not 0.."):
        api.save_pretrained(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_save_pretrained_refuses_to_overwrite_unless_asked(adata, tmp_path):
    api = _legacy_api(adata, tmp_path)
    api.save_pretrained(tmp_path / "out")
    api.decoder_model = None
    with pytest.raises(FileExistsError):
        api.save_pretrained(tmp_path / "out")
    assert ContrastiveModelConfig.load_folder(tmp_path / "out")[0].decoder is not None
    api.save_pretrained(tmp_path / "out", overwrite=True)
    assert ContrastiveModelConfig.load_folder(tmp_path / "out")[0].decoder is None
    assert not (tmp_path / "out/decoder").exists()


def test_from_pretrained_passes_revision_through(adata, tmp_path):
    _legacy_api(adata, tmp_path).save_pretrained(tmp_path / "out")
    with pytest.raises(ValueError, match="revision"):
        scConcept.from_pretrained(tmp_path / "out", revision="v1")


def test_load_config_and_model_after_from_pretrained_forgets_the_old_model(adata, tmp_path):
    legacy = _legacy_api(adata, tmp_path)
    legacy.save_pretrained(tmp_path / "out")
    torch.save({"model": legacy.model.state_dict()}, tmp_path / "model.ckpt")  # a Fabric checkpoint
    OmegaConf.save(legacy.cfg, tmp_path / "config.yaml")
    renamed = tmp_path / "renamed"
    renamed.mkdir()
    genes = ["<cls>", "<pad>", *adata.var_names]
    names = [None, None, *(f"OTHER{i}" for i in range(2, len(genes)))]
    pd.DataFrame({"gene_id": genes, "gene_name": names, "token": range(len(genes))}).to_csv(
        renamed / "hsapiens.csv", index=False
    )

    api = scConcept.from_pretrained(tmp_path / "out", flash_attention=False)
    assert api.decoder_model is not None
    api.load_config_and_model(
        config=tmp_path / "config.yaml",
        model_path=tmp_path / "model.ckpt",
        gene_mappings_path=renamed,
        pretrained_vocabulary_path=tmp_path,  # any path: the table's values come from the checkpoint
    )
    assert api.map_gene_names_to_ids("hsapiens", ["OTHER3", "GENE1"]) == [adata.var_names[1], "GENE1"]
    assert api.decoder_model is None  # the new checkpoint has none


def test_save_pretrained_without_gene_names(adata, tmp_path, caplog):
    api = _legacy_api(adata, tmp_path)
    csv = tmp_path / "gene_mappings/hsapiens.csv"
    pd.read_csv(csv).drop(columns="gene_name").to_csv(csv, index=False)
    api.save_pretrained(tmp_path / "out")
    assert "Saving hsapiens without gene names" in caplog.text
    loaded = scConcept.from_pretrained(tmp_path / "out", flash_attention=False)
    assert loaded.get_gene_name_to_id_mapping("hsapiens") == {}


def test_transformer_decoder_loads_on_gpu_without_flash_attn(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("concept.pretrained.FLASH_ATTN_AVAILABLE", False)
    config = TransformerDecoderConfig(output_gene_ids=("a", "b"), cell_emb_dim=4, dim_model=8, num_head=2, nlayers=1)
    assert config.build().hparams["use_flash_attn"] is False
