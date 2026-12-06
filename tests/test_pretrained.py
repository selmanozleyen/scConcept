import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from concept import ContrastiveModel, scConcept
from concept.dataset import MultiSpeciesTokenizer
from concept.decoder import MLPDecoderModel
from concept.pretrained import ContrastiveModelConfig


def _legacy_api(adata, tmp_path):
    """An scConcept as load_config_and_model leaves it: a hydra cfg, gene-mapping CSVs, a decoder checkpoint."""
    genes = adata.var_names.tolist()
    names = [f"GENE{i}" if i % 5 else None for i in range(len(genes))]  # some genes have no name
    mappings = tmp_path / "gene_mappings"
    mappings.mkdir()
    pd.DataFrame({"gene_id": genes, "gene_name": names, "token": range(2, len(genes) + 2)}).to_csv(
        mappings / "hsapiens.csv", index=False
    )
    tokenizer = MultiSpeciesTokenizer({"hsapiens": {"<cls>": 0, "<pad>": 1, **{g: i + 2 for i, g in enumerate(genes)}}})
    model_cfg = OmegaConf.merge(
        OmegaConf.load(Path(__import__("concept").__file__).parent / "conf/model/ContrastiveModel.yaml"),
        {"flash_attention": False, "dim_gene_embs": 8, "dim_model": 16, "num_head": 4, "dim_hid": 32},
        {"nlayers": 2, "projection_dim": 12, "pe_max_len": 64, "dim_pretrained_vocab": 6},
    )
    torch.manual_seed(0)
    pretrained = {"hsapiens": torch.randn(len(genes) + 2, 6)}  # stands in for the ESM table, saved with the weights
    model = ContrastiveModel(
        model_cfg, tokenizer.PAD_TOKEN, tokenizer.CLS_TOKEN, tokenizer.vocab_sizes, pretrained_vocabularies=pretrained
    )
    api = scConcept(
        cfg=OmegaConf.create(
            {
                "model": model_cfg,
                "datamodule": {
                    "species": ["hsapiens"],
                    "normalization": "raw",
                    "gene_sampling_strategy": "top-nonzero",
                    "precomp_embs_key": None,
                    "dataset": {"train": {"max_tokens": 32}},
                },
            }
        )
    )
    api.model, api.tokenizer, api.gene_mappings_path = model.eval(), tokenizer, mappings
    api.device = torch.device("cpu")
    api.decoder_model = MLPDecoderModel(
        output_gene_ids=genes[:7], cell_emb_dim=12, hidden_dims=[10], reconstruction_loss="nb"
    ).eval()
    return api


def _embed(api, adata):
    torch.manual_seed(0)
    return api.extract_embeddings(adata, species="hsapiens", batch_size=8, num_workers=0)["cls_cell_emb"]


def test_save_and_load_pretrained_round_trip(adata, tmp_path):
    api = _legacy_api(adata, tmp_path)
    api.save_pretrained(tmp_path / "out")

    saved = sorted(str(p.relative_to(tmp_path / "out")) for p in (tmp_path / "out").rglob("*") if p.is_file())
    assert saved == ["README.md", "config.json", "decoder/model.safetensors", "model/model.safetensors"]
    config = json.loads((tmp_path / "out/config.json").read_text())
    assert config["type"] == "concept.contrastive_model"
    assert config["decoder"]["type"] == "concept.decoder.mlp"
    assert config["vocabularies"]["hsapiens"][:3] == ["<cls>", "<pad>", adata.var_names[0]]
    assert config["gene_names"]["hsapiens"][:4] == [None, None, None, "GENE1"]
    assert "lr" not in config and "training" not in config

    loaded = scConcept.from_pretrained(tmp_path / "out", flash_attention=False)

    np.testing.assert_array_equal(_embed(loaded, adata), _embed(api, adata))
    embs = torch.randn(3, 12)
    for key in ("predictions", "theta"):
        torch.testing.assert_close(loaded.decode(embs)[key], api.decode(embs)[key])
    assert loaded.decode(embs)["output_gene_ids"] == adata.var_names[:7].tolist()
    assert loaded.species == ["hsapiens"]
    assert loaded.get_gene_name_to_id_mapping("hsapiens") == api.get_gene_name_to_id_mapping("hsapiens")
    assert loaded.map_gene_names_to_ids("hsapiens", ["gene1", "nope"]) == [adata.var_names[1], "nope"]

    # a reloaded model saves the same config, without the gene-mapping CSVs
    loaded.save_pretrained(tmp_path / "again")
    assert (tmp_path / "again/config.json").read_text() == (tmp_path / "out/config.json").read_text()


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


def test_save_pretrained_keeps_an_earlier_save(adata, tmp_path):
    api = _legacy_api(adata, tmp_path)
    api.save_pretrained(tmp_path / "out")
    with pytest.raises(FileExistsError):
        api.save_pretrained(tmp_path / "out")
    api.save_pretrained(tmp_path / "out", overwrite=True)
    assert ContrastiveModelConfig.load_folder(tmp_path / "out")[0].decoder is not None
