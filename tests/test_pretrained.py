import numpy as np
import pandas as pd
import pytest
import torch

from concept import scConcept
from concept.dataset import MultiSpeciesTokenizer
from concept.model import ContrastiveModel
from concept.utils import build_species_gene_mappings


@pytest.fixture
def concept(train_config, adata, tmp_path):
    """A small untrained scConcept on CPU, with gene names in its mapping CSV."""
    genes = tmp_path / "genes"
    genes.mkdir()
    ids = ["<cls>", "<pad>", *adata.var_names]
    names = [None, None, *(f"Gene{i}" for i in range(adata.n_vars))]
    pd.DataFrame({"gene_id": ids, "token": range(len(ids)), "gene_name": names}).to_csv(
        genes / "hsapiens.csv", index=False
    )

    concept = scConcept()
    concept.cfg = train_config
    concept.gene_mappings_path = genes
    concept.tokenizer = MultiSpeciesTokenizer(build_species_gene_mappings(str(genes), ["hsapiens"]))
    concept.model = ContrastiveModel(
        config=concept.cfg.model,
        pad_token_id=concept.tokenizer.PAD_TOKEN,
        cls_token_id=concept.tokenizer.CLS_TOKEN,
        vocab_sizes=concept.tokenizer.vocab_sizes,
        pretrained_vocabularies=None,
    ).eval()
    concept.device = torch.device("cpu")
    return concept


def test_pretrained_folder_embeds_like_the_original(concept, adata, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kw = {"species": "hsapiens", "batch_size": 8, "num_workers": 0}
    before = concept.extract_embeddings(adata, **kw)["cls_cell_emb"]

    concept.save_pretrained(tmp_path / "pretrained")
    loaded = scConcept.from_pretrained(tmp_path / "pretrained")

    np.testing.assert_array_equal(loaded.extract_embeddings(adata, **kw)["cls_cell_emb"], before)
    assert loaded.species == ["hsapiens"]
    queries = ["gene0", "GENE3", "missing"]
    assert loaded.map_gene_names_to_ids("hsapiens", queries) == concept.map_gene_names_to_ids("hsapiens", queries)
    assert loaded.map_gene_names_to_ids("hsapiens", ["gene0"]) == [adata.var_names[0]]
    with pytest.raises(FileExistsError):
        concept.save_pretrained(tmp_path / "pretrained")
