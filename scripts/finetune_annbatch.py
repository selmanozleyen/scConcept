"""Jointly fine-tune a pretrained scConcept on several stores streamed by annbatch.

    python scripts/finetune_annbatch.py CACHE_DIR MODEL_NAME OUT --steps 2000 --stores a.zarr b.zarr ...

The model, tokenizer, collate and optimizer are scConcept's (as ``scConcept.train`` builds them); only the batches
come from :class:`concept.data.annbatch.AnnbatchBatches`. ``OUT`` gets Lightning's ``metrics.csv`` and the weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from concept import scConcept
from concept._annbatch_fit import fit_annbatch


def main() -> None:
    """Load the model, stream the stores, train, save the weights."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("model_name")
    ap.add_argument("out")
    ap.add_argument("--stores", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--gene-id-column", default="ensembl_id")
    ap.add_argument("--species", default="hsapiens")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    concept = scConcept(cache_dir=args.cache_dir)
    concept.load_config_and_model(model_name=args.model_name)
    fit_annbatch(
        concept,
        args.stores,
        args.out,
        steps=args.steps,
        batch_size=args.batch_size,
        species=args.species,
        gene_id_column=args.gene_id_column,
        workers=args.workers,
    )
    torch.save(concept.model.state_dict(), Path(args.out) / "model_state.pt")


if __name__ == "__main__":
    main()
