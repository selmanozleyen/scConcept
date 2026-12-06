# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Added

- Basic tool, preprocessing and plotting functions
- `scConcept.save_pretrained` and `scConcept.from_pretrained`: save a model with its vocabularies, gene names and
  decoder in the Hugging Face Hub layout (`config.json` plus safetensors weights), and load it back from a folder or a
  Hub repo, with `subfolder=` for a repo holding several models. Adds the `modelbinder` dependency.
