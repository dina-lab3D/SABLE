# Installation

## Basic Installation

```bash
pip install sable-antibody
```

The core installation includes PyTorch support and Parquet metadata loading:

- `torch` powers `TorchSableDataset`, coordinate transforms, and collation.
- `pyarrow` lets pandas read `metadata.parquet`.

## Development Environment

```bash
git clone https://github.com/dina-lab3D/SABLE.git
cd SABLE
pip install -e ".[dev]"
pytest
```

The package is configured through `pyproject.toml`. Development extras include test, lint, type-check, and package-build tools.

## Data Cache

Use a cache directory outside the repository for full SABLE releases:

```python
from sable import SableDataset

ds = SableDataset(
    root="~/data/sable",
    version="0.1.0",
    download=True,
    record_id="20809003",
)
```

The first run downloads the flat Zenodo files, validates them, and extracts a `sable_v0.1.0/` release tree under the cache root. Later runs reuse the `.complete` release unless `overwrite=True`.

## Installed Commands

| Command | Purpose |
|---|---|
| `sable-download` | Download and extract a Zenodo release. |
| `sable-extract-release` | Extract an already downloaded flat Zenodo upload. |
| `sable-validate` | Validate metadata, manifest, and optional structure paths. |
| `sable-summary` | Print dataset composition and metadata statistics. |
