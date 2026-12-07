# Installation

## Basic Installation

```bash
git clone https://github.com/dina-lab3D/SABLE.git
cd SABLE
pip install -e ".[dev]"
pytest
```

The package is configured through `pyproject.toml`. Development extras include test, lint, type-check, and package-build tools.

## Data Cache

Use a cache directory for full SABLE releases:

```python
from sable import SableDataset

ds = SableDataset(
    root="data",
    version="1.0.0",
    download=True,
    record_id="24538863",
)
```

The first run downloads the flat Zenodo files, validates them, and extracts a `sable_v1.0.0/` release tree under the cache root. Later runs reuse the `.complete` release unless `overwrite=True`.

## Installed Commands

| Command | Purpose |
|---|---|
| `sable-download` | Download and extract a Zenodo release. |
| `sable-extract-release` | Extract an already downloaded flat Zenodo upload. |
| `sable-validate` | Validate metadata, manifest, and optional structure paths. |
| `sable-summary` | Print dataset composition and metadata statistics. |
