# Installation

## Basic installation

```bash
pip install sable-antibody
```

## Optional dependencies

PyTorch support:

```bash
pip install "sable-antibody[torch]"
```

Parquet metadata support:

```bash
pip install "sable-antibody[parquet]"
```

Development environment:

```bash
git clone https://github.com/REPLACE-WITH-ORG/sable.git
cd sable
pip install -e ".[dev,torch]"
pytest
```
