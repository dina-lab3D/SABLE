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
git clone https://github.com/dina-lab3D/SABLE.git
cd sable
pip install -e ".[dev,torch]"
pytest
```
