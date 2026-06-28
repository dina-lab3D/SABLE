# SABLE - Structural Antibody Benchmark for deep-Learning Evaluation

SABLE is a versioned antibody-structure benchmark for machine-learning evaluation. The data release is hosted on Zenodo as flat files, while this repository provides the Python package that downloads, verifies, extracts, and loads the dataset for analysis and PyTorch training.

The large PDB archives are not stored in the GitHub. Install the code with `pip`, then the package will download the fixed SABLE release into a local cache.

<p align="center"><img src="https://github.cs.huji.ac.il/dina-lab/SABLE/blob/master/sable.png" width="900" /></p>

## Installation

```bash
pip install sable-antibody
```

For PyTorch utilities:

```bash
pip install "sable-antibody[torch]"
```

For efficient Parquet metadata loading:

```bash
pip install "sable-antibody[parquet]"
```

For development:

```bash
git clone https://github.com/REPLACE-WITH-ORG/sable.git
cd sable
pip install -e ".[dev,torch]"
```

## Data release layout

The Zenodo record contains flat files such as:

```text
sable_v1.0.0_README.md
sable_v1.0.0_metadata.csv
sable_v1.0.0_metadata.parquet
sable_v1.0.0_metadata_schema.json
sable_v1.0.0_column_descriptions.md
sable_v1.0.0_splits.zip
sable_v1.0.0_sequences.zip
sable_v1.0.0_structures_pdb_000.tar.gz
sable_v1.0.0_manifest.json
sable_v1.0.0_checksums.sha256
sable_v1.0.0_LICENSE-DATA.txt
sable_v1.0.0_VALIDATION_REPORT.md
```

The package extracts those files into a local release tree:

```text
sable_v1.0.0/
  metadata/
    metadata.csv
    metadata.parquet
    metadata_schema.json
    column_descriptions.md
  splits/default/
    train.txt
    test.txt
    train_experimental.txt
    train_synthetic.txt
    train_experimental_non_redundant.txt
    train_experimental_redundant_only.txt
    train_experimental_redundant.json
  sequences/
    heavy.fasta
    light.fasta
    paired_variable_domains.fasta
  structures/pdb/
    <entry_id>.pdb
  manifest.json
  checksums.sha256
  README.md
  LICENSE-DATA.txt
```

## Quickstart

```python
from sable import SableDataset

train = SableDataset(
    root="~/data/sable",
    split="train",
    version="1.0.0",
    download=True,
    record_id="REPLACE_WITH_ZENODO_RECORD_ID",
)

ab = train[0]
print(ab.entry_id)
print(ab.heavy_sequence)
print(ab.region_sequence("H", "CDR3"))
print(ab.structure_path)
```

## PyTorch example

```python
from torch.utils.data import DataLoader
from sable.torch import AntibodyDataset
from sable.transforms import ToCACoords
from sable.collate import collate_antibodies

train = AntibodyDataset(
    root="~/data/sable",
    split="train",
    subset="experimental_non_redundant",
    transform=ToCACoords(include_antigen=False),
)

loader = DataLoader(
    train,
    batch_size=8,
    shuffle=True,
    num_workers=4,
    collate_fn=collate_antibodies,
)

batch = next(iter(loader))
print(batch["coords"].shape)
print(batch["residue_mask"].shape)
```

## Train subsets

SABLE v1.0.0 uses train/test splits and separates training data into experimental and synthetic entries. Experimental training entries also have redundant and non-redundant variants.

```python
SableDataset(root="~/data/sable", split="train")
SableDataset(root="~/data/sable", subset="experimental")
SableDataset(root="~/data/sable", subset="synthetic")
SableDataset(root="~/data/sable", subset="experimental_non_redundant")
SableDataset(root="~/data/sable", subset="experimental_redundant_only")
```

## Command-line tools

Download from Zenodo and create the release tree:

```bash
sable-download \
  --root ~/data/sable \
  --version 1.0.0 \
  --record-id REPLACE_WITH_ZENODO_RECORD_ID
```

Extract from an already downloaded flat Zenodo folder:

```bash
sable-extract-release \
  --zenodo-upload /path/to/zenodo_upload \
  --out ~/data/sable \
  --version 1.0.0
```

Validate a release tree:

```bash
sable-validate ~/data/sable/sable_v1.0.0
```

## Preparing a Zenodo release

The repository includes release-building scripts under `scripts/`:

```bash
python scripts/build_sable_zenodo_upload.py \
  --metadata /path/to/sable_metadata.csv \
  --structures-dir /path/to/processed_pdb_files \
  --out /path/to/zenodo_upload \
  --version 1.0.0 \
  --make-zip
```

Then test extraction from the flat files:

```bash
python scripts/extract_sable_release_tree.py \
  --zenodo-upload /path/to/zenodo_upload \
  --out /tmp/sable_test \
  --version 1.0.0
```

## Citation

If you use SABLE, cite the SABLE dataset DOI, the SABLE paper, and the source PDB/SAbDab resources.

## License

The Python package is released under the MIT license. The dataset itself should be released under the data license specified in the Zenodo record and `LICENSE-DATA.txt`.
