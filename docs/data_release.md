# Data release format

SABLE is published on Zenodo as a flat set of versioned files. The Python package downloads those files, validates checksums, and extracts them into a local release tree.

## Flat Zenodo upload

The Zenodo record should contain the files:

- `sable_v0.1.0_metadata.csv`
- `sable_v0.1.0_metadata.parquet`
- `sable_v0.1.0_metadata_schema.json`
- `sable_v0.1.0_column_descriptions.md`
- `sable_v0.1.0_splits.zip`
- `sable_v0.1.0_sequences.zip`
- `sable_v0.1.0_structures_pdb_000.tar.gz`, etc.
- `sable_v0.1.0_manifest.json`
- `sable_v0.1.0_checksums.sha256`
- `sable_v0.1.0_README.md`
- `sable_v0.1.0_LICENSE-DATA.txt`

## Local release tree

After extraction, the local tree contains metadata, splits, sequences, structures, checksums, and a `.complete` marker.

## CSV and Parquet

`metadata.csv` is the canonical human-readable metadata table. `metadata.parquet` contains the same rows and columns and is included for faster typed loading.
