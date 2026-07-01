# Data Release Format

SABLE is published on Zenodo as a flat set of versioned files. The Python package downloads those files, validates checksums, and extracts them into a local release tree.

## Flat Zenodo Upload

The Zenodo record should contain:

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
- `sable_v0.1.0_VALIDATION_REPORT.md`

`metadata.parquet` is required by the downloader because Parquet support is now part of the core package.

## Local Release Tree

After extraction, the local tree contains metadata, splits, sequences, structures, checksums, and a `.complete` marker:

```text
sable_v0.1.0/
  metadata/
    metadata.csv
    metadata.parquet
    metadata_schema.json
    column_descriptions.md
  splits/
  sequences/
  structures/pdb/
  manifest.json
  checksums.sha256
  .complete
```

## CSV And Parquet

`metadata.csv` is the canonical human-readable metadata table. `metadata.parquet` contains the same rows and columns and is used preferentially for faster typed loading.
