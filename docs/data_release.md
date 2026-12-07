# Data Release Format

[SABLE v1.0.0](https://doi.org/10.5281/zenodo.24538863) is published on Zenodo as a flat set of versioned files. It contains 20,076 entries, including 16,515 experimental training entries, 3,241 synthetic training entries, and 320 held-out test entries. The 5,153 nonredundant experimental training representatives are included in the experimental training count. The Python package downloads those files, validates checksums, and extracts them into a local release tree.

## Flat Zenodo Upload

The Zenodo record should contain:

- `sable_v1.0.0_metadata.csv`
- `sable_v1.0.0_metadata.parquet`
- `sable_v1.0.0_metadata_schema.json`
- `sable_v1.0.0_column_descriptions.md`
- `sable_v1.0.0_splits.zip`
- `sable_v1.0.0_sequences.zip`
- `sable_v1.0.0_structures_pdb_000.tar.gz`, etc.
- `sable_v1.0.0_manifest.json`
- `sable_v1.0.0_checksums.sha256`
- `sable_v1.0.0_README.md`
- `sable_v1.0.0_LICENSE-DATA.txt`
- `OUTPUT_TERMS_OF_USE.md`
- `Legally Binding Terms of Use.txt`
- `sable_v1.0.0_VALIDATION_REPORT.md`


## Local Release Tree

After extraction, the local tree contains metadata, splits, sequences, structures, checksums, and a `.complete` marker:

```text
sable_v1.0.0/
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
  README.md
  LICENSE-DATA.txt
  OUTPUT_TERMS_OF_USE.md
  Legally Binding Terms of Use.txt
  VALIDATION_REPORT.md
  .complete
```

## CSV And Parquet

`metadata.csv` is the canonical human-readable metadata table. `metadata.parquet` contains the same rows and columns and is used preferentially for faster typed loading.
