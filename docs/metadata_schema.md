# Metadata Schema

The complete schema is distributed in each SABLE release as `metadata/metadata_schema.json` and documented as `metadata/column_descriptions.md`. The Python package normalizes common scalar types after loading CSV or Parquet metadata.

Core columns expected by the package:

| Column | Meaning |
|---|---|
| `entry_id` | Stable SABLE entry identifier. |
| `split` | Release split: `train` or `test`. |
| `synthetic` | Whether the entry is synthetic/predicted rather than experimental. |
| `non_redundant` | Whether an experimental training entry is the non-redundant representative. |
| `redundancy_cluster` | Redundancy cluster identifier. |
| `pdb_id` | Source PDB identifier for experimental entries. |
| `structure_path` | Relative path to the processed structure file. |
| `H_sequence`, `L_sequence` | Heavy/light variable-domain sequences. |
| `H_*_indices`, `L_*_indices` | Region index tuples for FR/CDR regions. |
| `H_*_sequence`, `L_*_sequence` | Region sequences for FR/CDR regions. |

Antigen columns used by the API:

| Column | Meaning                                                                                              |
|---|------------------------------------------------------------------------------------------------------|
| `has_antigen` | Boolean antigen-present flag.                                                                        |
| `antigen_chain_id` | `\|`-separated antigen chain IDs.                                                                    |
| `antigen_type` | `\|`-separated antigen types such as protein, peptide, hapten, carbohydrate, nucleic-acid, or other. |
| `antigen_name` | Human-readable antigen names.                                                                        |
| `antigen_species` | Antigen species labels.                                                                              |
| `antigen_uniprot` | UniProt metadata when available.                                                                     |
| `antigen_het_name` | HET residue names used for non-amino-acid antigens.                                                  |

`normalize_metadata()` converts configured boolean columns to pandas nullable booleans, configured integer columns to nullable integers, and configured float columns to numeric floats. `load_metadata()` prefers `metadata.parquet` when it exists and falls back to `metadata.csv`.
