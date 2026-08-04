# Metadata Schema (SABLE v0.2.0)

The authoritative schema is distributed with the release as
`metadata/metadata_schema.json`; human-readable descriptions are in
`metadata/column_descriptions.md`. The Python loader normalizes CSV and Parquet values
to the same nullable pandas dtypes.

## Core columns

| Column | Meaning |
|---|---|
| `entry_id` | Stable SABLE entry identifier. |
| `split` | Frozen release split: `train` or `test`. |
| `synthetic` | Predicted AlphaFold3 entry rather than experimental structure. |
| `non_redundant` | Selected representative of an experimental redundancy cluster. |
| `redundancy_cluster` | Experimental antibody redundancy-cluster identifier. |
| `pdb_id` | Source PDB identifier for experimental entries. |
| `structure_path` | Relative processed-structure path. |
| `H_sequence`, `L_sequence` | Heavy/light variable-domain sequences; missing residues are lowercase. |
| `H_*_indices`, `L_*_indices` | Zero-based half-open IMGT FR/CDR intervals. |
| `H_*_sequence`, `L_*_sequence` | IMGT FR/CDR sequences. |

## Antigen columns

| Column | Meaning |
|---|---|
| `has_antigen` | Boolean antigen-present flag. |
| `antigen_chain_id` | `\|`-separated chain IDs in release order. |
| `antigen_type` | Positionally aligned protein, peptide, hapten, carbohydrate, nucleic-acid, or other labels. |
| `antigen_name` | Positionally aligned display names. |
| `antigen_species` | Positionally aligned species labels. |
| `antigen_uniprot` | UniProt metadata, when available. |
| `antigen_het_name` | Positionally aligned HET/CCD annotations. It filters residues present in the structure and is not a sequence fallback. |
| `antigen_sequence` | Positionally aligned per-chain sequence/CCD representation separated by `\|`. |

Protein, peptide, and nucleic-acid antigen chains use one-letter sequences. Haptens and
carbohydrates use ordered CCD codes separated by `-`. PDB `REMARK 465` missing polymer
residues are included in lowercase. `antigen_sequence` must have one non-empty component
per `antigen_chain_id` for antigen-bearing rows and must be empty when
`has_antigen=False`.

## AlphaFold3 confidence columns

| Column | Meaning |
|---|---|
| `ptm` | Complete-model pTM for synthetic entries. |
| `iptm` | Complete-model ipTM for synthetic entries. |
| `antigen_ptm` | Antigen-focused pTM. |
| `antigen_iptm` | Antigen-focused ipTM used for synthetic-data selection. |
| `antigen_min_pae` | Minimum antigen-focused predicted aligned error. |
| `ranking_score` | AlphaFold3 ranking score, when available. |
| `fraction_disordered` | Model disorder summary, when available. |

`antigen_ptm`, `antigen_iptm`, and `antigen_min_pae` are populated for every synthetic
entry and missing for experimental entries. pTM/ipTM values must lie in `[0, 1]`, PAE
must be non-negative, and retained synthetic entries satisfy `antigen_iptm >= 0.8`.

## Leakage and nearest-neighbour columns

The corrected v0.2 names are:

- `closest_train_by_h_cdr3_distance`
- `closest_train_h_cdr3_distance`
- `closest_synthetic_by_h_cdr3_distance`
- `closest_synthetic_h_cdr3_distance`

The metric is the LCS-derived SABLE CDR distance, not Levenshtein edit distance. It is
computed as `max(len(a), len(b)) - alignment_score` with global match `1`, mismatch `0`,
and gap `0`.

For compatibility, `normalize_metadata()` migrates the old input aliases
`*_by_cdr3_edit_distance` and `*_cdr3_edit_distance`. Conflicting old and new values
raise an error; the normalized dataframe contains only the corrected names.

Other leakage columns retain antigen BLAST statistics and variable-domain sequence
identity against experimental and synthetic reference collections.

## Runtime normalization and validation

`normalize_metadata()`:

- migrates legacy HCDR3 column names;
- converts configured booleans to pandas nullable boolean dtype;
- converts counts to nullable integers;
- converts structural, AF3, BLAST, identity, and distance columns to nullable floats;
- normalizes split and identifier strings.

`validate_metadata()` checks required v0.2 columns, unique entry IDs, split values,
positionally aligned antigen sequences, synthetic-only antigen confidence values and
thresholds, and FR/CDR columns.
