# Metadata schema

The complete schema is distributed in each SABLE release as `metadata/metadata_schema.json` and documented as `metadata/column_descriptions.md`.

Core columns expected by the package:

| Column | Meaning |
|---|---|
| `entry_id` | Stable SABLE entry identifier. |
| `split` | `train` or `test`. |
| `synthetic` | Whether the entry is synthetic/predicted rather than experimental. |
| `non_redundant` | Whether an experimental training entry is the non-redundant representative. |
| `redundancy_cluster` | Redundancy cluster identifier. |
| `pdb_id` | Source PDB identifier for experimental entries. |
| `structure_path` | Relative path to the processed structure file. |
| `H_sequence`, `L_sequence` | Heavy/light variable-domain sequences. |
| `H_*_indices`, `L_*_indices` | Region index tuples for FR/CDR regions. |
| `H_*_sequence`, `L_*_sequence` | Region sequences for FR/CDR regions. |

