# Migrating from SABLE 0.1.0 to 0.2.0

SABLE 0.2.0 is published under DOI `10.5281/zenodo.21759053` (Zenodo record
`21759053`). It supersedes 0.1.0 as the package default.

## Metadata changes

New columns:

- `antigen_sequence`
- `antigen_ptm`
- `antigen_iptm`
- `antigen_min_pae`

Renamed columns:

- `closest_train_by_cdr3_edit_distance` -> `closest_train_by_h_cdr3_distance`
- `closest_train_cdr3_edit_distance` -> `closest_train_h_cdr3_distance`
- `closest_synthetic_by_cdr3_edit_distance` -> `closest_synthetic_by_h_cdr3_distance`
- `closest_synthetic_cdr3_edit_distance` -> `closest_synthetic_h_cdr3_distance`

The numerical HCDR3 values did not change. The new names correct the definition: the
metric is `max(lengths) - LCS length`, implemented with global match `1`, mismatch `0`,
and gap `0`; it is not Levenshtein distance.

`normalize_metadata()` migrates old input names, but new outputs and documentation use
only the v0.2 names.

## Antigen sequence API

`Antibody.antigen_sequence` and `Antibody.antigen_sequences` now read the released
metadata directly. Code that needs to reconstruct sequences from PDB residues should use
`antigen_sequence_from_residues()` or `antigen_sequences_from_residues()`.

## Coordinates and transforms

Heavy/light and polymer-antigen coordinate arrays are now indexed by released metadata
sequences. Missing positions are retained with false masks. Transform outputs now include
both metadata antigen sequences and residue-derived validation sequences, plus the three
antigen-focused AF3 confidence fields.

## Evaluation

The historically named distance functions were removed to avoid implying a
Levenshtein calculation. Use `cdr_distance()` for any CDR or `h_cdr3_distance()`
for HCDR3-specific comparisons.

Antibody-chain and CDR RMSD use the metadata-indexed, sequence-mapped, Kabsch-aligned
Figure 5 procedure. `dockq()` now invokes official DockQ-v2 after the same residue
pairing and merged receptor/ligand preparation used for Figure 5. The previous
coordinate-only calculation is available only as
`approximate_dockq_from_coordinates()`. DockQ 2.1.3 is now a required core
dependency rather than an optional extra.
