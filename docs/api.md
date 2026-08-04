# API Overview

SABLE 0.2.0 is the default release. The package downloads Zenodo record `21759053`
(DOI `10.5281/zenodo.21759053`) unless another version or record is supplied.
DockQ 2.1.3 is a required core dependency and is installed with the package.

## `sable.SableDataset`

`SableDataset` is the main map-style interface for metadata rows and structures. It
accepts either a release tree such as `~/data/sable/sable_v0.2.0/` or a cache root
such as `~/data/sable/`. When `download=True`, it downloads and extracts the
requested release before loading metadata.

```python
from sable import SableDataset

ds = SableDataset(
    root="~/data/sable",
    split="train",
    synthetic=False,
    non_redundant=True,
    version="0.2.0",
    download=True,
)

ab = ds[0]
```

Constructor arguments:

| Argument | Default | Description |
|---|---:|---|
| `root` | required | Release tree or cache root. |
| `split` | `None` | Optional `"train"` or `"test"` filter. |
| `experimental` | `True` | Include experimental entries. |
| `synthetic` | `True` | Include synthetic entries. |
| `non_redundant` | `False` | Keep only non-redundant rows. |
| `has_antigen_only` | `False` | Keep only entries with antigen annotations. |
| `has_aa_antigen_only` | `False` | Keep only entries with protein or peptide antigens. |
| `version` | `"0.2.0"` | Release version. |
| `download` | `False` | Download and extract the release if needed. |
| `overwrite` | `False` | Replace an existing complete release. |
| `include_structures` | `True` | Download structure archives when downloading. |
| `record_id` | `"21759053"` | Zenodo record ID. |
| `zenodo_upload` | `None` | Local flat Zenodo upload to extract from. |
| `transform` | `None` | Callable applied to each `Antibody`. |
| `prefer_parquet` | `True` | Prefer `metadata.parquet` over CSV when available. |
| `validate` | `True` | Validate required metadata columns on load. |

Methods and properties:

| API | Description |
|---|---|
| `len(ds)` | Number of rows after filtering. |
| `ds[i]` | Return an `Antibody` or transformed sample. |
| `ds.entry_ids` | Entry IDs in dataset order. |
| `ds.get_by_entry_id(entry_id)` | Return the first matching sample. |
| `ds.iter_antibodies()` | Yield raw `Antibody` objects even when a transform is set. |
| `ds.to_dataframe()` | Return a copy of the filtered metadata table. |
| `SableDataset.collate_fn(batch)` | Convenience wrapper around `collate_antibodies`. |

## Splits and filters

The metadata `split` column contains `train` and `test`. Use the frozen split first,
then layer boolean filters on top:

```python
SableDataset(root="~/data/sable", split="train")
SableDataset(root="~/data/sable", split="test")
SableDataset(root="~/data/sable", split="train", synthetic=False)
SableDataset(root="~/data/sable", split="train", experimental=False)
SableDataset(root="~/data/sable", split="train", synthetic=False, non_redundant=True)
SableDataset(root="~/data/sable", has_antigen_only=True)
SableDataset(root="~/data/sable", has_aa_antigen_only=True)
```

`synthetic=False` means only experimental entries. `experimental=False` means only
synthetic entries. Setting both to `False` intentionally yields an empty dataset.

## `sable.Antibody`

`Antibody` represents one normalized metadata row plus a release-root path. Metadata
properties do not load the structure. Residue and coordinate methods load it lazily.

### Identity and classification

| Property | Description |
|---|---|
| `entry_id` | Stable SABLE entry ID. |
| `pdb_id` | Lowercase source PDB ID when available. |
| `split` | `train` or `test`. |
| `is_synthetic` | Whether the entry is AlphaFold3-modelled. |
| `is_non_redundant` | Whether the row is a non-redundant representative. |
| `redundancy_cluster` | Experimental redundancy-cluster identifier. |
| `release_date` | Parsed PDB release date when present. |
| `method` | Experimental or modelling method. |
| `resolution` | Experimental resolution in Angstrom, when available. |
| `antibody_type` | SABLE antibody type (`fv`, `nb`, or `light_only`). |
| `is_scfv` | Whether the antibody is annotated as scFv. |
| `is_engineered` | Whether the antibody is engineered, when available. |

### Antigen metadata and sequence

| Property/method | Description |
|---|---|
| `has_antigen` | Whether antigen metadata is present. |
| `antigen_chain_ids` | Per-chain identifiers in metadata order. |
| `antigen_types` | Positionally aligned antigen type values. |
| `antigen_names` | Positionally aligned display names. |
| `antigen_species` | Positionally aligned species values. |
| `antigen_uniprot` | UniProt metadata, when available. |
| `antigen_het_names` | Positionally aligned HET/CCD annotations. |
| `antigen_sequence` | Released pipe-delimited metadata value. |
| `antigen_sequences` | Per-chain sequence values split from `antigen_sequence`. |
| `antigen_sequence_from_residues()` | Reconstruct the pipe-delimited value from selected structure residues. |
| `antigen_sequences_from_residues()` | Reconstruct each chain from selected residues. |
| `has_aa_antigen` | Whether any antigen type is protein or peptide. |

`antigen_sequence` is the canonical released value. Multiple chains are separated by
`|` in `antigen_chain_id` order. Protein, peptide, and nucleic-acid entities use
one-letter sequences. Haptens and carbohydrates use ordered CCD codes separated by
`-`. Missing polymer residues reconstructed from PDB `REMARK 465` are lowercase.
The residue-derived methods are retained for validation and structure-processing tasks.

### AlphaFold3 confidence metadata

| Property | Description |
|---|---|
| `ptm` | Complete-model AF3 pTM, when available. |
| `iptm` | Complete-model AF3 ipTM, when available. |
| `antigen_ptm` | Antigen-focused pTM for synthetic entries. |
| `antigen_iptm` | Antigen-focused ipTM used to retain synthetic entries (`>= 0.8`). |
| `antigen_min_pae` | Minimum antigen-focused PAE for synthetic entries. |

The three `antigen_*` confidence values are populated only for synthetic entries and
are missing for experimental entries.

### Sequences, regions, and similarity

| API | Description |
|---|---|
| `heavy_sequence`, `light_sequence` | Variable-domain metadata sequences. |
| `h_cdr1_sequence`, ..., `l_cdr3_sequence` | IMGT CDR sequences. |
| `cdrs_sequences` | Six CDRs in H1, H2, H3, L1, L2, L3 order. |
| `region_sequence(chain, region)` | Sequence for `H`/`L` and `FR1`, `CDR1`, ..., `FR4`. |
| `region_indices(chain, region)` | Zero-based half-open `(start, end)` interval. |
| `cdr_distance(other, chain, cdr)` | Exact LCS-derived SABLE CDR distance. |
| `h_cdr3_distance(other)` | Exact HCDR3 distance used to build the release split. |
| `variable_region_seq_identity(other)` | Exact score/shorter-length SABLE identity. |

The CDR distance is
`max(len(a), len(b)) - PairwiseAligner.score(a, b)` using global alignment with
match `1`, mismatch `0`, and gap `0`. Empty sequences return infinity, matching the
split-generation implementation.

Nearest-neighbour metadata is exposed with the corrected names
`closest_train_by_h_cdr3_distance`, `closest_train_h_cdr3_distance`,
`closest_synthetic_by_h_cdr3_distance`, and
`closest_synthetic_h_cdr3_distance`. Legacy `*_cdr3_edit_distance` input columns are
migrated when metadata is loaded.

### Structure, residues, and coordinates

| API | Description |
|---|---|
| `structure_path` | Resolved processed PDB/mmCIF path. |
| `load_structure(reload=False)` | Load and cache the first Biopython model. |
| `chain_ids(include_antigen=True)` | Heavy, light, and optional antigen chain IDs. |
| `heavy_residues`, `light_residues` | Variable-domain amino-acid residues; shared-chain scFv domains are separated using metadata sequences. |
| `region_residues(chain, region)` | Residue slice for a framework/CDR region. |
| `antigen_residues` | Selected residue groups in antigen metadata order. |
| `antigen_aa_residues` | Protein/peptide antigen residue groups. |
| `interface_residues(threshold=5.0)` | Antibody and antigen residues within the atom-distance threshold. |

Heavy/light arrays and polymer-antigen arrays are indexed by their complete released
metadata sequences. A global Needleman-Wunsch mapping (match `2`, mismatch `-1`, gap
`-2`, deterministic diagonal/up/left tie-breaking) maps structure residues to metadata
positions. Missing or unmapped atoms are zero-filled and marked `False` in the mask.
This keeps coordinates aligned with lowercase missing positions in the metadata.

| API | Return |
|---|---|
| `heavy_ca_coords()` | `[H_sequence, 3]` coordinates and `[H_sequence]` mask. |
| `light_ca_coords()` | `[L_sequence, 3]` coordinates and `[L_sequence]` mask. |
| `heavy_atom_coords(atom_names=...)` | `[H_sequence, atom, 3]` coordinates and mask. |
| `light_atom_coords(atom_names=...)` | `[L_sequence, atom, 3]` coordinates and mask. |
| `antigen_ca_coords(aa_only=False)` | Per-chain representative coordinates and masks. Protein/peptide chains use metadata-indexed CA atoms; nucleic acids use metadata-indexed centroids; non-polymers use one centroid per CCD residue. |
| `antigen_atom_coords(atom_names=..., aa_only=False)` | With `aa_only=True`, metadata-indexed protein/peptide atoms; otherwise all selected antigen atoms, including non-polymers. |

## Similarity functions

The same metric implementations are available without constructing `Antibody` objects:

```python
from sable import (
    cdr_distance,
    h_cdr3_distance,
    make_sable_cdr_aligner,
    sequence_identity,
    variable_region_sequence_identity,
)
```

## PyTorch transforms and collation

`TorchSableDataset` is a PyTorch `Dataset` subclass with the same filtering behavior as
`SableDataset`. `AntibodyDataset` remains a compatibility alias.

```python
from sable import TorchSableDataset
from sable.transforms import ToCACoords

train = TorchSableDataset(
    root="~/data/sable",
    split="train",
    transform=ToCACoords(include_antigen=True),
)
```

Transforms:

| Transform | Output |
|---|---|
| `AsMetadataDict()` | Complete normalized metadata row. |
| `ToCACoords(...)` | Metadata-indexed H/L and representative antigen coordinates. |
| `ToBackboneAtoms(...)` | Metadata-indexed H/L atoms and optional antigen atoms. |
| `SelectColumns(columns)` | Selected metadata values. |
| `Compose(transforms)` | Sequential composition. |

Coordinate samples include `sequence_H`, `sequence_L`, `antigen_sequence`, `ptm`,
`iptm`, `antigen_ptm`, `antigen_iptm`, `antigen_min_pae`, and full `metadata`.
When antigen coordinates are requested, they also include `ag_sequences` (released
metadata), `ag_sequences_from_residues` (validation reconstruction), `ag_types`, and
`ag_chain_ids`.

`collate_antibodies` pads H and L separately. Antigen chains belonging to one entry are
concatenated and then padded across the batch.

## Benchmark evaluation

`sable.evaluation` reproduces the SABLE Figure 5 conventions.

| API | Description |
|---|---|
| `rmsd(reference, prediction, ...)` | Paired-coordinate RMSD without superposition. |
| `kabsch_align(reference, prediction, ...)` | Figure-5 Kabsch alignment of prediction onto reference. |
| `aligned_rmsd(reference, prediction, ...)` | RMSD after Kabsch alignment. |
| `antibody_chain_aligned_rmsd(reference, prediction, chain)` | Metadata-indexed, globally sequence-mapped CA RMSD. |
| `cdr_rmsd_after_framework_alignment(reference, prediction, chain, cdr)` | CDR CA RMSD after fitting FR1-FR4. |
| `antibody_cdr_rmsds(reference, prediction)` | All six framework-aligned CDR RMSDs. |
| `dockq(reference, prediction, ...)` | Official DockQ-v2 score using Figure-5 residue pairing and merged receptor/ligand chains. |
| `evaluate_antibody_prediction(...)` | Chain RMSD, CDR RMSD, sequence recovery, and DockQ when `include_dockq=True`. |

The DockQ workflow globally pairs coordinate-bearing native/model residues using
match `2`, mismatch `-1`, gap-open `-2`, and gap-extension `-0.5`; writes matched
temporary chains; merges H/L as the receptor and protein/peptide antigen chains as the
ligand; and calls `DockQ.DockQ.run_on_all_native_interfaces`. DockQ 2.1.3 is a
required dependency and is installed automatically with SABLE.

The returned keys include `dockq`, `dockq_irmsd`, `dockq_lrmsd`, `dockq_fnat`,
`dockq_interfaces_json`, and residue-pairing diagnostics. The old coordinate-only
approximation remains available explicitly as `approximate_dockq_from_coordinates` and
is not the SABLE benchmark score.

## Release validation

Run the ordinary release checks:

```bash
sable-validate ~/data/sable/sable_v0.2.0
```

Audit every metadata row by reconstructing `antigen_sequence` from the processed
structure:

```bash
sable-validate ~/data/sable/sable_v0.2.0 --check-antigen-sequences
```

The equivalent Python API is `sable.validate_antigen_sequences(root)`. The integration
test in `tests/test_release_antigen_sequences.py` runs when
`SABLE_TEST_RELEASE_ROOT` points to a complete extracted release.

## Dataset statistics

```python
from sable.statistics import dataset_statistics

report = dataset_statistics("~/data/sable/sable_v0.2.0", check_structures=True)
```

The report includes split composition, antigen types, antibody types, structural-quality
summaries, whole-model and antigen-focused AF3 confidence summaries, antigen-sequence
coverage, missing-residue summaries, and optional structure-path checks.
