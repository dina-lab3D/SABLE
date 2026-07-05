# API Overview

## `sable.SableDataset`

`SableDataset` is the main map-style interface for metadata rows and structures. It accepts either a release tree such as `~/data/sable/sable_v0.1.0/` or a cache root such as `~/data/sable/`. When `download=True`, it downloads and extracts the requested release before loading metadata.

```python
from sable import SableDataset

ds = SableDataset(
    root="~/data/sable",
    split="train",
    synthetic=False,
    non_redundant=True,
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
| `version` | `"0.1.0"` | Release version. |
| `download` | `False` | Download and extract the release if needed. |
| `overwrite` | `False` | Replace an existing complete release. |
| `include_structures` | `True` | Download structure archives when downloading. |
| `record_id` | SABLE record | Zenodo record ID. |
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
| `ds.iter_antibodies()` | Yield raw `Antibody` objects even when `transform` is set. |
| `ds.to_dataframe()` | Return a copy of the filtered metadata table. |
| `SableDataset.collate_fn(batch)` | Convenience wrapper around `collate_antibodies`. |

## Splits And Filters

The metadata `split` column contains `train` and `test`. Use `split="train"` or `split="test"` for the release split first, then layer boolean filters on top:

```python
SableDataset(root="~/data/sable", split="train")
SableDataset(root="~/data/sable", split="test")
SableDataset(root="~/data/sable", split="train", synthetic=False)
SableDataset(root="~/data/sable", split="train", experimental=False)
SableDataset(root="~/data/sable", split="train", synthetic=False, non_redundant=True)
SableDataset(root="~/data/sable", has_antigen_only=True)
SableDataset(root="~/data/sable", has_aa_antigen_only=True)
```

`synthetic=False` means "only experimental". `experimental=False` means "only synthetic". Setting both to `False` intentionally yields an empty dataset.

## `sable.Antibody`

`Antibody` represents one SABLE metadata row plus a release-root path. Metadata fields are exposed through typed convenience properties, and structure data is loaded lazily only when structure or coordinate methods are used.

Identity and classification:

| Property | Description                                                |
|---|------------------------------------------------------------|
| `entry_id` | Stable SABLE entry ID.                                     |
| `pdb_id` | Lowercase source PDB ID when available.                    |
| `split` | Metadata split.                                            |
| `is_synthetic` | Whether the entry is synthetic.                            |
| `is_non_redundant` | Whether the row is a non-redundant representative.         |
| `redundancy_cluster` | Cluster identifier.                                        |
| `release_date` | Parsed PDB release date when present.                      |
| `method` | Experimental or modeling method.                           |
| `resolution` | Structure resolution (Angstrom), when available.           |
| `antibody_type` | SABLE antibody type label (fv, nb, light_only).            |
| `is_scfv` | Whether the antibody is annotated as scFv, when available. |
| `is_engineered` | Whether the antibody is engineered, when available.                      |

Antigen metadata:

| Property | Description                                                                   |
|---|-------------------------------------------------------------------------------|
| `has_antigen` | Whether antigen metadata is present.                                          |
| `antigen_chain_ids` | Antigen chain IDs split from metadata.                                        |
| `antigen_types` | Antigen type labels such as protein, peptide, hapten, carbohydrate, or other. |
| `antigen_names` | Antigen display names, when available.                                        |
| `antigen_species` | Antigen species labels, when available.                                       |
| `antigen_uniprot` | UniProt accession metadata, when available.                                                 |
| `antigen_het_names` | HET residue names used for non-protein antigens.                              |
| `antigen_sequences` | One-letter polymer antigen sequences or `-`-separated CCD codes for Hapten/carbohydrate antigens. |
| `has_aa_antigen` | Whether any antigen type is protein or peptide.                               |

Sequences and CDRs:

| API | Description |
|---|---|
| `heavy_sequence`, `light_sequence` | Variable-domain sequences. |
| `h_cdr1_sequence`, `h_cdr2_sequence`, `h_cdr3_sequence` | Heavy-chain CDR sequences. |
| `l_cdr1_sequence`, `l_cdr2_sequence`, `l_cdr3_sequence` | Light-chain CDR sequences. |
| `cdrs_sequences` | Six CDR sequences in H1, H2, H3, L1, L2, L3 order. |
| `region_sequence(chain, region)` | Sequence for `H`/`L` and `FR1`, `CDR1`, ..., `FR4`. |
| `region_indices(chain, region)` | Zero-based `(start, end)` tuple for the region. |
| `cdr_edit_distance(other, chain, cdr)` | Levenshtein distance between matching CDRs. |
| `variable_region_seq_identity(other)` | Best heavy-only or paired variable-region sequence identity. |

Structure and residues:

| API | Description |
|---|---|
| `structure_path` | Resolved processed PDB/mmCIF path. |
| `load_structure(reload=False)` | Load and cache the first Biopython model. |
| `chain_ids(include_antigen=True)` | Heavy, light, and optional antigen chain IDs. |
| `heavy_residues`, `light_residues` | Amino-acid residues, including modified amino acids and excluding non-amino-acid HETATM residues. |
| `region_residues(chain, region)` | Residue slice for a framework/CDR region. |
| `antigen_residues` | List of antigen residue groups, one per antigen chain annotation. |
| `antigen_aa_residues` | Antigen residue groups whose antigen type is protein or peptide. |
| `interface_residues(threshold=5.0)` | Dict with antibody and antigen residues whose minimum atom distance is within threshold. |

Coordinates:

| API | Return |
|---|---|
| `heavy_ca_coords()` | `(coords, mask)` with shape `[residue, 3]` and `[residue]`. |
| `light_ca_coords()` | `(coords, mask)` with shape `[residue, 3]` and `[residue]`. |
| `antigen_ca_coords(aa_only=False)` | Lists of `(coords, mask)` arrays. Protein/peptide antigens use CA atoms; Hapten/carbohydrate antigens use one centroid per residue. |
| `heavy_atom_coords(atom_names=("N", "CA", "C", "O"))` | `(coords, mask)` with shape `[residue, atom, 3]` and `[residue, atom]`. |
| `light_atom_coords(atom_names=("N", "CA", "C", "O"))` | `(coords, mask)` with shape `[residue, atom, 3]` and `[residue, atom]`. |
| `antigen_atom_coords(atom_names=("N", "CA", "C", "O"), aa_only=False)` | Lists of antigen coordinate and mask arrays. With `aa_only=False`, all antigen atoms are returned and `atom_names` is ignored so Hapten/carbohydrate antigens are included. With `aa_only=True`, only protein/peptide antigens are returned with the requested atom names. |

## `sable.TorchSableDataset`

`TorchSableDataset` is a PyTorch `Dataset` subclass with the same constructor and filtering behavior as `SableDataset`. `AntibodyDataset` is kept as a compatibility alias.

```python
from sable import TorchSableDataset
from sable.transforms import ToCACoords

ds = TorchSableDataset(
    root="~/data/sable",
    split="train",
    synthetic=False,
    non_redundant=True,
    transform=ToCACoords(include_antigen=True),
)
```

## Transforms

Transforms are callables that receive an `Antibody`.

| Transform | Output |
|---|---|
| `AsMetadataDict()` | Raw metadata dictionary. |
| `ToCACoords(include_antigen=True, aa_antigen_only=False, return_numpy=False)` | Heavy, light, and optional antigen representative coordinates. |
| `ToBackboneAtoms(atom_names=("N", "CA", "C", "O"), include_antigen=False, aa_antigen_only=False, return_numpy=False)` | Heavy, light, and optional antigen atom coordinates. |
| `SelectColumns(columns)` | Dictionary containing selected metadata columns. |
| `Compose(transforms)` | Sequential transform composition. |

`ToCACoords` and `ToBackboneAtoms` use these keys:

| Key | Description |
|---|---|
| `entry_id`, `split`, `synthetic`, `non_redundant` | Entry metadata. |
| `sequence_H`, `sequence_L` | Heavy and light variable-domain sequences. |
| `metadata` | Full metadata row as a dictionary. |
| `h_coords`, `h_mask` | Heavy-chain coordinates and mask. |
| `l_coords`, `l_mask` | Light-chain coordinates and mask. |
| `ag_coords`, `ag_mask` | Lists of antigen coordinate and mask tensors/arrays when `include_antigen=True`. |
| `ag_sequences`, `ag_types`, `ag_chain_ids` | Antigen sequence/type/chain metadata when `include_antigen=True`. |
| `atom_names` | Atom order for `ToBackboneAtoms`. |

## Collate

Use `sable.collate.collate_antibodies` with transformed coordinate samples. It pads heavy and light chains separately. For antigens, it concatenates all antigen chains belonging to one entry, then pads the batch.

```python
from torch.utils.data import DataLoader
from sable.collate import collate_antibodies

loader = DataLoader(ds, batch_size=8, collate_fn=collate_antibodies)
batch = next(iter(loader))

batch["h_coords"]
batch["h_mask"]
batch["l_coords"]
batch["l_mask"]
batch["ag_coords"]
batch["ag_mask"]
```

## Dataset Statistics

Use `sable.statistics.dataset_statistics` in Python or `sable-summary` on the command line to inspect release composition.

```python
from sable.statistics import dataset_statistics

report = dataset_statistics("~/data/sable/sable_v0.1.0", check_structures=True)
print(report["split_counts"])
print(report["antigen_type_counts"])
```

The report includes split counts, experimental/synthetic counts, non-redundant counts, antigen counts, antibody type counts, method counts, resolution summaries, missing-residue summaries, chain annotation counts, and optional structure-path existence counts.

```bash
sable-summary ~/data/sable/sable_v0.1.0
sable-summary ~/data/sable/sable_v0.1.0 --json --check-structures
```

## Benchmark Evaluation

`sable.evaluation` provides reusable metrics for benchmark scripts and notebooks.

| API | Description |
|---|---|
| `rmsd(reference, prediction)` | Coordinate RMSD without superposition. |
| `kabsch_align(reference, prediction)` | Rigidly align prediction coordinates onto reference coordinates. |
| `aligned_rmsd(reference, prediction)` | RMSD after Kabsch alignment. |
| `antibody_chain_aligned_rmsd(reference, prediction, chain)` | Heavy or light CA RMSD after chain alignment. |
| `antibody_heavy_light_aligned_rmsd(reference, prediction)` | Heavy and light aligned CA RMSDs. |
| `cdr_rmsd_after_framework_alignment(reference, prediction, chain, cdr)` | CDR CA RMSD after aligning framework regions. |
| `antibody_cdr_rmsds(reference, prediction)` | Framework-aligned RMSDs for all six CDR loops. |
| `sequence_recovery(reference_sequence, predicted_sequence)` | Exact-position sequence recovery. |
| `antibody_sequence_recovery(reference, prediction)` | Heavy, light, and paired sequence recovery. |
| `dockq_score(fnat, interface_rmsd, ligand_rmsd)` | DockQ score from component values. |
| `dockq(ref_rec, ref_lig, pred_rec, pred_lig)` | Approximate DockQ components from residue coordinates. |
| `evaluate_antibody_prediction(reference, prediction)` | Compact metric dictionary for one predicted antibody. |

Example:

```python
from sable.evaluation import evaluate_antibody_prediction

metrics = evaluate_antibody_prediction(reference_ab, predicted_ab)
print(metrics["chain_aligned_rmsd"]["heavy"])
print(metrics["cdr_rmsd"]["H_CDR3"])
print(metrics["sequence_recovery"]["paired"])
```
