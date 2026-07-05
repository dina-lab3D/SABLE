# PyTorch Usage

PyTorch support is included in the core package installation. Use `TorchSableDataset` when you want a PyTorch `Dataset` subclass; use `SableDataset` when you only need Python iteration.

## CA Coordinate Loader

```python
from torch.utils.data import DataLoader

from sable import TorchSableDataset
from sable.collate import collate_antibodies
from sable.transforms import ToCACoords

ds = TorchSableDataset(
    root="~/data/sable",
    split="train",
    synthetic=False,
    non_redundant=True,
    has_aa_antigen_only=True,
    transform=ToCACoords(include_antigen=True),
)

loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate_antibodies)
batch = next(iter(loader))
```

The resulting batch contains padded heavy-chain and light-chain tensors:

```python
batch["h_coords"]  # [batch, max_heavy_residues, 3]
batch["h_mask"]    # [batch, max_heavy_residues]
batch["l_coords"]  # [batch, max_light_residues, 3]
batch["l_mask"]    # [batch, max_light_residues]
```

When `include_antigen=True`, `ToCACoords` returns one coordinate list per entry. `collate_antibodies` concatenates the antigen chains for each entry before padding:

```python
batch["ag_coords"]  # [batch, max_antigen_residues, 3]
batch["ag_mask"]    # [batch, max_antigen_residues]
```

Protein and peptide antigen coordinates use CA atoms. Hapten, carbohydrate, and other non-polymer antigens use one centroid per residue in `ToCACoords`, and `ag_sequences` contains CCD residue names separated by `-`.

## Backbone Atom Loader

```python
from sable.transforms import ToBackboneAtoms

ds = TorchSableDataset(
    root="~/data/sable",
    split="train",
    synthetic=False,
    transform=ToBackboneAtoms(atom_names=("N", "CA", "C", "O"), include_antigen=True),
)
```

`ToBackboneAtoms` returns heavy and light coordinates with shape `[residue, atom, xyz]` before batching. For antigens, the default `aa_antigen_only=False` returns all antigen atoms so Hapten and carbohydrate antigens are included. Set `aa_antigen_only=True` to keep only protein/peptide antigens with the requested backbone atom names.

Protein structures have variable numbers of residues, so use `collate_antibodies` instead of PyTorch's default collate function for coordinate transforms.
