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

## Backbone Atom Loader

```python
from sable.transforms import ToBackboneAtoms

ds = TorchSableDataset(
    root="~/data/sable",
    split="train",
    synthetic=False,
    transform=ToBackboneAtoms(atom_names=("N", "CA", "C", "O"), include_antigen=False),
)
```

`ToBackboneAtoms` returns coordinates with shape `[residue, atom, xyz]` before batching. After collation the heavy and light fields have shapes like `[batch, max_residue, atom, 3]`.

Protein structures have variable numbers of residues, so use `collate_antibodies` instead of PyTorch's default collate function for coordinate transforms.
