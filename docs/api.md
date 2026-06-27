# API overview

## `sable.SableDataset`

Map-style dataset that returns `sable.Antibody` objects by default.

```python
from sable import SableDataset

ds = SableDataset(root="~/data/sable", split="train")
ab = ds[0]
```

## `sable.Antibody`

Convenience object for one metadata row and one processed structure.

```python
ab.entry_id
ab.heavy_sequence
ab.region_sequence("H", "CDR3")
ab.region_indices("H", "CDR3")
ab.load_structure()
ab.ca_coords()
```

## `sable.torch.AntibodyDataset`

PyTorch `Dataset` subclass.

```python
from sable.torch import AntibodyDataset
```

## Transforms

- `AsMetadataDict`
- `ToCACoords`
- `ToBackboneAtoms`
- `SelectColumns`
- `Compose`

## Collate

Use `sable.collate.collate_antibodies` for variable-length coordinate tensors.
