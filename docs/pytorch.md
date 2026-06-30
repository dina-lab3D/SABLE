# PyTorch usage

PyTorch support is included in the core package installation:

Use `TorchSableDataset` with transforms and the SABLE collate function:

```python
from torch.utils.data import DataLoader
from sable TorchSableDataset
from sable.transforms import ToBackboneAtoms
from sable.collate import collate_antibodies

ds = TorchSableDataset(
    root="~/data/sable",
    subset="experimental_non_redundant",
    transform=ToBackboneAtoms(),
)

loader = DataLoader(ds, batch_size=8, collate_fn=collate_antibodies)
```

Protein structures have variable numbers of residues, so use `collate_antibodies` instead of the default PyTorch collate when returning coordinate tensors.
