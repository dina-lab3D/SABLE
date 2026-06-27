# PyTorch usage

Install PyTorch separately or with the optional extra:

```bash
pip install "sable-antibody[torch]"
```

Use `AntibodyDataset` with transforms and the SABLE collate function:

```python
from torch.utils.data import DataLoader
from sable.torch import AntibodyDataset
from sable.transforms import ToBackboneAtoms
from sable.collate import collate_antibodies

ds = AntibodyDataset(
    root="~/data/sable",
    subset="experimental_non_redundant",
    transform=ToBackboneAtoms(),
)

loader = DataLoader(ds, batch_size=8, collate_fn=collate_antibodies)
```

Protein structures have variable numbers of residues, so use `collate_antibodies` instead of the default PyTorch collate when returning coordinate tensors.
