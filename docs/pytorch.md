# PyTorch Usage (SABLE v0.2.0)

PyTorch support is included in the core installation. Use `TorchSableDataset` for a
PyTorch `Dataset`; use `SableDataset` for Python-only iteration.

## Metadata-indexed CA loader

```python
from torch.utils.data import DataLoader

from sable import TorchSableDataset
from sable.collate import collate_antibodies
from sable.transforms import ToCACoords

ds = TorchSableDataset(
    root="~/data/sable",
    version="0.2.0",
    split="train",
    synthetic=False,
    non_redundant=True,
    has_aa_antigen_only=True,
    transform=ToCACoords(include_antigen=True),
)

loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate_antibodies)
batch = next(iter(loader))
```

Heavy and light arrays are indexed by the complete released sequences, including
lowercase missing positions:

```python
batch["h_coords"]  # [batch, max_H_sequence_length, 3]
batch["h_mask"]    # [batch, max_H_sequence_length]
batch["l_coords"]  # [batch, max_L_sequence_length, 3]
batch["l_mask"]    # [batch, max_L_sequence_length]
```

A global Needleman-Wunsch mapping maps structure residues to metadata positions. Missing
or unmapped coordinates are zero-filled and masked `False`, so sequence and coordinate
indices remain synchronized.

When `include_antigen=True`, transform samples contain:

```python
sample["antigen_sequence"]             # pipe-delimited released metadata
sample["ag_sequences"]                 # per-chain released metadata
sample["ag_sequences_from_residues"]   # per-chain validation reconstruction
sample["ag_types"]
sample["ag_chain_ids"]
sample["antigen_ptm"]
sample["antigen_iptm"]
sample["antigen_min_pae"]
```

Protein/peptide antigen CA arrays are metadata-indexed. Nucleic-acid chains use
metadata-indexed residue centroids. Hapten/carbohydrate chains use one centroid per CCD
residue. `collate_antibodies` concatenates all antigen groups belonging to an entry and
then pads across the batch.

```python
batch["ag_coords"]  # [batch, max_antigen_positions, 3]
batch["ag_mask"]    # [batch, max_antigen_positions]
```

Set `aa_antigen_only=True` to retain only protein and peptide antigens. The coordinate,
sequence, type, and chain-ID lists are filtered with the same indices.

## Backbone atom loader

```python
from sable.transforms import ToBackboneAtoms

ds = TorchSableDataset(
    root="~/data/sable",
    version="0.2.0",
    split="train",
    transform=ToBackboneAtoms(
        atom_names=("N", "CA", "C", "O"),
        include_antigen=True,
        aa_antigen_only=True,
    ),
)
```

H/L and protein/peptide antigen arrays have shape `[sequence_position, atom, xyz]` before
batching and use the same metadata-indexed masks. With `aa_antigen_only=False`, antigen
atom output preserves the historical all-atom representation so non-polymers remain
available.

Use `collate_antibodies` rather than PyTorch's default collator for variable-length
coordinate samples.
