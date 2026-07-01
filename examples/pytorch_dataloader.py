from torch.utils.data import DataLoader

from sable import TorchSableDataset
from sable.collate import collate_antibodies
from sable.transforms import ToCACoords


dataset = TorchSableDataset(
    root="~/data/sable",
    split="train",
    synthetic=False,
    non_redundant=True,
    has_aa_antigen_only=True,
    version="0.1.0",
    transform=ToCACoords(include_antigen=True),
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_antibodies,
)

batch = next(iter(loader))
print(batch["h_coords"].shape)
print(batch["h_mask"].shape)
print(batch["l_coords"].shape)
print(batch["l_mask"].shape)
print(batch["ag_coords"].shape)
print(batch["ag_mask"].shape)
print(batch["entry_id"])
