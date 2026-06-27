from torch.utils.data import DataLoader

from sable.collate import collate_antibodies
from sable.torch import AntibodyDataset
from sable.transforms import ToCACoords


dataset = AntibodyDataset(
    root="~/data/sable",
    split="train",
    subset="experimental_non_redundant",
    version="1.0.0",
    transform=ToCACoords(include_antigen=False),
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_antibodies,
)

batch = next(iter(loader))
print(batch["coords"].shape)
print(batch["residue_mask"].shape)
print(batch["entry_id"])
