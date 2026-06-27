from __future__ import annotations

from torch.utils.data import Dataset

from .dataset import SableDataset


class TorchSableDataset(SableDataset, Dataset):
    """PyTorch Dataset subclass for SABLE."""

    pass


AntibodyDataset = TorchSableDataset
