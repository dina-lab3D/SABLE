"""PyTorch dataset aliases for SABLE."""

from .dataset import TorchSableDataset

AntibodyDataset = TorchSableDataset

__all__ = ["AntibodyDataset", "TorchSableDataset"]
