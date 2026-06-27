from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .antibody import Antibody


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x


@dataclass
class AsMetadataDict:
    """Return only metadata plus the resolved structure path if available."""

    include_structure_path: bool = True

    def __call__(self, antibody: Antibody) -> dict:
        out = antibody.to_dict()
        if self.include_structure_path:
            try:
                out["resolved_structure_path"] = str(antibody.structure_path)
            except FileNotFoundError:
                out["resolved_structure_path"] = None
        return out


@dataclass
class ToCACoords:
    """Convert an antibody to CA coordinates."""

    include_antigen: bool = False
    return_numpy: bool = False

    def __call__(self, antibody: Antibody) -> dict:
        coords = antibody.ca_coords(include_antigen=self.include_antigen)
        if not self.return_numpy:
            import torch

            coords_out = torch.as_tensor(coords, dtype=torch.float32)
        else:
            coords_out = coords.astype(np.float32, copy=False)
        return {
            "entry_id": antibody.entry_id,
            "pdb_id": antibody.pdb_id,
            "split": antibody.split,
            "synthetic": antibody.is_synthetic,
            "non_redundant": antibody.is_non_redundant,
            "coords": coords_out,
            "sequence_H": antibody.heavy_sequence,
            "sequence_L": antibody.light_sequence,
            "metadata": antibody.to_dict(),
        }


@dataclass
class ToBackboneAtoms:
    """Convert an antibody to backbone atom coordinates [residue, atom, xyz]."""

    atom_names: tuple[str, ...] = ("N", "CA", "C", "O")
    include_antigen: bool = False
    return_numpy: bool = False

    def __call__(self, antibody: Antibody) -> dict:
        coords, atom_mask = antibody.atom_coords(
            atom_names=self.atom_names,
            include_antigen=self.include_antigen,
        )
        if not self.return_numpy:
            import torch

            coords_out = torch.as_tensor(coords, dtype=torch.float32)
            mask_out = torch.as_tensor(atom_mask, dtype=torch.bool)
        else:
            coords_out = coords
            mask_out = atom_mask
        return {
            "entry_id": antibody.entry_id,
            "pdb_id": antibody.pdb_id,
            "split": antibody.split,
            "synthetic": antibody.is_synthetic,
            "non_redundant": antibody.is_non_redundant,
            "atom_names": list(self.atom_names),
            "coords": coords_out,
            "atom_mask": mask_out,
            "sequence_H": antibody.heavy_sequence,
            "sequence_L": antibody.light_sequence,
            "metadata": antibody.to_dict(),
        }


@dataclass
class SelectColumns:
    columns: Iterable[str]

    def __call__(self, antibody: Antibody) -> dict:
        meta = antibody.to_dict()
        return {column: meta.get(column) for column in self.columns}
