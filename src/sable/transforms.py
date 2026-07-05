from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np
import torch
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
    def __call__(self, antibody: Antibody) -> dict:
        out = antibody.to_dict()
        return out


@dataclass
class ToCACoords:
    """Convert an antibody to CA coordinates."""

    include_antigen: bool = True
    aa_antigen_only: bool = False
    return_numpy: bool = False

    def __call__(self, antibody: Antibody) -> dict:
        h_coords, h_mask = antibody.heavy_ca_coords()
        l_coords, l_mask = antibody.light_ca_coords()

        if not self.return_numpy:
            h_coords = torch.as_tensor(h_coords, dtype=torch.float32)
            h_mask = torch.as_tensor(h_mask, dtype=torch.bool)
            l_coords = torch.as_tensor(l_coords, dtype=torch.float32)
            l_mask = torch.as_tensor(l_mask, dtype=torch.bool)
        return_dict = {
            "entry_id": antibody.entry_id,
            "split": antibody.split,
            "synthetic": antibody.is_synthetic,
            "non_redundant": antibody.is_non_redundant,
            "sequence_H": antibody.heavy_sequence,
            "sequence_L": antibody.light_sequence,
            "metadata": antibody.to_dict(),
            "h_coords": h_coords,
            "l_coords": l_coords,
            "h_mask": h_mask,
            "l_mask": l_mask,
        }
        if self.include_antigen:
            ag_coords_list, ag_mask_list = antibody.antigen_ca_coords(aa_only=self.aa_antigen_only)
            if not self.return_numpy:
                ag_coords_list = [torch.as_tensor(coords, dtype=torch.float32) for coords in ag_coords_list]
                ag_mask_list = [torch.as_tensor(mask, dtype=torch.bool) for mask in ag_mask_list]

            return_dict["ag_coords"] = ag_coords_list
            return_dict["ag_mask"] = ag_mask_list
            return_dict["ag_sequences"] = antibody.antigen_sequences
            return_dict["ag_types"] = antibody.antigen_types
            return_dict["ag_chain_ids"] = antibody.antigen_chain_ids

        return return_dict


@dataclass
class ToBackboneAtoms:
    """Convert an antibody to backbone atom coordinates [residue, atom, xyz]."""

    atom_names: tuple[str, ...] = ("N", "CA", "C", "O")
    include_antigen: bool = False
    aa_antigen_only: bool = False
    return_numpy: bool = False

    def __call__(self, antibody: Antibody) -> dict:

        h_coords, h_mask = antibody.heavy_atom_coords(atom_names=self.atom_names)
        l_coords, l_mask = antibody.light_atom_coords(atom_names=self.atom_names)

        if not self.return_numpy:
            h_coords = torch.as_tensor(h_coords, dtype=torch.float32)
            h_mask = torch.as_tensor(h_mask, dtype=torch.bool)
            l_coords = torch.as_tensor(l_coords, dtype=torch.float32)
            l_mask = torch.as_tensor(l_mask, dtype=torch.bool)

        return_dict = {
            "entry_id": antibody.entry_id,
            "split": antibody.split,
            "synthetic": antibody.is_synthetic,
            "non_redundant": antibody.is_non_redundant,
            "sequence_H": antibody.heavy_sequence,
            "sequence_L": antibody.light_sequence,
            "metadata": antibody.to_dict(),
            "atom_names": list(self.atom_names),
            "h_coords": h_coords,
            "l_coords": l_coords,
            "h_mask": h_mask,
            "l_mask": l_mask,
        }

        if self.include_antigen:
            ag_coords_list, ag_mask_list = antibody.antigen_atom_coords(
                atom_names=self.atom_names,
                aa_only=self.aa_antigen_only,
            )
            if not self.return_numpy:
                ag_coords_list = [torch.as_tensor(coords, dtype=torch.float32) for coords in ag_coords_list]
                ag_mask_list = [torch.as_tensor(mask, dtype=torch.bool) for mask in ag_mask_list]

            return_dict["ag_coords"] = ag_coords_list
            return_dict["ag_mask"] = ag_mask_list
            return_dict["ag_sequences"] = antibody.antigen_sequences
            return_dict["ag_types"] = antibody.antigen_types
            return_dict["ag_chain_ids"] = antibody.antigen_chain_ids

        return return_dict


@dataclass
class SelectColumns:
    columns: Iterable[str]
    def __call__(self, antibody: Antibody) -> dict:
        meta = antibody.to_dict()
        return {column: meta.get(column) for column in self.columns}
