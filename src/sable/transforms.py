from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from .antibody import Antibody
from .utils import is_aa_antigen


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, value):
        for transform in self.transforms:
            value = transform(value)
        return value


@dataclass
class AsMetadataDict:
    """Return the complete normalized metadata row."""

    def __call__(self, antibody: Antibody) -> dict:
        return antibody.to_dict()


def _base_sample(antibody: Antibody) -> dict:
    return {
        "entry_id": antibody.entry_id,
        "split": antibody.split,
        "synthetic": antibody.is_synthetic,
        "non_redundant": antibody.is_non_redundant,
        "sequence_H": antibody.heavy_sequence,
        "sequence_L": antibody.light_sequence,
        "antigen_sequence": antibody.antigen_sequence,
        "ptm": antibody.ptm,
        "iptm": antibody.iptm,
        "antigen_ptm": antibody.antigen_ptm,
        "antigen_iptm": antibody.antigen_iptm,
        "antigen_min_pae": antibody.antigen_min_pae,
        "metadata": antibody.to_dict(),
    }


def _selected_antigen_indices(antibody: Antibody, aa_only: bool) -> list[int]:
    return [
        index
        for index, antigen_type in enumerate(antibody.antigen_types)
        if not aa_only or is_aa_antigen(antigen_type)
    ]


def _antigen_metadata(
    antibody: Antibody,
    aa_only: bool,
) -> tuple[list[str], list[str], list[str], list[str]]:
    indices = _selected_antigen_indices(antibody, aa_only)
    metadata_sequences = antibody.antigen_sequences
    residue_sequences = antibody.antigen_sequences_from_residues()
    return (
        [metadata_sequences[index] for index in indices],
        [residue_sequences[index] for index in indices],
        [antibody.antigen_types[index] for index in indices],
        [antibody.antigen_chain_ids[index] for index in indices],
    )


def _convert_groups_to_torch(groups, masks):
    return (
        [torch.as_tensor(group, dtype=torch.float32) for group in groups],
        [torch.as_tensor(mask, dtype=torch.bool) for mask in masks],
    )


@dataclass
class ToCACoords:
    """Convert an antibody to metadata-indexed representative coordinates.

    Heavy/light and protein/peptide antigen arrays have one leading position per
    released metadata-sequence position. Missing coordinates are zero-filled and
    marked false in the corresponding mask.
    """

    include_antigen: bool = True
    aa_antigen_only: bool = False
    return_numpy: bool = False

    def __call__(self, antibody: Antibody) -> dict:
        heavy_coordinates, heavy_mask = antibody.heavy_ca_coords()
        light_coordinates, light_mask = antibody.light_ca_coords()
        if not self.return_numpy:
            heavy_coordinates = torch.as_tensor(heavy_coordinates, dtype=torch.float32)
            heavy_mask = torch.as_tensor(heavy_mask, dtype=torch.bool)
            light_coordinates = torch.as_tensor(light_coordinates, dtype=torch.float32)
            light_mask = torch.as_tensor(light_mask, dtype=torch.bool)

        sample = _base_sample(antibody)
        sample.update(
            {
                "h_coords": heavy_coordinates,
                "l_coords": light_coordinates,
                "h_mask": heavy_mask,
                "l_mask": light_mask,
            }
        )
        if self.include_antigen:
            antigen_coordinates, antigen_masks = antibody.antigen_ca_coords(
                aa_only=self.aa_antigen_only
            )
            if not self.return_numpy:
                antigen_coordinates, antigen_masks = _convert_groups_to_torch(
                    antigen_coordinates, antigen_masks
                )
            sequences, residue_sequences, antigen_types, chain_ids = _antigen_metadata(
                antibody, self.aa_antigen_only
            )
            if not (
                len(antigen_coordinates)
                == len(antigen_masks)
                == len(sequences)
                == len(residue_sequences)
                == len(antigen_types)
                == len(chain_ids)
            ):
                raise ValueError(
                    f"Inconsistent antigen coordinate/metadata groups for {antibody.entry_id}"
                )
            sample.update(
                {
                    "ag_coords": antigen_coordinates,
                    "ag_mask": antigen_masks,
                    "ag_sequences": sequences,
                    "ag_sequences_from_residues": residue_sequences,
                    "ag_types": antigen_types,
                    "ag_chain_ids": chain_ids,
                }
            )
        return sample


@dataclass
class ToBackboneAtoms:
    """Convert an antibody to metadata-indexed backbone coordinates."""

    atom_names: tuple[str, ...] = ("N", "CA", "C", "O")
    include_antigen: bool = False
    aa_antigen_only: bool = False
    return_numpy: bool = False

    def __call__(self, antibody: Antibody) -> dict:
        heavy_coordinates, heavy_mask = antibody.heavy_atom_coords(
            atom_names=self.atom_names
        )
        light_coordinates, light_mask = antibody.light_atom_coords(
            atom_names=self.atom_names
        )
        if not self.return_numpy:
            heavy_coordinates = torch.as_tensor(heavy_coordinates, dtype=torch.float32)
            heavy_mask = torch.as_tensor(heavy_mask, dtype=torch.bool)
            light_coordinates = torch.as_tensor(light_coordinates, dtype=torch.float32)
            light_mask = torch.as_tensor(light_mask, dtype=torch.bool)

        sample = _base_sample(antibody)
        sample.update(
            {
                "atom_names": list(self.atom_names),
                "h_coords": heavy_coordinates,
                "l_coords": light_coordinates,
                "h_mask": heavy_mask,
                "l_mask": light_mask,
            }
        )
        if self.include_antigen:
            antigen_coordinates, antigen_masks = antibody.antigen_atom_coords(
                atom_names=self.atom_names,
                aa_only=self.aa_antigen_only,
            )
            if not self.return_numpy:
                antigen_coordinates, antigen_masks = _convert_groups_to_torch(
                    antigen_coordinates, antigen_masks
                )
            sequences, residue_sequences, antigen_types, chain_ids = _antigen_metadata(
                antibody, self.aa_antigen_only
            )
            if not (
                len(antigen_coordinates)
                == len(antigen_masks)
                == len(sequences)
                == len(residue_sequences)
                == len(antigen_types)
                == len(chain_ids)
            ):
                raise ValueError(
                    f"Inconsistent antigen coordinate/metadata groups for {antibody.entry_id}"
                )
            sample.update(
                {
                    "ag_coords": antigen_coordinates,
                    "ag_mask": antigen_masks,
                    "ag_sequences": sequences,
                    "ag_sequences_from_residues": residue_sequences,
                    "ag_types": antigen_types,
                    "ag_chain_ids": chain_ids,
                }
            )
        return sample


@dataclass
class SelectColumns:
    columns: Iterable[str]

    def __call__(self, antibody: Antibody) -> dict:
        metadata = antibody.to_dict()
        return {column: metadata.get(column) for column in self.columns}
