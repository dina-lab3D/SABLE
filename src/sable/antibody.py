from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from datetime import date

import numpy as np

from .constants import ANTIBODY_TYPE_LIST, ANTIGENS_TYPE_LIST, CDRS, CHAINS, REGIONS
from .bio_utils import (
    all_atom_coords,
    bio_residues_to_seq,
    is_aa,
    is_nucleic,
    load_biopython_structure,
    metadata_indexed_atom_coords,
    metadata_indexed_ca_coords,
    metadata_indexed_centroid_coords,
    residue_centroid_coords,
    residue_distance,
)
from .similarity import (
    cdr_distance as sable_cdr_distance,
    h_cdr3_distance as sable_h_cdr3_distance,
    variable_region_sequence_identity,
)
from .utils import (
    contains_aa_antigen,
    is_aa_antigen,
    is_nucleic_antigen,
    parse_bool,
    parse_index_tuple,
    safe_aligned_str_list,
    safe_str,
    safe_str_list,
    unique_preserve_order,
)


@dataclass
class Antibody:
    """A single SABLE antibody entry.

    The object stores one metadata row and resolves the corresponding processed
    PDB/mmCIF file inside a SABLE release tree. Coordinates are loaded lazily.
    """

    metadata: dict[str, Any]
    root: str | Path
    _structure: Any = field(default=None, init=False, repr=False)


    @staticmethod
    def regions_list():
        """Return valid framework/CDR region names."""
        return REGIONS

    @staticmethod
    def antigen_type_list():
        """Return valid antigen type labels used by SABLE metadata."""
        return ANTIGENS_TYPE_LIST

    @staticmethod
    def antibody_type_list():
        """Return valid antibody type labels used by SABLE metadata."""
        return ANTIBODY_TYPE_LIST

    @property
    def entry_id(self) -> str:
        return safe_str(self.metadata.get("entry_id"))

    @property
    def pdb_id(self) -> str:
        return safe_str(self.metadata.get("pdb_id")).lower()

    @property
    def split(self) -> str:
        return safe_str(self.metadata.get("split"))

    @property
    def is_synthetic(self) -> bool:
        return parse_bool(self.metadata.get("synthetic")) or False

    @property
    def is_non_redundant(self) -> bool:
        return parse_bool(self.metadata.get("non_redundant")) or False

    @property
    def redundancy_cluster(self) -> str:
        return safe_str(self.metadata.get("redundancy_cluster"))

    @property
    def release_date(self) -> date | None:
        r_date = safe_str(self.metadata.get("release_date"))
        if r_date == "":
            return None
        parts = r_date.replace("-", "/").split("/")
        if len(parts) != 3:
            return None
        month, day, year = parts
        if len(year) == 2:
            year = f"20{year}" if (year[0] < "6") else f"19{year}"
        return date(int(year), int(month), int(day))

    @property
    def method(self) -> str:
        return safe_str(self.metadata.get("method"))

    @property
    def resolution(self) -> float:
        return self.metadata.get("resolution")

    @property
    def antibody_type(self) -> str:
        return safe_str(self.metadata.get("antibody_type"))

    @property
    def is_scfv(self) -> bool:
        return parse_bool(self.metadata.get("scfv")) or False

    @property
    def is_engineered(self) -> bool:
        return parse_bool(self.metadata.get("engineered")) or False

    @property
    def heavy_chain_id(self) -> str:
        return safe_str(self.metadata.get("H_chain_id"))

    @property
    def light_chain_id(self) -> str:
        return safe_str(self.metadata.get("L_chain_id"))

    @property
    def antigen_chain_ids(self) -> list[str]:
        return safe_str_list(self.metadata.get("antigen_chain_id"))

    def _aligned_antigen_values(self, field_name: str) -> list[str]:
        """Return one positionally aligned metadata value per antigen chain."""
        chain_ids = self.antigen_chain_ids
        if not chain_ids:
            return []
        values = safe_aligned_str_list(self.metadata.get(field_name))
        if not values:
            return [""] * len(chain_ids)
        if len(values) != len(chain_ids):
            raise ValueError(
                f"{field_name} has {len(values)} values but antigen_chain_id has "
                f"{len(chain_ids)} values for entry {self.entry_id!r}"
            )
        return values

    @property
    def has_antigen(self) -> bool:
        return parse_bool(self.metadata.get("has_antigen")) or False

    @property
    def antigen_types(self) -> list[str]:
        return self._aligned_antigen_values("antigen_type")

    @property
    def antigen_names(self) -> list[str]:
        return self._aligned_antigen_values("antigen_name")

    @property
    def antigen_species(self) -> list[str]:
        return self._aligned_antigen_values("antigen_species")

    @property
    def antigen_uniprot(self) -> str:
        return safe_str(self.metadata.get("antigen_uniprot"))

    @property
    def antigen_het_names(self) -> list[str]:
        return self._aligned_antigen_values("antigen_het_name")

    @property
    def heavy_sequence(self) -> str:
        return safe_str(self.metadata.get("H_sequence"))

    @property
    def antigen_sequence(self) -> str:
        """Return the released pipe-delimited antigen sequence metadata."""
        return safe_str(self.metadata.get("antigen_sequence")).strip()

    @property
    def antigen_sequences(self) -> list[str]:
        """Return per-chain antigen sequences directly from released metadata."""
        if not self.antigen_chain_ids and not self.antigen_sequence:
            return []
        return self._aligned_antigen_values("antigen_sequence")

    def antigen_sequences_from_residues(self) -> list[str]:
        """Reconstruct per-chain antigen sequences from selected structure residues."""
        sequences: list[str] = []
        for antigen_type, residues in zip(self.antigen_types, self.antigen_residues):
            if is_aa_antigen(antigen_type) or is_nucleic_antigen(antigen_type):
                sequence = bio_residues_to_seq(residues)
            else:
                sequence = "-".join(
                    safe_str(residue.resname).strip().upper() or "UNK"
                    for residue in residues
                )
            sequences.append(sequence)
        return sequences

    def antigen_sequence_from_residues(self) -> str:
        """Reconstruct the released pipe-delimited representation from residues."""
        return "|".join(self.antigen_sequences_from_residues())

    @property
    def light_sequence(self) -> str:
        return safe_str(self.metadata.get("L_sequence"))

    def __len__(self):
        """Return heavy plus light variable-domain sequence length."""
        return len(self.heavy_sequence) + len(self.light_sequence)

    @property
    def h_cdr1_sequence(self) -> str:
        return safe_str(self.metadata.get("H_CDR1_sequence"))

    @property
    def h_cdr2_sequence(self) -> str:
        return safe_str(self.metadata.get("H_CDR2_sequence"))

    @property
    def h_cdr3_sequence(self) -> str:
        return safe_str(self.metadata.get("H_CDR3_sequence"))

    @property
    def l_cdr1_sequence(self) -> str:
        return safe_str(self.metadata.get("L_CDR1_sequence"))

    @property
    def l_cdr2_sequence(self) -> str:
        return safe_str(self.metadata.get("L_CDR2_sequence"))

    @property
    def l_cdr3_sequence(self) -> str:
        return safe_str(self.metadata.get("L_CDR3_sequence"))

    @property
    def cdrs_sequences(self) -> tuple[str, str, str, str, str, str]:
        return (self.h_cdr1_sequence, self.h_cdr2_sequence, self.h_cdr3_sequence, self.l_cdr1_sequence, self.l_cdr2_sequence, self.l_cdr3_sequence)

    def cdr_distance(self, other: Antibody, chain: str, cdr: int) -> float:
        """Return the LCS-derived SABLE distance between matching CDRs."""
        chain = chain.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if cdr not in CDRS:
            raise ValueError(f"cdr must be one of {CDRS}")
        region = f"CDR{cdr}"
        return sable_cdr_distance(
            self.region_sequence(chain, region=region),
            other.region_sequence(chain, region=region),
        )

    def h_cdr3_distance(self, other: Antibody) -> float:
        """Return the exact LCS-derived HCDR3 distance used for the split."""
        return sable_h_cdr3_distance(self.h_cdr3_sequence, other.h_cdr3_sequence)

    def variable_region_seq_identity(self, other: Antibody) -> float:
        """Return the exact SABLE heavy-only/paired variable-domain identity."""
        return variable_region_sequence_identity(
            self.heavy_sequence,
            self.light_sequence,
            other.heavy_sequence,
            other.light_sequence,
        )


    def region_sequence(self, chain: str, region: str) -> str:
        """Return a named heavy/light framework or CDR sequence."""
        chain = chain.upper()
        region = region.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        return safe_str(self.metadata.get(f"{chain}_{region}_sequence"))


    def region_indices(self, chain: str, region: str) -> tuple[int, int] | None:
        """Return zero-based ``(start, end)`` indices for a named region."""
        chain = chain.upper()
        region = region.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        return parse_index_tuple(self.metadata.get(f"{chain}_{region}_indices"))

    def _domain_residues(self, chain: str):
        """Return H or L residues, separating domains on a shared scFv chain."""
        chain = chain.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")

        if chain == "H":
            chain_id = self.heavy_chain_id
            target_sequence = self.heavy_sequence
        else:
            chain_id = self.light_chain_id
            target_sequence = self.light_sequence

        if not chain_id:
            return []
        self._structure = self.load_structure()
        if chain_id not in self._structure:
            return []

        residues = [
            residue
            for residue in self._structure[chain_id].get_residues()
            if is_aa(residue, modified=True)
        ]
        if self.heavy_chain_id != self.light_chain_id:
            return residues

        full_sequence = bio_residues_to_seq(residues).upper()
        target_sequence = safe_str(target_sequence).strip().upper()
        if not target_sequence:
            return []

        starts = [
            start
            for start in range(len(full_sequence) - len(target_sequence) + 1)
            if full_sequence.startswith(target_sequence, start)
        ]
        if len(starts) != 1:
            raise RuntimeError(
                f"Could not uniquely locate {chain}-chain sequence in shared PDB "
                f"chain {chain_id!r} for entry {self.entry_id!r}; "
                f"found {len(starts)} matches, full_sequence {full_sequence}, target_sequence {target_sequence}"
            )
        start = starts[0]
        return residues[start : start + len(target_sequence)]

    @property
    def heavy_residues(self):
        return self._domain_residues("H")

    @property
    def light_residues(self):
        return self._domain_residues("L")

    def region_residues(self, chain: str, region: str):
        """Return amino-acid residues corresponding to a named region."""
        chain = chain.upper()
        region = region.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        indices = self.region_indices(chain, region)
        if indices is None:
            return []
        start, end = indices
        residues = self.heavy_residues if chain == "H" else self.light_residues
        return residues[start:end]

    @property
    def antigen_residues(self):
        ag_chain_ids = self.antigen_chain_ids
        if not ag_chain_ids:
            return []

        self._structure = self.load_structure()
        antibody_chain_ids = self.chain_ids(include_antigen=False)
        ag_types = self.antigen_types
        ag_het_names = self.antigen_het_names
        antigen_groups = []

        for ag_index, chain_id in enumerate(ag_chain_ids):
            if chain_id not in self._structure:
                antigen_groups.append([])
                continue

            ag_type = ag_types[ag_index]
            ag_het_name = ag_het_names[ag_index]
            het_names = {
                name.strip().upper()
                for name in safe_str(ag_het_name)
                .replace(",", "|")
                .replace(";", "|")
                .split("|")
                if name.strip().upper() not in {"", "NA", "N/A", "NONE", "NULL"}
            }
            residues = list(self._structure[chain_id].get_residues())

            if is_aa_antigen(ag_type):
                selected = [
                    residue for residue in residues if is_aa(residue, modified=True)
                ]
            elif is_nucleic_antigen(ag_type):
                selected = [
                    residue for residue in residues if is_nucleic(residue, modified=True)
                ]
            else:
                selected = [
                    residue
                    for residue in residues
                    if (
                        not is_aa(residue, modified=True)
                        or bool(safe_str(residue.id[0]).strip())
                    )
                    and residue.resname.strip().upper() not in {"HOH", "WAT", "DOD"}
                ]
                if het_names:
                    selected = [
                        residue
                        for residue in selected
                        if residue.resname.strip().upper() in het_names
                    ]
                if chain_id in antibody_chain_ids:
                    selected = [
                        residue for residue in selected if safe_str(residue.id[0]).strip()
                    ]

            antigen_groups.append(selected)

        return antigen_groups

    @property
    def antigen_aa_residues(self):
        all_antigen_residues = self.antigen_residues
        aa_residues = []
        for residues, ag_type in zip(all_antigen_residues, self.antigen_types):
            if is_aa_antigen(ag_type):
                aa_residues.append(residues)
        return aa_residues

    @property
    def has_aa_antigen(self) -> bool:
        return contains_aa_antigen(self.antigen_types)

    @property
    def has_missing_in_cdrs(self) -> bool:
        return parse_bool(self.metadata.get("has_missing_in_cdrs")) or False

    @property
    def max_missing_gap(self) -> int:
        value = self.metadata.get("max_missing_gap")
        return 0 if safe_str(value) == "" else int(value)

    @property
    def sum_missing(self) -> int:
        value = self.metadata.get("sum_missing")
        return 0 if safe_str(value) == "" else int(value)

    def _optional_float(self, column: str) -> float | None:
        value = self.metadata.get(column)
        text = safe_str(value).strip()
        if text == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @property
    def ptm(self) -> float | None:
        return self._optional_float("ptm")

    @property
    def iptm(self) -> float | None:
        return self._optional_float("iptm")

    @property
    def antigen_ptm(self) -> float | None:
        """Return the synthetic-entry antigen-only AF3 pTM score."""
        return self._optional_float("antigen_ptm")

    @property
    def antigen_iptm(self) -> float | None:
        """Return the antigen-only AF3 ipTM score used for synthetic filtering."""
        return self._optional_float("antigen_iptm")

    @property
    def antigen_min_pae(self) -> float | None:
        """Return the synthetic-entry minimum antigen PAE."""
        return self._optional_float("antigen_min_pae")

    @property
    def closest_train_by_h_cdr3_distance(self) -> str:
        return safe_str(self.metadata.get("closest_train_by_h_cdr3_distance"))

    @property
    def closest_train_h_cdr3_distance(self) -> float | None:
        return self._optional_float("closest_train_h_cdr3_distance")

    @property
    def closest_synthetic_by_h_cdr3_distance(self) -> str:
        return safe_str(self.metadata.get("closest_synthetic_by_h_cdr3_distance"))

    @property
    def closest_synthetic_h_cdr3_distance(self) -> float | None:
        return self._optional_float("closest_synthetic_h_cdr3_distance")

    @property
    def structure_path(self) -> Path:
        root = Path(self.root).expanduser()
        rel = safe_str(self.metadata.get("structure_path"))
        candidates: list[Path] = []
        if rel:
            candidates.append(root / rel)
        candidates.extend(
            [
                root / "structures" / "pdb" / f"{self.entry_id}.pdb",
                root / "structures" / "pdb" / f"{self.entry_id}.ent",
                root / "structures" / "pdb" / f"{self.pdb_id}.pdb",
                root / "structures" / "pdb" / f"pdb{self.pdb_id}.ent",
                root / "structures" / "mmcif" / f"{self.entry_id}.cif",
                root / "structures" / "mmcif" / f"{self.pdb_id}.cif",
                root / "structures" / "mmcif" / f"{self.pdb_id}.mmcif",
            ]
        )
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(
            f"Could not find structure for entry_id={self.entry_id}. Tried: "
            + ", ".join(str(p) for p in candidates[:5])
            + (" ..." if len(candidates) > 5 else "")
        )

    def load_structure(self, reload: bool = False):
        """Load and cache the processed structure for this entry."""
        if self._structure is None or reload:
            self._structure = load_biopython_structure(self.structure_path, include_missing_res=True)
        return self._structure


    def chain_ids(self, include_antigen: bool = True) -> list[str]:
        """Return heavy, light, and optionally antigen chain IDs."""

        h = [self.heavy_chain_id] if self.heavy_chain_id != "" else []
        l = [self.light_chain_id] if self.light_chain_id != "" else []
        ag = self.antigen_chain_ids
        to_return = h + l
        if include_antigen:
            to_return = to_return + ag
        return unique_preserve_order(to_return)

    def interface_residues(self, threshold: float = 5.0):
        """Return antibody and antigen residues within ``threshold`` Angstrom."""
        antibody_residues = list(self.heavy_residues) + list(self.light_residues)
        antigen_residues = [residue for group in self.antigen_residues for residue in group]
        antibody_hits = []
        antigen_hits = []
        antibody_seen = set()
        antigen_seen = set()
        for antibody_residue in antibody_residues:
            for antigen_residue in antigen_residues:
                if residue_distance(antibody_residue, antigen_residue) <= threshold:
                    antibody_key = antibody_residue.get_full_id()
                    antigen_key = antigen_residue.get_full_id()
                    if antibody_key not in antibody_seen:
                        antibody_hits.append(antibody_residue)
                        antibody_seen.add(antibody_key)
                    if antigen_key not in antigen_seen:
                        antigen_hits.append(antigen_residue)
                        antigen_seen.add(antigen_key)
        return {"antibody": antibody_hits, "antigen": antigen_hits}


    def heavy_ca_coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Return heavy-chain CA coordinates indexed by ``H_sequence``."""
        return metadata_indexed_ca_coords(self.heavy_residues, self.heavy_sequence)

    def heavy_atom_coords(
        self,
        atom_names: Iterable[str] = ("N", "CA", "C", "O"),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return heavy-chain atoms indexed by ``H_sequence``."""
        return metadata_indexed_atom_coords(
            self.heavy_residues, self.heavy_sequence, atom_names=atom_names
        )

    def light_ca_coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Return light-chain CA coordinates indexed by ``L_sequence``."""
        return metadata_indexed_ca_coords(self.light_residues, self.light_sequence)

    def light_atom_coords(
        self,
        atom_names: Iterable[str] = ("N", "CA", "C", "O"),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return light-chain atoms indexed by ``L_sequence``."""
        return metadata_indexed_atom_coords(
            self.light_residues, self.light_sequence, atom_names=atom_names
        )

    def antigen_ca_coords(
        self,
        aa_only: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return one representative coordinate per antigen metadata position.

        Protein and peptide chains use CA coordinates, nucleic-acid chains use
        residue centroids, and non-polymers use one centroid per CCD residue.
        """
        coordinate_groups: list[np.ndarray] = []
        mask_groups: list[np.ndarray] = []
        for antigen_type, antigen_sequence, residues in zip(
            self.antigen_types, self.antigen_sequences, self.antigen_residues
        ):
            if aa_only and not is_aa_antigen(antigen_type):
                continue
            if is_aa_antigen(antigen_type):
                coordinates, mask = metadata_indexed_ca_coords(
                    residues, antigen_sequence
                )
            elif is_nucleic_antigen(antigen_type):
                coordinates, mask = metadata_indexed_centroid_coords(
                    residues, antigen_sequence
                )
            else:
                coordinates, mask = residue_centroid_coords(residues)
            coordinate_groups.append(coordinates)
            mask_groups.append(mask)
        return coordinate_groups, mask_groups

    def antigen_atom_coords(
        self,
        atom_names: Iterable[str] = ("N", "CA", "C", "O"),
        aa_only: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return per-antigen atom coordinates.

        With ``aa_only=True``, protein/peptide backbone atoms are indexed by the
        metadata antigen sequence. Otherwise every selected antigen atom is
        returned, preserving the historical non-polymer representation.
        """
        coordinate_groups: list[np.ndarray] = []
        mask_groups: list[np.ndarray] = []
        for antigen_type, antigen_sequence, residues in zip(
            self.antigen_types, self.antigen_sequences, self.antigen_residues
        ):
            if aa_only:
                if not is_aa_antigen(antigen_type):
                    continue
                coordinates, mask = metadata_indexed_atom_coords(
                    residues, antigen_sequence, atom_names=atom_names
                )
            else:
                coordinates, mask = all_atom_coords(residues)
            coordinate_groups.append(coordinates)
            mask_groups.append(mask)
        return coordinate_groups, mask_groups

    def to_dict(self) -> dict[str, Any]:
        return dict(self.metadata)

    def __getitem__(self, key: str) -> Any:
        return self.metadata[key]
