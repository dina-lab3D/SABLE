from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from datetime import date

import numpy as np

from .constants import REGIONS, CHAINS, CDRS
from .bio_utils import atom_coords, ca_coords, load_biopython_structure, edit_distance, seq_identity, residue_distance
from .utils import parse_bool, parse_index_tuple, safe_str, safe_str_list, is_aa_antigen, contains_aa_antigen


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
        return REGIONS

    @staticmethod
    def antigen_type_list():
        return ANTIGENS_TYPE_LIST

    @staticmethod
    def antibody_type_list():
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
    def pdb_id(self) -> str:
        return safe_str(self.metadata.get("pdb_id"))

    @property
    def release_date(self) -> date:
        r_date = safe_str(self.metadata.get("release_date"))
        if date == "":
            return None
        month, day, year = r_date.split("/")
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

    @property
    def has_antigen(self) -> bool:
        return parse_bool(self.metadata.get("has_antigen")) or False

    @property
    def antigen_types(self) -> list[str]:
        return safe_str_list(self.metadata.get("antigen_type"))


    @property
    def antigen_names(self) -> list[str]:
        return safe_str_list(self.metadata.get("antigen_name"))


    @property
    def antigen_species(self) -> list[str]:
        return safe_str_list(self.metadata.get("antigen_species"))

    @property
    def antigen_uniprot(self) -> str:
        return safe_str(self.metadata.get("antigen_uniprot"))

    @property
    def antigen_het_names(self) -> list[str]:
        return safe_str_list(self.metadata.get("antigen_het_name"))

    @property
    def heavy_sequence(self) -> str:
        return safe_str(self.metadata.get("H_sequence"))

    @property
    def light_sequence(self) -> str:
        return safe_str(self.metadata.get("L_sequence"))

    def __len__(self):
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

    def cdr_edit_distance(self, other: Antibody, chain: str, cdr: int) -> int:
        chain = chain.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if cdr not in CDRS:
            raise ValueError(f"cdr must be one of {CDRS}")
        cdr_str = f"CDR{cdr}"
        return edit_distance(self.region_sequence(chain, region=cdr_str), other.region_sequence(chain, region=cdr_str))


    def variable_region_seq_identity(self, other: Antibody) -> float:
        h_seq_identity = seq_identity(self.heavy_sequence, other.heavy_sequence)
        var_seq_identity = seq_identity(self.heavy_sequence + self.light_sequence, other.heavy_sequence + other.light_sequence)
        return max(h_seq_identity, var_seq_identity)


    def region_sequence(self, chain: str, region: str) -> str:
        chain = chain.upper()
        region = region.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        return safe_str(self.metadata.get(f"{chain}_{region}_sequence"))


    def region_indices(self, chain: str, region: str) -> tuple[int, int] | None:
        chain = chain.upper()
        region = region.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        return parse_index_tuple(self.metadata.get(f"{chain}_{region}_indices"))

    @property
    def heavy_residues(self):
        # TODO: we want to return only amino acid residues (even modified) and ignore any HETATM residues

        chain_id = self.heavy_chain_id
        if not chain_id:
            return None
        self._structure = self.load_structure()
        return self._structure[chain_id] if chain_id in self._structure else None

    @property
    def light_residues(self):
        # TODO: we want to return only amino acid residues (even modified) and ignore any HETATM residues
        chain_id = self.light_chain_id
        if not chain_id:
            return None
        self._structure = self.load_structure()
        return self._structure[chain_id] if chain_id in self._structure else None

    def region_residues(self, chain: str, region: str):
        chain = chain.upper()
        region = region.upper()
        if chain not in CHAINS:
            raise ValueError(f"chain must be one of {CHAINS}")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        start, end = self.region_indices(chain, region)

        self._structure = self.load_structure()

        chain_id = self.heavy_chain_id if chain == "H" else self.light_chain_id
        if not chain_id:
            return None
        return list(self._structure[chain_id].get_residues())[start:end] if chain_id in self._structure else None

    @property
    def antigen_residues(self):
        ag_chain_ids = self.antigen_chain_ids
        l_h_chain_ids = self.chain_ids(include_antigen=False)
        if not ag_chain_ids:
            return []
        self._structure = self.load_structure()
        ag_chains_to_return = []
        for chain_id in ag_chain_ids:
            if (chain_id not in l_h_chain_ids) and (chain_id in self._structure):
                ag_chains_to_return.append(self._structure[chain_id])
            elif (chain_id in l_h_chain_ids) and (chain_id in self._structure):
                # TODO: implement this, sometimes when the antigen is Hapten it has the same chain_id as the one of the antibody chains, so in this case we want only to include the Hapten residues and not the antibody residues
                continue

        return [self._structure[chain_id] if chain_id in self._structure else None for chain_id in chain_ids]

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
        return self.metadata.get("max_missing_gap")

    @property
    def sum_missing(self) -> int:
        return parse_bool(self.metadata.get("sum_missing"))

    @property
    def ptm(self) -> float:
        return self.metadata.get("ptm")

    @property
    def iptm(self) -> float:
        return self.metadata.get("iptm")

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
        if self._structure is None or reload:
            self._structure = load_biopython_structure(self.structure_path, include_missing_res=True)
        return self._structure


    def chain_ids(self, include_antigen: bool = True) -> list[str]:

        h = [self.heavy_chain_id] if self.heavy_chain_id != "" else []
        l = [self.light_chain_id] if self.light_chain_id != "" else []
        ag = self.antigen_chain_ids
        to_return = h + l
        if include_antigen:
            to_return = to_return + ag
        return to_return

    def interface_residues(self, threshold: float = 5.0):
        pass
        # TODO: implement this, we want to calculate the interface in the antigen and in the antibody according to residue distance < some threshold.


    def heavy_ca_coords(self) -> tuple[np.ndarray, np.ndarray]:
        return ca_coords(self.heavy_residues)

    def heavy_atom_coords(
        self,
        atom_names: Iterable[str] = ("N", "CA", "C", "O"),
    ) -> tuple[np.ndarray, np.ndarray]:
        return atom_coords(self.heavy_residues, atom_names=atom_names)

    def light_ca_coords(self) -> tuple[np.ndarray, np.ndarray]:
        return ca_coords(self.light_residues)

    def light_atom_coords(
        self,
        atom_names: Iterable[str] = ("N", "CA", "C", "O"),
    ) -> tuple[np.ndarray, np.ndarray]:
        return atom_coords(self.light_residues, atom_names=atom_names)

    def antigen_ca_coords(self) -> tuple[list[np.ndarray], list[np.ndarray]]:

        ag_ca_coords = []
        ag_ca_masks = []
        for aa_ag_chain in self.antigen_aa_residues:
            c, m = = ca_coords(aa_ag_chain)
            ag_ca_coords.append(c)
            ag_ca_masks.append(m)

        return ag_ca_coords, ag_ca_masks

    def antigen_atom_coords(
        self,
        atom_names: Iterable[str] = ("N", "CA", "C", "O"),
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:

        ag_atoms_coords = []
        ag_atoms_masks = []
        for aa_ag_chain in self.antigen_aa_residues:
            c, m = atom_coords(aa_ag_chain, atom_names=atom_names)
            ag_atoms_coords.append(c)
            ag_atoms_coords.append(m)

        return ag_atoms_coords, ag_atoms_masks

    def to_dict(self) -> dict[str, Any]:
        return dict(self.metadata)

    def __getitem__(self, key: str) -> Any:
        return self.metadata[key]
