from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .constants import REGIONS
from .io import atom_coords, ca_coords, chain_ids_from_metadata, load_biopython_structure
from .utils import parse_index_tuple, safe_str


@dataclass
class Antibody:
    """A single SABLE antibody entry.

    The object stores one metadata row and resolves the corresponding processed
    PDB/mmCIF file inside a SABLE release tree. Coordinates are loaded lazily.
    """

    metadata: dict[str, Any]
    root: str | Path
    _structure: Any = field(default=None, init=False, repr=False)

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
        return bool(self.metadata.get("synthetic")) if self.metadata.get("synthetic") is not None else False

    @property
    def is_non_redundant(self) -> bool:
        return bool(self.metadata.get("non_redundant")) if self.metadata.get("non_redundant") is not None else False

    @property
    def redundancy_cluster(self) -> str:
        return safe_str(self.metadata.get("redundancy_cluster"))

    @property
    def heavy_chain_id(self) -> str:
        return safe_str(self.metadata.get("H_chain_id"))

    @property
    def light_chain_id(self) -> str:
        return safe_str(self.metadata.get("L_chain_id"))

    @property
    def antigen_chain_ids(self) -> list[str]:
        raw = safe_str(self.metadata.get("antigen_chain_id"))
        if not raw:
            return []
        return [x.strip() for x in raw.replace("|", ",").split(",") if x.strip()]

    @property
    def heavy_sequence(self) -> str:
        return safe_str(self.metadata.get("H_sequence"))

    @property
    def light_sequence(self) -> str:
        return safe_str(self.metadata.get("L_sequence"))

    @property
    def antigen_sequence(self) -> str:
        return safe_str(self.metadata.get("antigen_sequence"))

    def region_sequence(self, chain: str, region: str) -> str:
        chain = chain.upper()
        region = region.upper()
        if chain not in {"H", "L"}:
            raise ValueError("chain must be 'H' or 'L'")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        return safe_str(self.metadata.get(f"{chain}_{region}_sequence"))

    def region_indices(self, chain: str, region: str) -> tuple[int, int] | None:
        chain = chain.upper()
        region = region.upper()
        if chain not in {"H", "L"}:
            raise ValueError("chain must be 'H' or 'L'")
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        return parse_index_tuple(self.metadata.get(f"{chain}_{region}_indices"))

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
            self._structure = load_biopython_structure(self.structure_path, self.entry_id)
        return self._structure

    def chain_ids(self, include_antigen: bool = False) -> list[str]:
        return chain_ids_from_metadata(self.metadata, include_antigen=include_antigen)

    def ca_coords(self, chains: Iterable[str] | None = None, include_antigen: bool = False) -> np.ndarray:
        chain_ids = list(chains) if chains is not None else self.chain_ids(include_antigen=include_antigen)
        return ca_coords(self.load_structure(), chain_ids=chain_ids)

    def atom_coords(
        self,
        chains: Iterable[str] | None = None,
        atom_names: Iterable[str] = ("N", "CA", "C", "O"),
        include_antigen: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        chain_ids = list(chains) if chains is not None else self.chain_ids(include_antigen=include_antigen)
        return atom_coords(self.load_structure(), chain_ids=chain_ids, atom_names=atom_names)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.metadata)

    def __getitem__(self, key: str) -> Any:
        return self.metadata[key]
