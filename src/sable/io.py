from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .utils import safe_str


def load_biopython_structure(path: str | Path, structure_id: str | None = None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        from Bio.PDB import MMCIFParser

        parser = MMCIFParser(QUIET=True)
    else:
        from Bio.PDB import PDBParser

        parser = PDBParser(QUIET=True)
    return parser.get_structure(structure_id or path.stem, str(path))


def first_model(structure: Any):
    return next(structure.get_models())


def chain_residues(structure: Any, chain_ids: Iterable[str] | None = None):
    selected = set(chain_ids) if chain_ids is not None else None
    for chain in first_model(structure):
        if selected is not None and chain.id not in selected:
            continue
        for residue in chain:
            yield chain.id, residue


def ca_coords(structure: Any, chain_ids: Iterable[str] | None = None) -> np.ndarray:
    coords = []
    for _, residue in chain_residues(structure, chain_ids=chain_ids):
        if "CA" in residue:
            coords.append(residue["CA"].coord.astype(np.float32))
    if not coords:
        return np.zeros((0, 3), dtype=np.float32)
    return np.stack(coords, axis=0)


def atom_coords(
    structure: Any,
    chain_ids: Iterable[str] | None = None,
    atom_names: Iterable[str] = ("N", "CA", "C", "O"),
) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed atom coordinates and mask with shape [residues, atoms, 3]."""
    names = list(atom_names)
    coords = []
    masks = []
    for _, residue in chain_residues(structure, chain_ids=chain_ids):
        residue_coords = []
        residue_mask = []
        for name in names:
            if name in residue:
                residue_coords.append(residue[name].coord.astype(np.float32))
                residue_mask.append(True)
            else:
                residue_coords.append(np.zeros(3, dtype=np.float32))
                residue_mask.append(False)
        coords.append(np.stack(residue_coords, axis=0))
        masks.append(np.asarray(residue_mask, dtype=bool))
    if not coords:
        return np.zeros((0, len(names), 3), dtype=np.float32), np.zeros((0, len(names)), dtype=bool)
    return np.stack(coords, axis=0), np.stack(masks, axis=0)


def chain_ids_from_metadata(meta: dict[str, Any], include_antigen: bool = False) -> list[str]:
    ids: list[str] = []
    for key in ("H_chain_id", "L_chain_id"):
        value = safe_str(meta.get(key))
        if value:
            ids.append(value)
    if include_antigen:
        raw = safe_str(meta.get("antigen_chain_id"))
        if raw:
            for part in raw.replace("|", ",").split(","):
                part = part.strip()
                if part:
                    ids.append(part)
    return ids
