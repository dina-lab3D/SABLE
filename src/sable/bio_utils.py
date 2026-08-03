from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
from Bio.PDB import MMCIFParser
from Bio.PDB import PDBParser
from Bio import Align
from Bio.PDB.Polypeptide import is_aa as biopython_is_aa
from Bio.PDB.Polypeptide import is_nucleic as biopython_is_nucleic
from Bio.PDB.Polypeptide import (
    nucleic_letters_3to1,
    nucleic_letters_3to1_extended,
    protein_letters_3to1,
    protein_letters_3to1_extended,
)
from Bio.PDB.Residue import Residue
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model


import numpy as np
import pandas as pd

from .utils import safe_str

NUCLEIC_PARENT_BASE = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "U": "U",
    "DA": "A",
    "DC": "C",
    "DG": "G",
    "DT": "T",
    "DU": "U",
    "ADE": "A",
    "CYT": "C",
    "GUA": "G",
    "THY": "T",
    "URA": "U",
    # Inosine and deoxyinosine are represented by their canonical parent purine.
    "I": "G",
    "DI": "G",
}


def seq_identity(seq_1: str, seq_2: str, aligner: Any = None) -> float:
    """Return global pairwise sequence identity as a percentage.

    Identity is computed over the aligned residue pairs and normalized by the
    shorter input sequence. Empty inputs return ``0.0``.
    """
    if not seq_1 or not seq_2:
        return 0.0
    if aligner is None:
        aligner = Align.PairwiseAligner()
        aligner.mode = "global"
    seq_1 = seq_1.upper()
    seq_2 = seq_2.upper()
    best_alignment = aligner.align(seq_1, seq_2)[0]
    matches = 0
    for (start_1, end_1), (start_2, end_2) in zip(*best_alignment.aligned):
        span = min(end_1 - start_1, end_2 - start_2)
        matches += sum(seq_1[start_1 + offset] == seq_2[start_2 + offset] for offset in range(span))
    return (matches / min(len(seq_1), len(seq_2))) * 100


def edit_distance(seq_1: str, seq_2: str) -> int:
    """Return the Levenshtein edit distance between two sequences."""
    if seq_1 == "":
        return len(seq_2)
    if seq_2 == "":
        return len(seq_1)
    previous = list(range(len(seq_2) + 1))
    for i, char_1 in enumerate(seq_1, start=1):
        current = [i]
        for j, char_2 in enumerate(seq_2, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_1.upper() != char_2.upper()),))
        previous = current
    return previous[-1]


def residue_distance(residue1, residue2) -> float:
    """Return the minimum atom-atom distance between two residues."""
    coords_1 = np.asarray([atom.coord for atom in residue1], dtype=np.float32)
    coords_2 = np.asarray([atom.coord for atom in residue2], dtype=np.float32)
    if coords_1.size == 0 or coords_2.size == 0:
        return float("inf")
    deltas = coords_1[:, None, :] - coords_2[None, :, :]
    squared_distances = np.sum(deltas * deltas, axis=-1)
    return float(np.sqrt(np.min(squared_distances)))


def is_aa(residue, modified=True) -> bool:
    """Return whether a residue or residue name is an amino acid.

    ATOM-style ``UNK`` residues are retained as unresolved protein positions.
    Synthetic missing ``UNK`` residues reconstructed from ``REMARK 465`` are
    also retained so they can be represented as lower-case ``x``.
    """
    if isinstance(residue, Residue):
        residue_name = safe_str(residue.resname).strip().upper()
        if residue_name == "UNK":
            hetero_flag = safe_str(residue.id[0]).strip()
            is_missing = safe_str(residue.get_segid()).strip().lower() == "missing"
            return not hetero_flag or is_missing
        return biopython_is_aa(residue, standard=not modified)

    residue_name = safe_str(residue).strip().upper()
    if not residue_name:
        return False
    return biopython_is_aa(residue_name, standard=not modified)


def _padded_nucleic_code(residue_name: str) -> str:
    """Return the three-character form used by Biopython nucleotide tables."""
    return residue_name if len(residue_name) >= 3 else residue_name.ljust(3)



def is_nucleic(residue, modified=True) -> bool:
    """Return whether a residue or residue name is a nucleic acid.

    Biopython's extended nucleotide definitions are used for modified CCD codes.
    Explicit parent-base aliases cover standard long names and inosine codes
    that are absent from Biopython's mapping.
    """
    residue_name = safe_str(
        residue.resname if isinstance(residue, Residue) else residue
    ).strip().upper()
    if not residue_name:
        return False
    if residue_name in NUCLEIC_PARENT_BASE:
        return True
    if isinstance(residue, Residue):
        return biopython_is_nucleic(residue, standard=not modified)
    return biopython_is_nucleic(
        _padded_nucleic_code(residue_name), standard=not modified
    )


def nucleic_to_one(residue_code, modified=True) -> str:
    """Convert a standard or modified nucleotide CCD code to one letter."""
    code = safe_str(residue_code).strip().upper()
    if not code:
        return "X"
    if code in NUCLEIC_PARENT_BASE:
        return NUCLEIC_PARENT_BASE[code]
    table = nucleic_letters_3to1_extended if modified else nucleic_letters_3to1
    padded = _padded_nucleic_code(code)
    return table.get(code, table.get(padded, "X"))


def three_to_one(three_letter_code, modified=True) -> str:
    """Convert an amino-acid or nucleotide residue code to one letter."""
    code = safe_str(three_letter_code).strip().upper()
    if not code:
        return "X"
    if len(code) == 1:
        return code
    if is_aa(code, modified=modified):
        table = protein_letters_3to1_extended if modified else protein_letters_3to1
        return table.get(code, "X")
    if is_nucleic(code, modified=modified):
        return nucleic_to_one(code, modified=modified)
    return "X"

def bio_residues_to_seq(residues) -> str:
    """Convert Biopython residues to a sequence-like antigen string.

    Amino-acid and nucleic-acid polymers are returned as one-letter sequences.
    Residues missing from the coordinates and reconstructed from REMARK 465 are
    represented in lower case. Non-polymer residues such as haptens and
    carbohydrates are returned as CCD residue names separated by ``-``.
    """
    residues = list(residues or [])
    if not residues:
        return ""

    tokens = []
    polymer_only = True

    for residue in residues:
        residue_name = safe_str(getattr(residue, "resname", residue)).strip().upper()

        if is_aa(residue, modified=True):
            token = three_to_one(residue_name, modified=True)
        elif is_nucleic(residue, modified=True):
            token = nucleic_to_one(residue_name, modified=True)
        else:
            polymer_only = False
            tokens.append(residue_name or "UNK")
            continue

        if (
            isinstance(residue, Residue)
            and safe_str(residue.get_segid()).strip().lower() == "missing"
        ):
            token = token.lower()
        tokens.append(token)

    return "".join(tokens) if polymer_only else "-".join(tokens)


def all_atom_coords(residues: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened coordinates for every atom in a residue iterable."""
    coords = []
    for residue in residues or []:
        for atom in residue:
            coords.append(atom.coord.astype(np.float32))
    if not coords:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=bool)
    return np.stack(coords, axis=0), np.ones(len(coords), dtype=bool)


def residue_centroid_coords(residues: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return one centroid coordinate per residue and a residue-present mask."""
    coords = []
    masks = []
    for residue in residues or []:
        atom_coords_for_residue = [atom.coord.astype(np.float32) for atom in residue]
        if atom_coords_for_residue:
            coords.append(np.mean(np.stack(atom_coords_for_residue, axis=0), axis=0))
            masks.append(True)
        else:
            coords.append(np.zeros(3, dtype=np.float32))
            masks.append(False)
    if not coords:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=bool)
    return np.stack(coords, axis=0), np.asarray(masks, dtype=bool)


def get_missing_residues(pdb_path, only_aa=False):
    """Return missing residues described by PDB ``REMARK 465`` records.

    Parameters
    ----------
    pdb_path:
        Path to a PDB file.
    only_aa:
        If true, ignore missing non-amino-acid residues.

    Returns
    -------
    dict[str, list[Residue]]
        Mapping of chain ID to synthetic Biopython residues with
        ``seg_id="missing"``.
    """
    missing_dict = {}

    started_remark_465 = False
    with open(pdb_path, "r", encoding="utf-8") as i_file:
        for line in i_file:

            # check if we arrived to the list of missing residues
            if line.startswith("REMARK 465") and line[22:26].strip("+- ").isdigit():

                started_remark_465 = True
                aa, chain, aa_num, aa_letter = line[15:18], line[19], line[22:26], line[26]
                hetatm = " "
                if not is_aa(aa):  # not an amino acid
                    if only_aa:
                        continue
                    hetatm = f"H_{aa}"
                residue = Residue((hetatm, int(aa_num), aa_letter.strip() or " "), aa.strip(), "missing")
                if chain in missing_dict:
                    missing_dict[chain].append(residue)
                else:
                    missing_dict[chain] = [residue]

            elif started_remark_465: # we finished with remark 465
                break

    return missing_dict


def get_full_residues(residues, missing_residues):
    """Return a chain with solved residues and missing residues in PDB order.

    ``missing_residues`` should come from :func:`get_missing_residues`.
    """
    if isinstance(residues, list):
        if not residues:
            raise ValueError("Cannot merge missing residues into an empty residue list.")
        parent = residues[0].get_parent()
    else:
        parent = residues
        residues = list(residues.get_residues())

    true_missing_res = []
    missing_ids = set()
    for aa in missing_residues:
        if not parent.has_id(aa.id) and aa.id not in missing_ids:
            true_missing_res.append(aa)
            missing_ids.add(aa.id)

    for aa in residues:
        aa.detach_parent()

    df_dict = pd.DataFrame({"aa": residues + true_missing_res, "pos": [aa.id[1:] for aa in residues + true_missing_res]})

    # sort by index and by letter - now we have the missing residues in the right positions
    df_dict = df_dict.sort_values(by=["pos"], ignore_index=True)
    new_chain = Chain(parent.id)
    for aa in df_dict["aa"]:
        new_chain.add(aa)

    return new_chain

def load_biopython_structure(path: str | Path, include_missing_res=True):
    """Load the first model from a PDB/mmCIF file with optional missing residues."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True)
    else:

        parser = PDBParser(QUIET=True)

    structure = parser.get_structure(path.stem, str(path))[0]

    # get all the missing amino acids information
    if include_missing_res and suffix not in {".cif", ".mmcif"}:
        residues = {chain.id: chain for chain in structure}
        structure_id = structure.id
        for chain in structure:
            chain.detach_parent()
        # Add the missing residues in the correct order
        missing_residues = get_missing_residues(path, only_aa=False)
        for chain_id in missing_residues.keys():
            if chain_id in residues:
                residues[chain_id] = get_full_residues(residues[chain_id], missing_residues[chain_id])
        # Now we add the chains back to the structure, which includes missing residues
        structure = Model(structure.id)
        for chain in residues.values():
            structure.add(chain)


    return structure



def atom_coords(
    chain_obj: Any,
    atom_names: Iterable[str] = ("N", "CA", "C", "O"),
) -> tuple[np.ndarray, np.ndarray]:
    """Return atom coordinates and an atom-present mask for a residue iterable."""

    names = list(atom_names)
    coords = []
    masks = []

    if (not chain_obj):
        return np.zeros((0, len(names), 3), dtype=np.float32), np.zeros((0, len(names)), dtype=bool)

    for residue in chain_obj:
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


def ca_coords(chain_obj: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return CA coordinates and a per-residue CA-present mask."""
    coords, mask = atom_coords(chain_obj, atom_names=("CA",))
    return coords[:, 0, :], mask[:, 0]
