from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
from Bio.PDB import MMCIFParser
from Bio.PDB import PDBParser
from Bio import Align
from Bio.PDB.Polypeptide import is_aa as biopython_is_aa
from Bio.PDB.Polypeptide import is_nucleic as biopython_is_nucleic
from Bio.PDB.Polypeptide import protein_letters_3to1, protein_letters_3to1_extended, nucleic_letters_3to1, nucleic_letters_3to1_extended
from Bio.PDB.Residue import Residue
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model


import numpy as np
import pandas as pd

from .utils import safe_str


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

    When ``modified`` is true, Biopython's extended amino-acid table is used so
    common modified residues are treated as amino-acid residues.
    """
    if isinstance(residue, Residue):
        return biopython_is_aa(residue, standard=not modified)
    residue_name = safe_str(residue).strip().upper()
    if not residue_name:
        return False
    return biopython_is_aa(residue_name, standard=not modified)

def is_nucleic(residue, modified=True) -> bool:
    """Return whether a residue or residue name is a nucleic acid.

    When ``modified`` is true, Biopython's extended nucleic acid table is used so
    common modified residues are treated as nucleic acid residues.
    """
    if isinstance(residue, Residue):
        return biopython_is_nucleic(residue, standard=not modified)
    residue_name = safe_str(residue).strip().upper()
    if not residue_name:
        return False
    return biopython_is_nucleic(residue_name, standard=not modified)


def three_to_one(three_letter_code, modified=True) -> str:
    """Convert a three-letter amino-acid code to a one-letter code.

    Unknown residues return ``"X"``. Modified amino acids are converted when
    Biopython provides an extended-table mapping and ``modified`` is true.
    """
    code = safe_str(three_letter_code).strip().upper()
    if not code:
        return "X"
    if len(code) == 1:
        return code
    if is_aa(code, modified=modified):
        table = protein_letters_3to1_extended if modified else protein_letters_3to1
    elif is_nucleic(code, modified=modified):
        table = nucleic_letters_3to1_extended if modified else nucleic_letters_3to1
    else:
        return "X"
    return table.get(code, "X")


def bio_residues_to_seq(residues) -> str:
    # TODO: add option to get the antigen sequences
    pass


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
