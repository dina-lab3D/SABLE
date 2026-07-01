from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
from Bio.PDB import MMCIFParser
from Bio.PDB import PDBParser
from Bio import Align
from Bio.PDB.Residue import Residue
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model


import numpy as np
from .utils import safe_str


def seq_identity(seq_1: str, seq_2: str, aligner: Any = None):
    if not seq_1 or not seq_2:
        return 0
    if aligner is None:
        aligner = Align.PairwiseAligner()
    best_alignment = aligner.align(seq_1.upper(), seq_2.upper())[0]
    # alignment format is (aligned_a, aligned_b, score, start, end)
    aligned_a, aligned_b = best_alignment[:2]
    # Iterate over aligned sequences to collect matches
    matches = sum(1 for a, b in zip(aligned_a, aligned_b) if a == b)

    return (matches / min(len(seq_1), len(seq_2))) * 100


def edit_distance(seq_1: str, seq_2: str):
    if seq_1 == "":
        return len(seq_2)
    if seq_2 =="":
        return len(seq_1)
    aligner = Align.PairwiseAligner()
    return int(max(len(seq_1), len(seq_2)) - aligner.score(seq_1.upper(), seq_2.upper()))


def residue_distance(residue1, residue2):
    # TODO: implemet this but in a more effiecnt way if possible
    # min_distance = inf
    # for atom1 in residue1:
    #     for atom2 in residue2:
    #         distance = np.linalg.norm(atom1.coord - atom2.coord)
    #         if distance < min_distance:
    #             min_distance = distance
    # return min_distance
    pass


def is_aa(residue, modified=True):
    if isinstance(residue, Residue):
        residue = residue.resname
    pass
    # TODO: complete this function, check if residue or modified residue

def three_to_one(three_letter_code, modified=True):
    pass
    # TODO: complete this function


def get_missing_residues(pdb_path, only_aa=False):
    """
    returns a list of biopython Residue objects containing all the missing residues in the PDB file according to the
    REMARK 465 lines in the PDB
    :param pdb_path: the path to the pdb file (string)
    :return: dictionary of chain ID to list of biopython Residues with seg_id = "missing".
    """
    missing_dict = {}

    started_remark_465 = False
    with open(pdb_path, "r") as i_file:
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
                residue = Residue((hetatm, int(aa_num), aa_letter), aa, "missing")
                if chain in missing_dict:
                    missing_dict[chain].append(residue)
                else:
                    missing_dict[chain] = [residue]

            elif started_remark_465: # we finished with remark 465
                break

    return missing_dict


def get_full_residues(residues, missing_residues):
    """
    :param residues: list of biopython Residue objects that are experimentally solved in the PDB file or a chain Biopython object
    :param missing_residues: list of biopython Residue objects that are missing from the PDB file
    :return: a dataframe containing all the residues from the two list sorted by their position in the PDB ('pos' column)
    and their corresponding sequence ('seq' column) where missing residues are lower case.
    """
    if isinstance(residues, list):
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

    # go over all the residues in the pdb and store their PDB number, PDB letter (for Chothia numbering for example)
    df_dict = pd.DataFrame({"aa": residues + true_missing_res, "pos": [aa.id[1:] for aa in residues + true_missing_res]})

    # sort by index and by letter - now we have the missing residues in the right positions
    df_dict = df_dict.sort_values(by=["pos"], ignore_index=True)
    new_chain = Chain(parent.id)
    for aa in df_dict["aa"]:
        new_chain.add(aa)

    return new_chain

def load_biopython_structure(path: str | Path, include_missing_res=True):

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
    if include_missing_res:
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
    coords, mask = atom_coords(chain_obj, atom_names=("CA"))
    # TODO remove the redundant second dimension of coords and mask (it is 1) and return the result
    pass