import numpy as np
from Bio.PDB.Atom import Atom
from Bio.PDB.Residue import Residue

from sable.bio_utils import all_atom_coords, bio_residues_to_seq, residue_centroid_coords


def _residue(name: str, coords: list[tuple[float, float, float]]) -> Residue:
    residue = Residue(("H_" + name, 1, " "), name, "")
    for i, coord in enumerate(coords, start=1):
        atom_name = f"C{i}"
        residue.add(
            Atom(
                atom_name,
                np.asarray(coord, dtype=np.float32),
                0.0,
                1.0,
                " ",
                atom_name,
                i,
                element="C",
            )
        )
    return residue


def test_bio_residues_to_seq_uses_ccd_codes_for_non_polymers():
    residues = [_residue("NAG", [(0.0, 0.0, 0.0)]), _residue("BMA", [(1.0, 0.0, 0.0)])]

    assert bio_residues_to_seq(residues) == "NAG-BMA"


def test_non_polymer_coordinate_helpers():
    residues = [
        _residue("NAG", [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)]),
        _residue("BMA", [(0.0, 2.0, 0.0)]),
    ]

    atom_coords, atom_mask = all_atom_coords(residues)
    centroid_coords, centroid_mask = residue_centroid_coords(residues)

    assert atom_coords.shape == (3, 3)
    assert atom_mask.tolist() == [True, True, True]
    assert centroid_coords.shape == (2, 3)
    assert centroid_mask.tolist() == [True, True]
    assert np.allclose(centroid_coords[0], [1.0, 0.0, 0.0])
