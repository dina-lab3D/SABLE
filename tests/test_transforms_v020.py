import numpy as np
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue

from sable.antibody import Antibody
from sable.transforms import ToCACoords


def _residue(name, index, coord=None, segid=""):
    residue = Residue((" ", index, " "), name, segid)
    if coord is not None:
        residue.add(
            Atom(
                "CA",
                np.asarray(coord, dtype=np.float32),
                0.0,
                1.0,
                " ",
                "CA",
                index,
                element="C",
            )
        )
    return residue


def test_transform_uses_metadata_sequences_scores_and_metadata_indexed_coordinates():
    model = Model(0)
    heavy = Chain("H")
    heavy.add(_residue("ALA", 1, (0, 0, 0)))
    heavy.add(_residue("CYS", 2, None, segid="missing"))
    heavy.add(_residue("ASP", 3, (2, 0, 0)))
    model.add(heavy)
    antigen = Chain("A")
    antigen.add(_residue("ALA", 1, (0, 2, 0)))
    model.add(antigen)

    antibody = Antibody(
        {
            "entry_id": "x",
            "split": "train",
            "synthetic": True,
            "non_redundant": False,
            "H_chain_id": "H",
            "L_chain_id": "",
            "H_sequence": "AcD",
            "L_sequence": "",
            "antigen_chain_id": "A",
            "antigen_type": "protein",
            "antigen_sequence": "A",
            "antigen_ptm": 0.9,
            "antigen_iptm": 0.8,
            "antigen_min_pae": 2.0,
        },
        root=".",
    )
    antibody._structure = model
    sample = ToCACoords(include_antigen=True, return_numpy=True)(antibody)
    assert sample["h_coords"].shape == (3, 3)
    assert sample["h_mask"].tolist() == [True, False, True]
    assert sample["ag_sequences"] == ["A"]
    assert sample["antigen_sequence"] == "A"
    assert sample["antigen_iptm"] == 0.8
