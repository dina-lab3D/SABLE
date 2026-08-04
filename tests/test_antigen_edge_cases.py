import numpy as np
import pytest
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue

from sable.antibody import Antibody
from sable.bio_utils import bio_residues_to_seq
from sable.utils import safe_aligned_str_list


ONE_TO_THREE = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "S": "SER",
}


def _residue(name, index, *, hetero=False, segid=""):
    hetero_flag = f"H_{name}" if hetero else " "
    residue = Residue((hetero_flag, index, " "), name, segid)
    if segid != "missing":
        residue.add(
            Atom(
                "CA",
                np.asarray([float(index), 0.0, 0.0], dtype=np.float32),
                0.0,
                1.0,
                " ",
                "CA",
                index,
                element="C",
            )
        )
    return residue


def _model_with_chain(chain_id, sequence, *, hapten=None):
    model = Model(0)
    chain = Chain(chain_id)
    for index, letter in enumerate(sequence, start=1):
        chain.add(_residue(ONE_TO_THREE[letter], index))
    if hapten is not None:
        chain.add(_residue(hapten, 1000, hetero=True))
    model.add(chain)
    return model


def _shared_chain_antibody(full_sequence, h_sequence, l_sequence, *, hapten=None):
    antibody = Antibody(
        metadata={
            "entry_id": "shared_chain",
            "H_chain_id": "A",
            "L_chain_id": "A",
            "H_sequence": h_sequence,
            "L_sequence": l_sequence,
            "has_antigen": bool(hapten),
            "antigen_chain_id": "A" if hapten else "",
            "antigen_type": "Hapten" if hapten else "",
            "antigen_het_name": hapten or "",
            "antigen_sequence": hapten or "",
        },
        root=".",
    )
    antibody._structure = _model_with_chain("A", full_sequence, hapten=hapten)
    return antibody


def test_missing_polymer_residues_are_lowercase():
    residues = [
        _residue("GLY", 1),
        _residue("ALA", 2, segid="missing"),
        _residue("SER", 3),
    ]
    assert bio_residues_to_seq(residues) == "GaS"


def test_unknown_protein_residues_are_retained():
    assert bio_residues_to_seq([_residue("UNK", 1)]) == "X"
    assert bio_residues_to_seq([_residue("UNK", 1, segid="missing")]) == "x"


def test_modified_nucleotides_use_parent_bases():
    assert bio_residues_to_seq([_residue("GDP", 1, hetero=True)]) == "G"
    assert bio_residues_to_seq([_residue("DI", 1, hetero=True)]) == "G"
    assert bio_residues_to_seq(
        [_residue("64T", 1, hetero=True), _residue("5PY", 2, hetero=True)]
    ) == "TT"


def test_aligned_metadata_preserves_empty_positions():
    assert safe_aligned_str_list("|NAG") == ["", "NAG"]


def test_mismatched_aligned_metadata_raises():
    antibody = Antibody(
        metadata={
            "entry_id": "bad_alignment",
            "antigen_chain_id": "A|B",
            "antigen_type": "protein",
        },
        root=".",
    )
    with pytest.raises(ValueError, match="antigen_type has 1 values"):
        _ = antibody.antigen_types


@pytest.mark.parametrize(
    "full_sequence",
    [
        "ACDGGGEFH",
        "EFHGGGACD",
    ],
)
def test_shared_chain_scfv_domains_are_separated(full_sequence):
    antibody = _shared_chain_antibody(full_sequence, "ACD", "EFH")
    assert bio_residues_to_seq(antibody.heavy_residues) == "ACD"
    assert bio_residues_to_seq(antibody.light_residues) == "EFH"
    assert antibody.heavy_residues != antibody.light_residues


def test_metadata_antigen_sequence_is_direct_and_residue_reconstruction_is_preserved():
    antibody = _shared_chain_antibody("ACDGGGEFH", "ACD", "EFH", hapten="5CT")
    assert antibody.antigen_sequence == "5CT"
    assert antibody.antigen_sequences == ["5CT"]
    assert antibody.antigen_sequence_from_residues() == "5CT"
    assert antibody.antigen_sequences_from_residues() == ["5CT"]
    assert bio_residues_to_seq(antibody.heavy_residues) == "ACD"
    assert bio_residues_to_seq(antibody.light_residues) == "EFH"


def test_antigen_het_name_is_not_used_as_a_sequence_fallback():
    antibody = Antibody(
        metadata={
            "entry_id": "missing_antigen",
            "H_chain_id": "A",
            "L_chain_id": "",
            "H_sequence": "ACD",
            "L_sequence": "",
            "has_antigen": True,
            "antigen_chain_id": "B",
            "antigen_type": "Hapten",
            "antigen_het_name": "HEP",
            "antigen_sequence": "",
        },
        root=".",
    )
    antibody._structure = _model_with_chain("A", "ACD")
    assert antibody.antigen_residues == [[]]
    assert antibody.antigen_sequences == [""]
    assert antibody.antigen_sequences_from_residues() == [""]
