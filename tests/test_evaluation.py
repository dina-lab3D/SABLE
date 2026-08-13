from pathlib import Path
import importlib

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue

from sable.antibody import Antibody
from sable.dockq import (
    antigen_sequence_assignments,
    official_dockq,
    sequence_alignment_pairs,
)
from sable.evaluation import (
    aligned_rmsd,
    antibody_chain_aligned_rmsd,
    cdr_rmsd_after_framework_alignment,
    dockq_score,
    kabsch_align,
    rmsd,
    sequence_recovery,
)


AA3 = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "X": "UNK",
}


def _residue(letter: str, index: int, coordinate) -> Residue:
    residue = Residue((" ", index, " "), AA3[letter], "")
    residue.add(
        Atom(
            "CA",
            np.asarray(coordinate, dtype=np.float32),
            0.0,
            1.0,
            " ",
            "CA",
            index,
            element="C",
        )
    )
    return residue


def _model(chains: dict[str, tuple[str, np.ndarray]]) -> Model:
    model = Model(0)
    serial = 1
    for chain_id, (sequence, coordinates) in chains.items():
        chain = Chain(chain_id)
        for letter, coordinate in zip(sequence, coordinates):
            chain.add(_residue(letter, serial, coordinate))
            serial += 1
        model.add(chain)
    return model


def _antibody(model: Model, *, h_sequence: str, antigen_sequence: str = "") -> Antibody:
    metadata = {
        "entry_id": "example",
        "H_chain_id": "H",
        "L_chain_id": "",
        "H_sequence": h_sequence,
        "L_sequence": "",
        "H_FR1_indices": (0, 2),
        "H_CDR1_indices": (2, 3),
        "H_FR2_indices": (3, 4),
        "H_CDR2_indices": (4, 5),
        "H_FR3_indices": (5, 7),
        "H_CDR3_indices": (7, 8),
        "H_FR4_indices": (8, 9),
        "has_antigen": bool(antigen_sequence),
        "antigen_chain_id": "A" if antigen_sequence else "",
        "antigen_type": "protein" if antigen_sequence else "",
        "antigen_sequence": antigen_sequence,
        "antigen_het_name": "",
    }
    antibody = Antibody(metadata, root=".")
    antibody._structure = model
    return antibody


def _antibody_with_antigens(
    model: Model,
    *,
    h_sequence: str,
    antigen_chain_ids: list[str],
    antigen_sequences: list[str],
    antigen_types: list[str] | None = None,
) -> Antibody:
    assert len(antigen_chain_ids) == len(antigen_sequences)
    if antigen_types is None:
        antigen_types = ["protein"] * len(antigen_chain_ids)
    assert len(antigen_chain_ids) == len(antigen_types)
    metadata = {
        "entry_id": "multichain",
        "H_chain_id": "H",
        "L_chain_id": "",
        "H_sequence": h_sequence,
        "L_sequence": "",
        "H_FR1_indices": (0, 1),
        "H_CDR1_indices": (1, 2),
        "H_FR2_indices": (2, 3),
        "H_CDR2_indices": (3, 4),
        "H_FR3_indices": (0, 2),
        "H_CDR3_indices": (2, 3),
        "H_FR4_indices": (3, 4),
        "has_antigen": bool(antigen_chain_ids),
        "antigen_chain_id": "|".join(antigen_chain_ids),
        "antigen_type": "|".join(antigen_types),
        "antigen_sequence": "|".join(antigen_sequences),
        "antigen_het_name": "",
    }
    antibody = Antibody(metadata, root=".")
    antibody._structure = model
    return antibody


def _fake_coordinate_sensitive_dockq(monkeypatch):
    """Patch DockQ so the selected ligand-chain ordering controls the score."""
    observed: list[dict[str, str]] = []

    def fake_load_pdb(path):
        return PDBParser(QUIET=True).get_structure(Path(path).stem, path)[0]

    def fake_run_all(model, native, chain_map, capri_peptide=False):
        observed.append(dict(chain_map))
        native_ligand, model_ligand = list(chain_map.items())[-1]
        native_coords = np.asarray(
            [residue["CA"].coord for residue in native[native_ligand] if "CA" in residue],
            dtype=np.float64,
        )
        model_coords = np.asarray(
            [residue["CA"].coord for residue in model[model_ligand] if "CA" in residue],
            dtype=np.float64,
        )
        assert native_coords.shape == model_coords.shape
        differences = native_coords - model_coords
        ligand_rmsd = float(np.sqrt(np.mean(np.sum(differences * differences, axis=1))))
        score = 1.0 / (1.0 + ligand_rmsd)
        return {
            (native_ligand, "interface"): {
                "DockQ": score,
                "iRMSD": ligand_rmsd,
                "LRMSD": ligand_rmsd,
                "fnat": score,
            }
        }, None

    dockq_module = importlib.import_module("sable.dockq")
    monkeypatch.setattr(
        dockq_module, "_import_dockq", lambda _path=None: (fake_load_pdb, fake_run_all)
    )
    return observed


def test_aligned_rmsd_removes_rigid_transform():
    reference = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    prediction = reference @ rotation + np.array([3.0, -2.0, 1.0])

    assert rmsd(reference, prediction) > 1.0
    assert aligned_rmsd(reference, prediction) < 1e-10
    assert kabsch_align(reference, prediction).n_aligned == len(reference)


def test_sequence_mapped_chain_rmsd_ignores_prediction_insertion():
    sequence = "ACDEFGHIK"
    reference_coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [2.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
        ]
    )
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    translation = np.array([4.0, -3.0, 2.0])
    transformed = reference_coordinates @ rotation + translation
    prediction_coordinates = np.insert(transformed, 2, [50.0, 50.0, 50.0], axis=0)

    reference = _antibody(_model({"H": (sequence, reference_coordinates)}), h_sequence=sequence)
    prediction = _antibody(
        _model({"H": ("ACXDEFGHIK", prediction_coordinates)}),
        h_sequence=sequence,
    )

    assert antibody_chain_aligned_rmsd(reference, prediction, "H") < 1e-6


def test_framework_aligned_cdr_rmsd_matches_figure5_convention():
    sequence = "ACDEFGHIK"
    reference_coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [2.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
        ]
    )
    prediction_coordinates = reference_coordinates.copy()
    prediction_coordinates[7] += np.array([0.0, 0.0, 2.0])

    reference = _antibody(_model({"H": (sequence, reference_coordinates)}), h_sequence=sequence)
    prediction = _antibody(_model({"H": (sequence, prediction_coordinates)}), h_sequence=sequence)

    assert np.isclose(
        cdr_rmsd_after_framework_alignment(reference, prediction, chain="H", cdr=3),
        2.0,
        atol=1e-6,
    )


def test_dockq_uses_residue_paired_merged_official_workflow(monkeypatch):
    h_sequence = "ACDE"
    antigen_sequence = "FGH"
    heavy_coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    antigen_coordinates = np.array(
        [[2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0]]
    )
    reference = _antibody(
        _model({"H": (h_sequence, heavy_coordinates), "A": (antigen_sequence, antigen_coordinates)}),
        h_sequence=h_sequence,
        antigen_sequence=antigen_sequence,
    )
    prediction = _antibody(
        _model({"H": (h_sequence, heavy_coordinates + 5.0), "A": (antigen_sequence, antigen_coordinates + 5.0)}),
        h_sequence=h_sequence,
        antigen_sequence=antigen_sequence,
    )

    observed = {}

    def fake_load_pdb(path):
        return PDBParser(QUIET=True).get_structure(Path(path).stem, path)[0]

    def fake_run_all(model, native, chain_map, capri_peptide=False):
        observed["chain_map"] = dict(chain_map)
        observed["model_chains"] = [chain.id for chain in model]
        observed["native_chains"] = [chain.id for chain in native]
        observed["capri_peptide"] = bool(capri_peptide)
        return {("receptor", "ligand"): {"DockQ": 0.75, "iRMSD": 1.2, "LRMSD": 2.3, "fnat": 0.8}}, None

    dockq_module = importlib.import_module("sable.dockq")
    monkeypatch.setattr(
        dockq_module, "_import_dockq", lambda _path=None: (fake_load_pdb, fake_run_all)
    )
    result = official_dockq(reference, prediction)

    assert result["dockq"] == 0.75
    assert result["dockq_irmsd"] == 1.2
    assert result["dockq_lrmsd"] == 2.3
    assert result["dockq_fnat"] == 0.8
    assert len(result["dockq_pairing_records"]) == 2
    assert observed["chain_map"] == {"A": "A", "B": "B"}
    assert observed["capri_peptide"] is False


def test_dockq_automatically_uses_capri_peptide_and_allows_override(monkeypatch):
    h_sequence = "ACDE"
    antigen_sequence = "FGH"
    heavy_coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    antigen_coordinates = np.array(
        [[2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0]]
    )
    reference = _antibody_with_antigens(
        _model({"H": (h_sequence, heavy_coordinates), "A": (antigen_sequence, antigen_coordinates)}),
        h_sequence=h_sequence,
        antigen_chain_ids=["A"],
        antigen_sequences=[antigen_sequence],
        antigen_types=["peptide"],
    )
    prediction = _antibody_with_antigens(
        _model({"H": (h_sequence, heavy_coordinates), "X": (antigen_sequence, antigen_coordinates)}),
        h_sequence=h_sequence,
        antigen_chain_ids=["X"],
        antigen_sequences=[antigen_sequence],
        antigen_types=["peptide"],
    )
    observed: list[bool] = []

    def fake_load_pdb(path):
        return PDBParser(QUIET=True).get_structure(Path(path).stem, path)[0]

    def fake_run_all(model, native, chain_map, capri_peptide=False):
        observed.append(bool(capri_peptide))
        return {("receptor", "ligand"): {"DockQ": 0.8, "iRMSD": 1.0, "LRMSD": 2.0, "fnat": 0.9}}, None

    dockq_module = importlib.import_module("sable.dockq")
    monkeypatch.setattr(
        dockq_module, "_import_dockq", lambda _path=None: (fake_load_pdb, fake_run_all)
    )

    automatic = official_dockq(reference, prediction)
    assert automatic["dockq_capri_peptide"] is True
    assert observed == [True]

    observed.clear()
    overridden = official_dockq(reference, prediction, capri_peptide=False)
    assert overridden["dockq_capri_peptide"] is False
    assert observed == [False]


def test_dockq_automatically_selects_highest_scoring_symmetric_antigen_permutation(monkeypatch):
    h_sequence = "ACDE"
    antigen_sequence = "FGH"
    heavy_coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    antigen_a = np.array(
        [[5.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]]
    )
    antigen_b = antigen_a + np.array([20.0, 0.0, 0.0])

    reference = _antibody_with_antigens(
        _model(
            {
                "H": (h_sequence, heavy_coordinates),
                "A": (antigen_sequence, antigen_a),
                "B": (antigen_sequence, antigen_b),
            }
        ),
        h_sequence=h_sequence,
        antigen_chain_ids=["A", "B"],
        antigen_sequences=[antigen_sequence, antigen_sequence],
    )
    prediction = _antibody_with_antigens(
        _model(
            {
                "H": (h_sequence, heavy_coordinates),
                "X": (antigen_sequence, antigen_b),
                "Y": (antigen_sequence, antigen_a),
            }
        ),
        h_sequence=h_sequence,
        antigen_chain_ids=["X", "Y"],
        antigen_sequences=[antigen_sequence, antigen_sequence],
    )
    observed = _fake_coordinate_sensitive_dockq(monkeypatch)

    assignments = antigen_sequence_assignments(reference, prediction)
    assert len(assignments["assignments"]) == 2
    assert not assignments["truncated"]

    result = official_dockq(reference, prediction)
    assert result["dockq_antigen_mapping_method"] == "exhaustive_dockq_permutation_search"
    assert result["dockq_antigen_mapping"] == {0: 1, 1: 0}
    assert result["dockq_antigen_chain_mapping"] == {"A": "Y", "B": "X"}
    assert result["dockq_antigen_mapping_candidate_count"] == 2
    assert result["dockq_antigen_mapping_candidates_tested"] == 2
    assert np.isclose(result["dockq"], 1.0)
    assert len(observed) == 2

    explicitly_wrong = official_dockq(
        reference,
        prediction,
        antigen_mapping={0: 0, 1: 1},
    )
    assert explicitly_wrong["dockq_antigen_mapping_method"] == "explicit_mapping"
    assert explicitly_wrong["dockq_antigen_mapping"] == {0: 0, 1: 1}
    assert explicitly_wrong["dockq"] < result["dockq"]


def test_dockq_uses_sequence_assignment_when_antigen_metadata_order_differs(monkeypatch):
    h_sequence = "ACDE"
    sequence_a = "FGH"
    sequence_b = "IKD"
    heavy_coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    antigen_a = np.array(
        [[5.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, 0.0, 1.0]]
    )
    antigen_b = antigen_a + np.array([20.0, 0.0, 0.0])
    reference = _antibody_with_antigens(
        _model(
            {
                "H": (h_sequence, heavy_coordinates),
                "A": (sequence_a, antigen_a),
                "B": (sequence_b, antigen_b),
            }
        ),
        h_sequence=h_sequence,
        antigen_chain_ids=["A", "B"],
        antigen_sequences=[sequence_a, sequence_b],
    )
    prediction = _antibody_with_antigens(
        _model(
            {
                "H": (h_sequence, heavy_coordinates),
                "X": (sequence_b, antigen_b),
                "Y": (sequence_a, antigen_a),
            }
        ),
        h_sequence=h_sequence,
        antigen_chain_ids=["X", "Y"],
        antigen_sequences=[sequence_b, sequence_a],
    )
    _fake_coordinate_sensitive_dockq(monkeypatch)

    result = official_dockq(reference, prediction)
    assert result["dockq_antigen_mapping_method"] == "unique_sequence_mapping"
    assert result["dockq_antigen_mapping"] == {0: 1, 1: 0}
    assert result["dockq_antigen_chain_mapping"] == {"A": "Y", "B": "X"}
    assert np.isclose(result["dockq"], 1.0)


def test_dockq_large_symmetric_antigen_set_uses_geometry_fallback(monkeypatch):
    h_sequence = "ACDE"
    antigen_sequence = "FGH"
    heavy_coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    native_antigen_ids = ["A", "B", "C", "D", "E", "F"]
    model_antigen_ids = ["P", "Q", "R", "S", "T", "U"]
    antigen_coordinates = [
        np.array(
            [
                [5.0 + 15.0 * index, 0.0, 0.0],
                [5.0 + 15.0 * index, 1.0, 0.0],
                [5.0 + 15.0 * index, 0.0, 1.0],
            ]
        )
        for index in range(6)
    ]
    reference_chains = {"H": (h_sequence, heavy_coordinates)}
    prediction_chains = {"H": (h_sequence, heavy_coordinates)}
    for chain_id, coordinates in zip(native_antigen_ids, antigen_coordinates):
        reference_chains[chain_id] = (antigen_sequence, coordinates)
    for chain_id, coordinates in zip(model_antigen_ids, reversed(antigen_coordinates)):
        prediction_chains[chain_id] = (antigen_sequence, coordinates)

    reference = _antibody_with_antigens(
        _model(reference_chains),
        h_sequence=h_sequence,
        antigen_chain_ids=native_antigen_ids,
        antigen_sequences=[antigen_sequence] * 6,
    )
    prediction = _antibody_with_antigens(
        _model(prediction_chains),
        h_sequence=h_sequence,
        antigen_chain_ids=model_antigen_ids,
        antigen_sequences=[antigen_sequence] * 6,
    )
    _fake_coordinate_sensitive_dockq(monkeypatch)

    result = official_dockq(reference, prediction)
    assert result["dockq_antigen_mapping_method"] == "geometry_hungarian_after_antibody_alignment"
    assert result["dockq_antigen_mapping"] == {
        0: 5,
        1: 4,
        2: 3,
        3: 2,
        4: 1,
        5: 0,
    }
    assert result["dockq_antigen_mapping_diagnostics"]["sequence_assignment"]["truncated"]
    assert result["dockq_antigen_mapping_candidate_count"] == 120
    assert result["dockq_antigen_mapping_candidates_tested"] == 1
    assert np.isclose(result["dockq"], 1.0)


def test_figure5_dockq_alignment_scoring():
    pairs, metrics = sequence_alignment_pairs("ACDE", "ACXDE")
    assert pairs == [(0, 0), (1, 1), (2, 3), (3, 4)]
    assert metrics["matches"] == 4
    assert metrics["target_coverage"] == 100.0
    assert metrics["candidate_coverage"] == 80.0


def test_sequence_recovery_counts_missing_prediction_positions_as_wrong():
    assert sequence_recovery("ABCD", "ABCD") == 1.0
    assert sequence_recovery("ABCD", "AB") == 0.5
    assert sequence_recovery("ABCD", "WXYZ") == 0.0


def test_dockq_score_formula_bounds():
    perfect = dockq_score(1.0, 0.0, 0.0)
    poor = dockq_score(0.0, 20.0, 40.0)

    assert perfect == 1.0
    assert 0.0 <= poor < perfect
