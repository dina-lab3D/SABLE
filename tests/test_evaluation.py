import numpy as np

from sable.evaluation import aligned_rmsd, dockq_score, kabsch_align, rmsd, sequence_recovery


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


def test_sequence_recovery_counts_missing_prediction_positions_as_wrong():
    assert sequence_recovery("ABCD", "ABCD") == 1.0
    assert sequence_recovery("ABCD", "AB") == 0.5
    assert sequence_recovery("ABCD", "WXYZ") == 0.0


def test_dockq_score_formula_bounds():
    perfect = dockq_score(1.0, 0.0, 0.0)
    poor = dockq_score(0.0, 20.0, 40.0)

    assert perfect == 1.0
    assert 0.0 <= poor < perfect
