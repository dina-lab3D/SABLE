import math

from Bio import Align

from sable.similarity import (
    cdr_distance,
    h_cdr3_distance,
    make_sable_cdr_aligner,
    sequence_identity,
    variable_region_sequence_identity,
)


def test_cdr_distance_matches_reference_pairwise_aligner_definition():
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.gap_score = 0.0

    first = "CARDRST"
    second = "CARRST"
    expected = max(len(first), len(second)) - aligner.score(first, second)

    assert cdr_distance(first, second) == expected
    assert h_cdr3_distance(first, second) == expected


def test_cdr_distance_is_not_levenshtein_and_empty_matches_split_behavior():
    # LCS-derived distance counts max length minus LCS, not substitutions plus indels.
    assert cdr_distance("ABC", "ADC") == 1.0
    assert math.isinf(cdr_distance("", "ABC"))


def test_explicit_sable_aligner_scoring_is_stable():
    aligner = make_sable_cdr_aligner()
    assert aligner.mode == "global"
    assert aligner.match_score == 1.0
    assert aligner.mismatch_score == 0.0
    assert aligner.gap_score == 0.0


def test_variable_region_identity_uses_paired_comparison_only_when_both_have_light():
    heavy_1 = "AAAA"
    heavy_2 = "AAAT"
    light_1 = "CCCC"
    light_2 = "CCCC"
    paired = variable_region_sequence_identity(heavy_1, light_1, heavy_2, light_2)
    heavy_only = sequence_identity(heavy_1, heavy_2)
    assert paired >= heavy_only
    assert variable_region_sequence_identity(heavy_1, light_1, heavy_2, "") == heavy_only
