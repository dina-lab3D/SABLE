"""Sequence-similarity functions used by the SABLE split and benchmark.

The historical SABLE metadata called the CDR metric an "edit distance". The
released values are instead ``max_length - LCS_length``. The LCS is obtained
with the exact global ``Bio.Align.PairwiseAligner`` scoring used by the split
construction code: match=1, mismatch=0 and gap=0.
"""

from __future__ import annotations

import math
from typing import Any

from Bio import Align, __version__ as BIOPYTHON_VERSION

SABLE_MATCH_SCORE = 1.0
SABLE_MISMATCH_SCORE = 0.0
SABLE_GAP_SCORE = 0.0


def make_sable_cdr_aligner(gap_score: float | None = SABLE_GAP_SCORE) -> Align.PairwiseAligner:
    """Return the exact global aligner used to build the SABLE split."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = SABLE_MATCH_SCORE
    aligner.mismatch_score = SABLE_MISMATCH_SCORE
    if gap_score is not None:
        aligner.gap_score = float(gap_score)
    return aligner


def pairwise_aligner_parameters(aligner: Align.PairwiseAligner) -> dict[str, Any]:
    """Return the effective aligner settings as JSON-serializable values."""
    values: dict[str, Any] = {
        "biopython_version": BIOPYTHON_VERSION,
        "mode": str(aligner.mode),
        "match_score": float(aligner.match_score),
        "mismatch_score": float(aligner.mismatch_score),
    }
    try:
        values["gap_score"] = float(aligner.gap_score)
    except ValueError:
        values["gap_score"] = None
    return values


def cdr_distance(
    sequence_1: str,
    sequence_2: str,
    aligner: Align.PairwiseAligner | None = None,
    *,
    normalized: bool = False,
) -> float:
    """Return the LCS-derived SABLE CDR distance.

    The unnormalized distance is ``max(len(a), len(b)) - LCS(a, b)``. Empty
    sequences return infinity, matching the split-generation implementation.
    """
    first = str(sequence_1).upper()
    second = str(sequence_2).upper()
    if not first or not second:
        return math.inf
    if aligner is None:
        aligner = make_sable_cdr_aligner()
    raw = float(max(len(first), len(second)) - aligner.score(first, second))
    if normalized:
        denominator = max(len(first), len(second))
        return raw / denominator if denominator else math.inf
    return raw


def h_cdr3_distance(
    sequence_1: str,
    sequence_2: str,
    aligner: Align.PairwiseAligner | None = None,
    *,
    normalized: bool = False,
) -> float:
    """Return the LCS-derived SABLE HCDR3 distance."""
    return cdr_distance(sequence_1, sequence_2, aligner=aligner, normalized=normalized)


def sequence_identity(
    sequence_1: str,
    sequence_2: str,
    aligner: Align.PairwiseAligner | None = None,
) -> float:
    """Return the SABLE score/shorter-length sequence identity in percent."""
    first = str(sequence_1).upper()
    second = str(sequence_2).upper()
    if not first or not second:
        return 0.0
    if aligner is None:
        aligner = make_sable_cdr_aligner()
    return float(aligner.score(first, second) / min(len(first), len(second)) * 100.0)


def variable_region_sequence_identity(
    heavy_1: str,
    light_1: str,
    heavy_2: str,
    light_2: str,
    aligner: Align.PairwiseAligner | None = None,
) -> float:
    """Return the exact SABLE heavy-only/paired variable-domain identity."""
    h1 = str(heavy_1).upper()
    l1 = str(light_1).upper()
    h2 = str(heavy_2).upper()
    l2 = str(light_2).upper()
    if aligner is None:
        aligner = make_sable_cdr_aligner()
    heavy_identity = sequence_identity(h1, h2, aligner)
    paired_identity = 0.0
    if h1 and h2 and l1 and l2:
        paired_identity = sequence_identity(h1 + l1, h2 + l2, aligner)
    return max(heavy_identity, paired_identity)



__all__ = [
    "SABLE_GAP_SCORE",
    "SABLE_MATCH_SCORE",
    "SABLE_MISMATCH_SCORE",
    "cdr_distance",
    "h_cdr3_distance",
    "make_sable_cdr_aligner",
    "pairwise_aligner_parameters",
    "sequence_identity",
    "variable_region_sequence_identity",
]
