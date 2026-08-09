"""Release-wide antibody sequence consistency test.

Set ``SABLE_TEST_RELEASE_ROOT`` to an extracted SABLE v0.2.0 release to run
this full-data test locally or in release CI. The comparison is case-sensitive:
lower-case residues reconstructed from PDB ``REMARK 465`` records must appear
at the same positions in the metadata sequence.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from sable.antibody import Antibody
from sable.bio_utils import bio_residues_to_seq
from sable.metadata import load_metadata


def _first_difference(first: str, second: str) -> int | None:
    for index, (first_residue, second_residue) in enumerate(zip(first, second)):
        if first_residue != second_residue:
            return index
    if len(first) != len(second):
        return min(len(first), len(second))
    return None


@pytest.mark.full_dataset
def test_all_metadata_antibody_sequences_match_processed_structures():
    """Check every heavy and light sequence against its processed residues."""
    root = os.environ.get("SABLE_TEST_RELEASE_ROOT")
    if not root:
        pytest.skip("Set SABLE_TEST_RELEASE_ROOT to run the full SABLE release audit")

    metadata = load_metadata(root)
    checked_chains = 0
    mismatches: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for row in metadata.to_dict(orient="records"):
        antibody = Antibody(row, root=root)
        for chain, metadata_sequence, residues_getter in (
            ("H", antibody.heavy_sequence, lambda: antibody.heavy_residues),
            ("L", antibody.light_sequence, lambda: antibody.light_residues),
        ):
            checked_chains += 1
            try:
                residue_sequence = bio_residues_to_seq(residues_getter())
            except Exception as exc:  # one malformed entry must not hide the rest
                errors.append(
                    {
                        "entry_id": antibody.entry_id,
                        "chain": chain,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            if metadata_sequence != residue_sequence:
                difference_index = _first_difference(metadata_sequence, residue_sequence)
                mismatches.append(
                    {
                        "entry_id": antibody.entry_id,
                        "chain": chain,
                        "metadata_length": len(metadata_sequence),
                        "residue_length": len(residue_sequence),
                        "first_difference_index": difference_index,
                        "metadata": metadata_sequence,
                        "residues": residue_sequence,
                    }
                )

    expected_chains = 2 * len(metadata)
    assert checked_chains == expected_chains

    print(len(errors))
    print(errors)
    # for e in errors:
    #     print(e["entry_id"], e["chain"])
    #     print(e["error"])

    print(len(mismatches))
    print("################")
    print(mismatches)
    # for m in mismatches:
    #     print(m["entry_id"], m["chain"])
    #     print(m["metadata"])
    #     print(m["residues"])

    assert not errors, {
        "error_count": len(errors),
        "examples": errors[:25],
    }
    assert not mismatches, {
        "mismatch_count": len(mismatches),
        "examples": mismatches[:25],
        "note": "Comparison is case-sensitive so missing residues remain lower-case.",
    }
