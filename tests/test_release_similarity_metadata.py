"""Release-wide checks of nearest antibody similarity metadata.

Set ``SABLE_TEST_RELEASE_ROOT`` to an extracted SABLE v0.2.0 release. These
checks use each stored nearest-neighbor entry ID, recalculate its score with the
canonical SABLE implementation, and compare that result with the stored score
for every test-set entry.
"""

from __future__ import annotations

import math
import os
from typing import Any

import pandas as pd
import pytest

from sable.metadata import load_metadata
from sable.similarity import h_cdr3_distance, variable_region_sequence_identity
from sable.utils import safe_str


def _load_release_metadata() -> pd.DataFrame:
    root = os.environ.get("SABLE_TEST_RELEASE_ROOT")
    if not root:
        pytest.skip("Set SABLE_TEST_RELEASE_ROOT to run the full SABLE release audit")
    metadata = load_metadata(root)
    assert metadata["entry_id"].is_unique
    return metadata


def _candidate_role_error(candidate: pd.Series, reference_group: str) -> str | None:
    split = safe_str(candidate.get("split")).lower()
    synthetic = bool(candidate.get("synthetic", False))
    if split != "train":
        return f"nearest entry is in split={split!r}, expected 'train'"
    if reference_group == "train" and synthetic:
        return "nearest experimental-train entry is marked synthetic=True"
    if reference_group == "synthetic" and not synthetic:
        return "nearest synthetic entry is marked synthetic=False"
    return None


def _get_candidate(
    metadata_by_id: pd.DataFrame,
    query: pd.Series,
    reference_group: str,
    metric: str,
) -> tuple[pd.Series | None, dict[str, Any] | None]:
    id_column = f"closest_{reference_group}_by_{metric}"
    candidate_id = safe_str(query.get(id_column)).strip()
    if not candidate_id:
        return None, {
            "entry_id": safe_str(query.get("entry_id")),
            "reference_group": reference_group,
            "metric": metric,
            "error": f"missing {id_column}",
        }
    if candidate_id not in metadata_by_id.index:
        return None, {
            "entry_id": safe_str(query.get("entry_id")),
            "reference_group": reference_group,
            "metric": metric,
            "nearest_entry_id": candidate_id,
            "error": "nearest entry ID is absent from metadata",
        }
    candidate = metadata_by_id.loc[candidate_id]
    role_error = _candidate_role_error(candidate, reference_group)
    if role_error:
        return None, {
            "entry_id": safe_str(query.get("entry_id")),
            "reference_group": reference_group,
            "metric": metric,
            "nearest_entry_id": candidate_id,
            "error": role_error,
        }
    return candidate, None


@pytest.mark.full_dataset
def test_all_test_h3_nearest_distances_match_metadata():
    """Recalculate both stored nearest H3 distances for every test entry."""
    metadata = _load_release_metadata()
    metadata_by_id = metadata.set_index("entry_id", drop=False)
    test_entries = metadata[metadata["split"].astype(str).str.lower().eq("test")]

    checked = 0
    problems: list[dict[str, Any]] = []
    for _, query in test_entries.iterrows():
        for reference_group in ("train", "synthetic"):
            candidate, candidate_problem = _get_candidate(
                metadata_by_id,
                query,
                reference_group,
                "h_cdr3_distance",
            )
            if candidate_problem:
                problems.append(candidate_problem)
                continue

            score_column = f"closest_{reference_group}_h_cdr3_distance"
            stored = query.get(score_column)
            if pd.isna(stored):
                problems.append(
                    {
                        "entry_id": safe_str(query.get("entry_id")),
                        "reference_group": reference_group,
                        "nearest_entry_id": safe_str(candidate.get("entry_id")),
                        "error": f"missing {score_column}",
                    }
                )
                continue

            calculated = h_cdr3_distance(
                safe_str(query.get("H_CDR3_sequence")),
                safe_str(candidate.get("H_CDR3_sequence")),
            )
            checked += 1
            if calculated != float(stored):
                problems.append(
                    {
                        "entry_id": safe_str(query.get("entry_id")),
                        "reference_group": reference_group,
                        "nearest_entry_id": safe_str(candidate.get("entry_id")),
                        "stored": float(stored),
                        "calculated": calculated,
                    }
                )

    assert len(test_entries) > 0
    assert checked == 2 * len(test_entries), problems[:25]
    assert not problems, {
        "problem_count": len(problems),
        "examples": problems[:25],
    }


@pytest.mark.full_dataset
def test_all_test_nearest_variable_region_identities_match_metadata():
    """Recalculate both stored nearest antibody identities for every test entry."""
    metadata = _load_release_metadata()
    metadata_by_id = metadata.set_index("entry_id", drop=False)
    test_entries = metadata[metadata["split"].astype(str).str.lower().eq("test")]

    checked = 0
    problems: list[dict[str, Any]] = []
    for _, query in test_entries.iterrows():
        for reference_group in ("train", "synthetic"):
            candidate, candidate_problem = _get_candidate(
                metadata_by_id,
                query,
                reference_group,
                "seq_identity",
            )
            if candidate_problem:
                problems.append(candidate_problem)
                continue

            score_column = f"closest_{reference_group}_seq_identity"
            stored = query.get(score_column)
            if pd.isna(stored):
                problems.append(
                    {
                        "entry_id": safe_str(query.get("entry_id")),
                        "reference_group": reference_group,
                        "nearest_entry_id": safe_str(candidate.get("entry_id")),
                        "error": f"missing {score_column}",
                    }
                )
                continue

            calculated = variable_region_sequence_identity(
                safe_str(query.get("H_sequence")),
                safe_str(query.get("L_sequence")),
                safe_str(candidate.get("H_sequence")),
                safe_str(candidate.get("L_sequence")),
            )
            checked += 1
            if not math.isclose(
                calculated,
                float(stored),
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                problems.append(
                    {
                        "entry_id": safe_str(query.get("entry_id")),
                        "reference_group": reference_group,
                        "nearest_entry_id": safe_str(candidate.get("entry_id")),
                        "stored": float(stored),
                        "calculated": calculated,
                    }
                )
    print(problems)
    assert len(test_entries) > 0
    assert checked == 2 * len(test_entries), problems[:25]
    assert not problems, {
        "problem_count": len(problems),
        "examples": problems[:25],
    }
