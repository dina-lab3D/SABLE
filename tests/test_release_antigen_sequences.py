"""Release-wide antigen sequence consistency test.

Set SABLE_TEST_RELEASE_ROOT to an extracted SABLE v0.2.0 release to run this
full-data test locally or in release CI. It is skipped for ordinary source-only
unit-test runs.
"""

import os

import pytest

from sable.validation import validate_antigen_sequences


@pytest.mark.full_dataset
def test_all_metadata_antigen_sequences_match_processed_structures():
    root = os.environ.get("SABLE_TEST_RELEASE_ROOT")
    if not root:
        pytest.skip("Set SABLE_TEST_RELEASE_ROOT to run the full SABLE release audit")
    report = validate_antigen_sequences(root)
    print(report)
    assert report["checked"] > 0
    assert report["checked"] == report["matches"]
    assert report["mismatches"] == 0
    assert report["errors"] == 0
    assert report["ok"], report
