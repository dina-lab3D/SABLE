from pathlib import Path

import pandas as pd

from sable.metadata import normalize_metadata, validate_metadata


def test_normalize_metadata_example():
    path = Path(__file__).resolve().parents[1] / "data" / "sable_metadata_example.csv"
    df = pd.read_csv(path)
    normalized = normalize_metadata(df)
    assert "dataset" not in normalized.columns
    assert "regions_indices" not in normalized.columns
    assert str(normalized["r_factor"].dtype).startswith("float")
    assert str(normalized["r_free"].dtype).startswith("float")
    assert str(normalized["engineered"].dtype) == "boolean"


def test_validate_metadata_example():
    path = Path(__file__).resolve().parents[1] / "data" / "sable_metadata_example.csv"
    df = normalize_metadata(pd.read_csv(path))
    warnings = validate_metadata(df)
    assert not any(w.startswith("Missing required") for w in warnings)
