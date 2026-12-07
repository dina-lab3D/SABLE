from pathlib import Path

import pandas as pd

from sable.constants import REGIONS
from sable.metadata import load_metadata, normalize_metadata, validate_metadata


def _v020_dataframe() -> pd.DataFrame:
    data = {
        "entry_id": ["syn", "exp"],
        "split": ["train", "train"],
        "synthetic": [True, False],
        "non_redundant": [False, True],
        "redundancy_cluster": ["syn", "exp"],
        "pdb_id": [pd.NA, "1abc"],
        "H_sequence": ["AAA", "AAA"],
        "L_sequence": ["", ""],
        "has_antigen": [True, True],
        "antigen_chain_id": ["A", "A"],
        "antigen_type": ["protein", "protein"],
        "antigen_sequence": ["AAA", "AAA"],
        "antigen_ptm": [0.9, pd.NA],
        "antigen_iptm": [0.8, pd.NA],
        "antigen_min_pae": [1.5, pd.NA],
        "closest_train_by_h_cdr3_distance": [pd.NA, pd.NA],
        "closest_train_h_cdr3_distance": [pd.NA, pd.NA],
        "closest_synthetic_by_h_cdr3_distance": [pd.NA, pd.NA],
        "closest_synthetic_h_cdr3_distance": [pd.NA, pd.NA],
        "structure_path": ["structures/pdb/syn.pdb", "structures/pdb/exp.pdb"],
    }
    for chain in ("H", "L"):
        for region in REGIONS:
            data[f"{chain}_{region}_indices"] = [pd.NA, pd.NA]
            data[f"{chain}_{region}_sequence"] = [pd.NA, pd.NA]
    return pd.DataFrame(data)


def test_legacy_hcdr3_columns_are_migrated():
    df = pd.DataFrame(
        {
            "entry_id": ["x"],
            "split": ["test"],
            "synthetic": [False],
            "non_redundant": [True],
            "redundancy_cluster": ["x"],
            "pdb_id": ["1abc"],
            "H_sequence": ["AAA"],
            "closest_train_by_cdr3_edit_distance": ["y"],
            "closest_train_cdr3_edit_distance": [3],
        }
    )
    normalized = normalize_metadata(df)
    assert "closest_train_cdr3_edit_distance" not in normalized
    assert normalized.loc[0, "closest_train_by_h_cdr3_distance"] == "y"
    assert normalized.loc[0, "closest_train_h_cdr3_distance"] == 3.0


def test_matching_legacy_and_new_distance_values_do_not_conflict():
    df = pd.DataFrame(
        {
            "entry_id": ["x"],
            "closest_train_cdr3_edit_distance": [3],
            "closest_train_h_cdr3_distance": [3.0],
        }
    )
    normalized = normalize_metadata(df)
    assert normalized.loc[0, "closest_train_h_cdr3_distance"] == 3.0
    assert "closest_train_cdr3_edit_distance" not in normalized


def test_v020_metadata_and_confidence_validation():
    warnings = validate_metadata(normalize_metadata(_v020_dataframe()))
    assert warnings == []


def test_v020_confidence_validation_reports_threshold_and_experimental_values():
    df = _v020_dataframe()
    df.loc[0, "antigen_iptm"] = 0.79
    df.loc[1, "antigen_ptm"] = 0.7
    warnings = validate_metadata(normalize_metadata(df))
    assert any("antigen_iptm >= 0.8" in warning for warning in warnings)
    assert any("Experimental entries should have missing antigen_ptm" in warning for warning in warnings)


def test_antigen_sequence_must_align_with_antigen_chain_ids():
    df = _v020_dataframe()
    df.loc[0, "antigen_chain_id"] = "A|B"
    df.loc[0, "antigen_type"] = "protein|protein"
    df.loc[0, "antigen_sequence"] = "AAA"
    warnings = validate_metadata(normalize_metadata(df))
    assert any("one pipe-aligned value" in warning for warning in warnings)


def test_repository_metadata_example_uses_v100_columns_and_validates():
    example = Path(__file__).resolve().parents[1] / "data" / "sable_metadata_example.csv"
    dataframe = load_metadata(example, prefer_parquet=False)
    required = {
        "antigen_sequence",
        "antigen_ptm",
        "antigen_iptm",
        "antigen_min_pae",
        "closest_train_by_h_cdr3_distance",
        "closest_train_h_cdr3_distance",
        "closest_synthetic_by_h_cdr3_distance",
        "closest_synthetic_h_cdr3_distance",
    }
    assert required.issubset(dataframe.columns)
    assert len(dataframe.columns) == 96
    assert "Unnamed: 0" not in dataframe.columns
    assert not any(column.endswith("cdr3_edit_distance") for column in dataframe.columns)
    assert validate_metadata(dataframe) == []
