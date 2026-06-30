import pandas as pd

from sable.antibody import Antibody


def test_antibody_region_access():
    meta = {
        "entry_id": "x_0",
        "pdb_id": "x",
        "split": "train",
        "synthetic": False,
        "non_redundant": True,
        "redundancy_cluster": "x_0",
        "H_sequence": "ABCDE",
        "L_sequence": "FGHIJ",
        "H_CDR3_sequence": "CDE",
        "H_CDR3_indices": "(2, 5)",
    }
    ab = Antibody(meta, root="/tmp")
    assert ab.entry_id == "x_0"
    assert ab.region_sequence("H", "CDR3") == "CDE"
    assert ab.region_indices("H", "CDR3") == (2, 5)


def test_antibody_boolean_fields_parse_strings_and_missing_values():
    ab = Antibody(
        {
            "entry_id": "x_0",
            "pdb_id": "x",
            "split": "train",
            "synthetic": "False",
            "non_redundant": "true",
            "redundancy_cluster": "x_0",
            "H_sequence": "ABCDE",
        },
        root="/tmp",
    )
    assert not ab.is_synthetic
    assert ab.is_non_redundant

    missing = Antibody({"synthetic": pd.NA, "non_redundant": pd.NA}, root="/tmp")
    assert not missing.is_synthetic
    assert not missing.is_non_redundant
