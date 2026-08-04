from pathlib import Path

import pandas as pd

from sable import AntibodyDataset, SableDataset, TorchSableDataset
from sable.antibody import Antibody
from sable.torch import AntibodyDataset as TorchModuleAntibodyDataset


def _write_example_release(tmp_path: Path) -> Path:
    repo = Path(__file__).resolve().parents[1]
    release = tmp_path / "sable_v0.2.0"
    (release / "metadata").mkdir(parents=True)
    src = repo / "data" / "sable_metadata_example.csv"
    dst = release / "metadata" / "metadata.csv"
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return release


def test_dataset_filters_metadata_rows(tmp_path):
    release = _write_example_release(tmp_path)
    ds = SableDataset(
        root=release,
        split="train",
        synthetic=False,
        non_redundant=True,
        has_antigen_only=True,
        validate=False,
        prefer_parquet=False,
    )

    assert len(ds) > 0
    assert all(not antibody.is_synthetic for antibody in ds.iter_antibodies())
    assert all(antibody.is_non_redundant for antibody in ds.iter_antibodies())
    assert all(antibody.has_antigen for antibody in ds.iter_antibodies())


def test_dataset_entry_lookup_and_dataframe(tmp_path):
    release = _write_example_release(tmp_path)
    ds = SableDataset(root=release, split="train", validate=False, prefer_parquet=False)

    first = ds[0]
    assert ds.get_by_entry_id(first.entry_id).entry_id == first.entry_id
    assert first.entry_id in ds.entry_ids
    assert list(ds.to_dataframe()["entry_id"].astype(str)) == ds.entry_ids


def test_torch_dataset_exports():
    assert AntibodyDataset is TorchSableDataset
    assert TorchModuleAntibodyDataset is TorchSableDataset
    assert issubclass(TorchSableDataset, SableDataset)


def test_antibody_boolean_and_numeric_helpers():
    ab = Antibody(
        {
            "entry_id": "x_0",
            "pdb_id": "X",
            "split": "train",
            "synthetic": "False",
            "non_redundant": "true",
            "has_antigen": "yes",
            "max_missing_gap": pd.NA,
            "sum_missing": "",
            "H_sequence": "ABCDE",
            "L_sequence": "FG",
            "antigen_sequence": "AAA|NAG",
            "antigen_chain_id": "A|B",
            "antigen_type": "protein|Hapten",
            "antigen_ptm": "0.91",
            "antigen_iptm": "0.82",
            "antigen_min_pae": "1.7",
            "closest_train_h_cdr3_distance": "3",
        },
        root="/tmp",
    )

    assert ab.pdb_id == "x"
    assert not ab.is_synthetic
    assert ab.is_non_redundant
    assert ab.has_antigen
    assert ab.max_missing_gap == 0
    assert ab.sum_missing == 0
    assert ab.antigen_sequence == "AAA|NAG"
    assert ab.antigen_sequences == ["AAA", "NAG"]
    assert ab.antigen_ptm == 0.91
    assert ab.antigen_iptm == 0.82
    assert ab.antigen_min_pae == 1.7
    assert ab.closest_train_h_cdr3_distance == 3.0
    assert len(ab) == 7
