from pathlib import Path

from sable import SableDataset
from sable.torch import AntibodyDataset, TorchSableDataset


def test_dataset_from_metadata_file(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    release = tmp_path / "sable_v1.0.0"
    (release / "metadata").mkdir(parents=True)
    src = repo / "data" / "sable_metadata_example.csv"
    dst = release / "metadata" / "metadata.csv"
    dst.write_text(src.read_text())
    ds = SableDataset(root=release, split="train", validate=False)
    assert len(ds) > 0
    ab = ds[0]
    assert ab.entry_id


def test_torch_antibody_dataset_alias_is_available():
    assert AntibodyDataset is TorchSableDataset
    assert issubclass(AntibodyDataset, SableDataset)
