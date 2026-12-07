import tomllib
from pathlib import Path

from sable import __version__
from sable.constants import DEFAULT_VERSION, DEFAULT_ZENODO_DOI, DEFAULT_ZENODO_RECORD_ID


def test_default_dataset_release_identifiers():
    assert DEFAULT_VERSION == "1.0.0"
    assert DEFAULT_ZENODO_RECORD_ID == "24538863"
    assert DEFAULT_ZENODO_DOI == "10.5281/zenodo.24538863"


def test_dockq_is_a_required_core_dependency():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject.open("rb") as handle:
        config = tomllib.load(handle)
    assert config["project"]["version"] == __version__
    assert config["project"]["urls"]["Data"] == f"https://doi.org/{DEFAULT_ZENODO_DOI}"
    dependencies = config["project"]["dependencies"]
    assert "DockQ==2.1.3" in dependencies
    optional = config["project"].get("optional-dependencies", {})
    assert "evaluation" not in optional
