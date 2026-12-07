from __future__ import annotations

import hashlib
import io
import tarfile
import zipfile

import pytest

from sable import download
from sable.constants import ALPHAFOLD_OUTPUT_NOTICES


@pytest.mark.parametrize(
    "version,record_id,expected_id",
    [
        ("1.0.0", None, "24538863"),
        ("0.2.0", None, "21759053"),
        ("1.0.0", "42", "42"),
    ],
)
def test_download_checksums_and_extraction(tmp_path, monkeypatch, version, record_id, expected_id):
    prefix = f"sable_v{version}"
    checksum_name = f"{prefix}_checksums.sha256"
    # Independent inventory so omitting a required filename in the downloader fails this test.
    files = {
        f"{prefix}_{suffix}": suffix.encode()
        for suffix in (
            "README.md", "metadata.csv", "metadata.parquet", "metadata_schema.json",
            "column_descriptions.md", "manifest.json", "LICENSE-DATA.txt", "VALIDATION_REPORT.md",
        )
    }
    if version == "1.0.0":
        files["OUTPUT_TERMS_OF_USE.md"] = b"example terms"
        files["Legally Binding Terms of Use.txt"] = b"example notice"

    for suffix, member in (
        ("splits.zip", "splits/default/train.txt"), ("sequences.zip", "sequences/heavy.fasta"),
    ):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(member, "example")
        files[f"{prefix}_{suffix}"] = buffer.getvalue()

    buffer = io.BytesIO()
    pdb = b"END\n"
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        member = tarfile.TarInfo("structures/pdb/example.pdb")
        member.size = len(pdb)
        archive.addfile(member, io.BytesIO(pdb))
    files[f"{prefix}_structures_pdb_000.tar.gz"] = buffer.getvalue()
    files[checksum_name] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode()

    def file_index(chosen_id):
        assert chosen_id == expected_id
        return {name: {"url": name} for name in files}

    def fetch(name, path):
        path.write_bytes(files[name])

    monkeypatch.setattr(download, "zenodo_file_index", file_index)
    monkeypatch.setattr(download, "_download_file", fetch)
    root = download.prepare_dataset(tmp_path, version=version, record_id=record_id)
    assert root.name == prefix
    assert (root / ".complete").is_file()
    assert (root / "structures/pdb/example.pdb").read_bytes() == pdb
    for name in ALPHAFOLD_OUTPUT_NOTICES:
        if version == "1.0.0":
            assert (root / name).read_bytes() == files[name]
        else:
            assert not (root / name).exists()


def test_download_requires_both_v100_notices(tmp_path, monkeypatch):
    missing = "Legally Binding Terms of Use.txt"
    manifest = {
        name: {"url": name} for name in download.expected_release_filenames("1.0.0")
        if name != missing
    }
    monkeypatch.setattr(download, "zenodo_file_index", lambda _: manifest)
    with pytest.raises(download.DownloadError, match="Legally Binding Terms of Use"):
        download.download_zenodo_upload(tmp_path)
