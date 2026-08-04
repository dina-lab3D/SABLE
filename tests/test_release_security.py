from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from sable.release import _extract_archive, validate_flat_checksums


def test_zip_path_traversal_is_rejected(tmp_path: Path):
    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escaped.txt", "no")

    target = tmp_path / "target"
    with pytest.raises(RuntimeError, match="Unsafe relative path"):
        _extract_archive(archive_path, target)
    assert not (tmp_path / "escaped.txt").exists()


def test_tar_links_are_rejected(tmp_path: Path):
    archive_path = tmp_path / "bad.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        link = tarfile.TarInfo("structures/pdb/link.pdb")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../outside.pdb"
        archive.addfile(link)

    with pytest.raises(RuntimeError, match="Only regular files"):
        _extract_archive(archive_path, tmp_path / "target")


def test_valid_zip_is_extracted(tmp_path: Path):
    archive_path = tmp_path / "good.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("splits/default/train.txt", "x_0\n")

    target = tmp_path / "target"
    _extract_archive(archive_path, target)
    assert (target / "splits/default/train.txt").read_text() == "x_0\n"


def test_checksum_path_traversal_is_reported(tmp_path: Path):
    checksum = tmp_path / "sable_v0.2.0_checksums.sha256"
    checksum.write_text("0" * 64 + "  ../outside.txt\n", encoding="utf-8")
    errors = validate_flat_checksums(tmp_path, "0.2.0")
    assert errors and errors[0].startswith("Unsafe file listed in checksums")
