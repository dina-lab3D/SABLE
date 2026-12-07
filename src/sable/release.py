from __future__ import annotations

import shutil
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from .constants import ALPHAFOLD_OUTPUT_NOTICES, RELEASE_PREFIX_TEMPLATE
from .utils import atomic_copy, ensure_dir, read_json, sha256_file, write_json


def release_prefix(version: str) -> str:
    return RELEASE_PREFIX_TEMPLATE.format(version=version)


def find_release_file(zenodo_dir: str | Path, version: str, suffix: str) -> Path:
    root = Path(zenodo_dir)
    prefix = release_prefix(version)
    path = root / f"{prefix}_{suffix}"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def read_checksums(path: str | Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                checksums[parts[1].lstrip("* ")] = parts[0]
    return checksums


def _safe_relative_destination(root: Path, name: str) -> Path:
    """Return an archive/checksum target confined to ``root``."""
    normalized = PurePosixPath(str(name).replace("\\", "/"))
    if normalized.is_absolute() or not normalized.parts:
        raise RuntimeError(f"Unsafe absolute or empty path: {name!r}")
    if any(part in {"", ".", ".."} for part in normalized.parts):
        raise RuntimeError(f"Unsafe relative path: {name!r}")
    destination = root.joinpath(*normalized.parts)
    try:
        destination.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Path escapes target directory: {name!r}") from exc
    return destination


def validate_flat_checksums(zenodo_dir: str | Path, version: str) -> list[str]:
    root = Path(zenodo_dir)
    prefix = release_prefix(version)
    checksum_path = root / f"{prefix}_checksums.sha256"
    if not checksum_path.exists():
        raise FileNotFoundError(checksum_path)
    expected = read_checksums(checksum_path)
    errors: list[str] = []
    for filename, expected_hash in expected.items():
        try:
            path = _safe_relative_destination(root, filename)
        except RuntimeError as exc:
            errors.append(f"Unsafe file listed in checksums: {filename}: {exc}")
            continue
        if not path.exists():
            errors.append(f"Missing file listed in checksums: {filename}")
            continue
        actual = sha256_file(path)
        if actual != expected_hash:
            errors.append(f"Checksum mismatch for {filename}: expected {expected_hash}, got {actual}")
    return errors


def _copy_archive_stream(source: BinaryIO, destination: Path) -> None:
    ensure_dir(destination.parent)
    with destination.open("wb") as output:
        shutil.copyfileobj(source, output)


def _extract_zip_safely(path: Path, target_root: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            destination = _safe_relative_destination(target_root, info.filename)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if stat.S_ISLNK(unix_mode):
                raise RuntimeError(f"Symbolic links are not allowed in archive {path}: {info.filename}")
            if info.is_dir():
                ensure_dir(destination)
                continue
            with archive.open(info, "r") as source:
                _copy_archive_stream(source, destination)


def _extract_tar_safely(path: Path, target_root: Path) -> None:
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            destination = _safe_relative_destination(target_root, member.name)
            if member.isdir():
                ensure_dir(destination)
                continue
            if not member.isfile():
                raise RuntimeError(
                    f"Only regular files and directories are allowed in archive {path}: "
                    f"{member.name}"
                )
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read archive member {member.name!r} from {path}")
            with source:
                _copy_archive_stream(source, destination)


def _extract_archive(path: Path, target_root: Path) -> None:
    """Extract a supported release archive without path or link traversal."""
    if path.suffix == ".zip":
        _extract_zip_safely(path, target_root)
    elif path.name.endswith(".tar.gz") or path.name.endswith(".tgz"):
        _extract_tar_safely(path, target_root)
    else:
        raise ValueError(f"Unsupported archive format: {path}")


def extract_release_tree(
    zenodo_upload: str | Path,
    out: str | Path,
    *,
    version: str,
    validate_checksums: bool = True,
    overwrite: bool = False,
) -> Path:
    """Create a SABLE local release tree from flat Zenodo-upload files."""
    zenodo_dir = Path(zenodo_upload).expanduser().resolve()
    out_root = Path(out).expanduser().resolve()
    prefix = release_prefix(version)
    release_root = out_root / prefix

    if validate_checksums:
        errors = validate_flat_checksums(zenodo_dir, version)
        if errors:
            raise RuntimeError("Checksum validation failed:\n" + "\n".join(errors))

    if release_root.exists():
        if overwrite:
            shutil.rmtree(release_root)
        else:
            marker = release_root / ".complete"
            if marker.exists():
                return release_root
            raise FileExistsError(f"Release tree already exists and is incomplete: {release_root}")

    ensure_dir(release_root)
    ensure_dir(release_root / "metadata")

    direct_files = {
        f"{prefix}_README.md": "README.md",
        f"{prefix}_LICENSE-DATA.txt": "LICENSE-DATA.txt",
        f"{prefix}_VALIDATION_REPORT.md": "VALIDATION_REPORT.md",
        f"{prefix}_manifest.json": "manifest.json",
        f"{prefix}_checksums.sha256": "checksums.sha256",
        f"{prefix}_metadata.csv": "metadata/metadata.csv",
        f"{prefix}_metadata.parquet": "metadata/metadata.parquet",
        f"{prefix}_metadata_schema.json": "metadata/metadata_schema.json",
        f"{prefix}_column_descriptions.md": "metadata/column_descriptions.md",
        **{filename: filename for filename in ALPHAFOLD_OUTPUT_NOTICES},
    }
    for src_name, rel_dst in direct_files.items():
        src = zenodo_dir / src_name
        if src.exists():
            atomic_copy(src, release_root / rel_dst)

    for archive in sorted(zenodo_dir.glob(f"{prefix}_splits.zip")):
        _extract_archive(archive, release_root)
    for archive in sorted(zenodo_dir.glob(f"{prefix}_sequences.zip")):
        _extract_archive(archive, release_root)
    for archive in sorted(zenodo_dir.glob(f"{prefix}_structures_pdb_*.tar.gz")):
        _extract_archive(archive, release_root)

    complete = {
        "dataset": "SABLE",
        "version": version,
        "created_from": str(zenodo_dir),
        "release_root": str(release_root),
    }
    write_json(complete, release_root / ".complete")
    return release_root


def read_manifest(release_or_zenodo_dir: str | Path, version: str | None = None) -> dict[str, Any]:
    path = Path(release_or_zenodo_dir)
    if path.is_file():
        return read_json(path)
    candidates = [path / "manifest.json"]
    if version is not None:
        candidates.append(path / f"{release_prefix(version)}_manifest.json")
    for candidate in candidates:
        if candidate.exists():
            return read_json(candidate)
    raise FileNotFoundError(f"No manifest found under {path}")
