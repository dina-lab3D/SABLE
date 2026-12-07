from __future__ import annotations

from pathlib import Path
from typing import Any

import requests
from tqdm.auto import tqdm

from .constants import ALPHAFOLD_OUTPUT_NOTICES, DEFAULT_VERSION, ZENODO_RECORD_IDS
from .release import extract_release_tree, release_prefix
from .utils import ensure_dir, sha256_file

ZENODO_RECORD_API = "https://zenodo.org/api/records/{record_id}"


class DownloadError(RuntimeError):
    pass


def _download_file(url: str, dst: Path, *, chunk_size: int = 1024 * 1024) -> None:
    ensure_dir(dst.parent)
    tmp = dst.with_suffix(dst.suffix + ".download")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with tmp.open("wb") as handle, tqdm(total=total, unit="B", unit_scale=True, desc=dst.name) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
                    bar.update(len(chunk))
    tmp.replace(dst)


def zenodo_file_index(record_id: str) -> dict[str, dict[str, Any]]:
    url = ZENODO_RECORD_API.format(record_id=record_id)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    record = response.json()
    files = record.get("files", [])
    index = {}
    for item in files:
        key = item.get("key") or item.get("filename")
        links = item.get("links", {})
        download_url = links.get("self") or links.get("download")
        if key and download_url:
            index[key] = {"url": download_url, "size": item.get("size"), "checksum": item.get("checksum")}
    if not index:
        raise DownloadError(f"No files found for Zenodo record {record_id}")
    return index


def expected_release_filenames(version: str) -> list[str]:
    prefix = release_prefix(version)
    filenames = [
        f"{prefix}_README.md",
        f"{prefix}_metadata.csv",
        f"{prefix}_metadata.parquet",
        f"{prefix}_metadata_schema.json",
        f"{prefix}_column_descriptions.md",
        f"{prefix}_splits.zip",
        f"{prefix}_sequences.zip",
        f"{prefix}_manifest.json",
        f"{prefix}_checksums.sha256",
        f"{prefix}_LICENSE-DATA.txt",
        f"{prefix}_VALIDATION_REPORT.md",
    ]
    if version == "1.0.0":
        filenames.extend(ALPHAFOLD_OUTPUT_NOTICES)
    return filenames


def download_zenodo_upload(
    dest: str | Path,
    *,
    record_id: str | None = None,
    version: str = DEFAULT_VERSION,
    include_structures: bool = True,
    overwrite: bool = False,
) -> Path:
    """Download flat SABLE Zenodo files into a local directory."""
    if record_id is None:
        record_id = ZENODO_RECORD_IDS.get(version)
    if not record_id or record_id == "REPLACE":
        raise ValueError(f"Set record_id to the published Zenodo record ID for SABLE {version}.")
    dest = ensure_dir(Path(dest).expanduser())
    file_index = zenodo_file_index(record_id)
    prefix = release_prefix(version)

    wanted = expected_release_filenames(version)
    if include_structures:
        wanted.extend(sorted(name for name in file_index if name.startswith(f"{prefix}_structures_pdb_") and name.endswith(".tar.gz")))

    missing = [name for name in wanted if name not in file_index]
    if missing:
        raise DownloadError(f"Zenodo record is missing expected files: {missing}")

    for name in wanted:
        dst = dest / name
        if dst.exists() and not overwrite:
            continue
        _download_file(file_index[name]["url"], dst)

    return dest


def prepare_dataset(
    root: str | Path,
    *,
    version: str = DEFAULT_VERSION,
    record_id: str | None = None,
    zenodo_upload: str | Path | None = None,
    include_structures: bool = True,
    overwrite: bool = False,
) -> Path:
    """Download flat Zenodo files if needed and extract a local release tree."""
    root = Path(root).expanduser()
    prefix = release_prefix(version)
    release_root = root / prefix
    if release_root.exists() and (release_root / ".complete").exists() and not overwrite:
        return release_root

    if zenodo_upload is None:
        zenodo_upload = root / "downloads" / prefix
        download_zenodo_upload(
            zenodo_upload,
            record_id=record_id,
            version=version,
            include_structures=include_structures,
            overwrite=overwrite,
        )

    return extract_release_tree(zenodo_upload, root, version=version, overwrite=overwrite)


def verify_downloaded_file(path: str | Path, expected_sha256: str | None = None) -> bool:
    if expected_sha256 is None:
        return Path(path).exists()
    return sha256_file(path) == expected_sha256
