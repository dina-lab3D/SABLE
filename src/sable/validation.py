from __future__ import annotations

from pathlib import Path
from typing import Any

from .metadata import load_metadata, metadata_summary, validate_metadata
from .release import read_manifest, validate_flat_checksums
from .utils import safe_str


def validate_release_tree(root: str | Path, *, require_structures: bool = True) -> dict[str, Any]:
    root = Path(root).expanduser()
    df = load_metadata(root)
    warnings = validate_metadata(df)
    missing_structures = []
    if require_structures:
        for _, row in df.iterrows():
            rel = safe_str(row.get("structure_path"))
            if rel and not (root / str(rel)).exists():
                missing_structures.append(str(row.get("entry_id")))
    if missing_structures:
        warnings.append(f"Missing structures for {len(missing_structures)} entries. Examples: {missing_structures[:10]}")
    try:
        manifest = read_manifest(root)
    except FileNotFoundError:
        manifest = None
        warnings.append("manifest.json was not found.")
    return {
        "root": str(root),
        "summary": metadata_summary(df),
        "warnings": warnings,
        "manifest_present": manifest is not None,
    }


def validate_zenodo_upload(zenodo_upload: str | Path, *, version: str) -> dict[str, Any]:
    errors = validate_flat_checksums(zenodo_upload, version)
    return {"zenodo_upload": str(zenodo_upload), "version": version, "checksum_errors": errors, "ok": not errors}
