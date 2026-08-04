from __future__ import annotations

from pathlib import Path
from typing import Any

from .antibody import Antibody
from .metadata import load_metadata, metadata_summary, validate_metadata
from .release import read_manifest, validate_flat_checksums
from .utils import safe_str


def validate_antigen_sequences(root: str | Path) -> dict[str, Any]:
    """Audit every v0.2 metadata row against the processed structure.

    Antigen-bearing rows are reconstructed from :attr:`Antibody.antigen_residues`
    using :meth:`Antibody.antigen_sequence_from_residues`. Rows without antigen
    must contain an empty metadata sequence. No sampling is performed.
    """
    root_path = Path(root).expanduser()
    metadata = load_metadata(root_path)
    matches = 0
    antigen_entries = 0
    non_antigen_entries = 0
    mismatches: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []

    for row in metadata.to_dict(orient="records"):
        antibody = Antibody(row, root=root_path)
        metadata_sequence = antibody.antigen_sequence
        if not antibody.has_antigen:
            non_antigen_entries += 1
            residue_sequence = ""
        else:
            antigen_entries += 1
            try:
                residue_sequence = antibody.antigen_sequence_from_residues()
            except Exception as exc:  # one bad entry must not hide the remaining audit
                errors.append(
                    {
                        "entry_id": antibody.entry_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

        if metadata_sequence == residue_sequence:
            matches += 1
        else:
            mismatches.append(
                {
                    "entry_id": antibody.entry_id,
                    "metadata": metadata_sequence,
                    "residues": residue_sequence,
                }
            )

    checked = len(metadata)
    return {
        "checked": checked,
        "antigen_entries_checked": antigen_entries,
        "non_antigen_entries_checked": non_antigen_entries,
        "matches": matches,
        "mismatches": len(mismatches),
        "errors": len(errors),
        "mismatch_examples": mismatches[:25],
        "error_examples": errors[:25],
        "ok": checked == matches and not mismatches and not errors,
    }


def validate_release_tree(
    root: str | Path,
    *,
    require_structures: bool = True,
    check_antigen_sequences: bool = False,
) -> dict[str, Any]:
    root_path = Path(root).expanduser()
    metadata = load_metadata(root_path)
    warnings = validate_metadata(metadata)
    missing_structures = []
    if require_structures:
        for _, row in metadata.iterrows():
            relative_path = safe_str(row.get("structure_path"))
            if relative_path and not (root_path / relative_path).exists():
                missing_structures.append(str(row.get("entry_id")))
    if missing_structures:
        warnings.append(
            f"Missing structures for {len(missing_structures)} entries. "
            f"Examples: {missing_structures[:10]}"
        )
    try:
        manifest = read_manifest(root_path)
    except FileNotFoundError:
        manifest = None
        warnings.append("manifest.json was not found.")

    report: dict[str, Any] = {
        "root": str(root_path),
        "summary": metadata_summary(metadata),
        "warnings": warnings,
        "manifest_present": manifest is not None,
    }
    if check_antigen_sequences:
        sequence_report = validate_antigen_sequences(root_path)
        report["antigen_sequence_validation"] = sequence_report
        if not sequence_report["ok"]:
            report["warnings"].append(
                "Released antigen_sequence values do not match all processed structures."
            )
    return report


def validate_zenodo_upload(zenodo_upload: str | Path, *, version: str) -> dict[str, Any]:
    errors = validate_flat_checksums(zenodo_upload, version)
    return {
        "zenodo_upload": str(zenodo_upload),
        "version": version,
        "checksum_errors": errors,
        "ok": not errors,
    }
